#!/usr/bin/env python
"""Strict/causal RepNet-MMCD evaluation on the CHB-MIT database.

This is a new standalone evaluator; original repnet_full.py is unchanged.
It supports --strict-interictal (file-level disjoint interictal split)
and --causal-mmcd (current/past D windows only).

Data come from the 256 Hz int16 caches built by repro_data.py:
  ~/simulation/epilepsy_repro_full/repnet/<patient>/<edf stem>.npy
  ~/simulation/epilepsy_repro_full/repnet/<patient>/meta.json

Implements:
  * 22 channels, raw EEG, 15 s windows (3840 x 22)
  * RepNet Table II (asymmetric stem, Reparam / downsample blocks, GAP, linear)
  * structural reparameterization of the Reparam blocks at test time
  * MCD (T=5, dropout 0.1) and MMCD (D=2 consecutive windows)
  * patient-specific leave-one-seizure-out cross-validation
  * 120 s / 150 s postprocessing and 30 min refractory
"""
import argparse
import copy
import gc
import json
import math
import os
import random
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Sequence, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

try:
    from sklearn.metrics import roc_auc_score
except Exception:  # pragma: no cover
    roc_auc_score = None

FS = 256
WIN_SEC = 15
WIN = FS * WIN_SEC
PRE_SEC = 30 * 60          # SOP / preictal length
SPH_SEC = 5 * 60           # seizure prediction horizon
SIH_SEC = 4 * 3600         # seizure inter-ictal horizon on both sides
K_OF_N = (8, 10)           # at least 120 s out of 150 s
REFRACTORY = 30 * 60
THRESHOLD = 0.5
MERGE_GAP = 30 * 60        # Table IV counts follow within-EDF 30 min merging

REPNET_PATIENTS = [
    "chb01", "chb02", "chb03", "chb05", "chb08", "chb09",
    "chb10", "chb11", "chb13", "chb14", "chb16", "chb17",
    "chb18", "chb19", "chb20", "chb21", "chb22", "chb23",
]


@dataclass
class FileRec:
    path: Path
    offset: float
    duration: float


@dataclass
class PatientData:
    name: str
    files: List[FileRec]
    seizures: List[Tuple[float, float]]
    total_duration: float
    inter_items: List[Tuple[Path, int, int]] = field(default_factory=list)
    pre_segments: List[Tuple[Path, int, int]] = field(default_factory=list)
    pre_segments_by_sz: List[List[Tuple[Path, int, int]]] = field(default_factory=list)
    test_items: List[Tuple[Path, int, int]] = field(default_factory=list)
    test_times: List[float] = field(default_factory=list)
    test_starts: List[float] = field(default_factory=list)
    test_labels: List[int] = field(default_factory=list)
    inter_hours: float = 0.0
    pre_seconds: float = 0.0
    raw_seizures: int = 0


def merge_seizures(intervals: Sequence[Tuple[float, float]],
                   gap: float) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    ordered = sorted((float(s), float(e)) for s, e in intervals)
    merged = [list(ordered[0])]
    for start, end in ordered[1:]:
        if start - merged[-1][1] < gap:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(float(s), float(e)) for s, e in merged]


def preictal_bounds(onset: float) -> Tuple[float, float]:
    # 30 min preictal immediately before the 5 min SPH.
    return onset - PRE_SEC - SPH_SEC, onset - SPH_SEC


def region_of(gstart: float, gend: float,
              seizures: Sequence[Tuple[float, float]]) -> int:
    """1 = preictal, 0 = interictal, -1 = excluded (SIH / ictal / SPH)."""
    for onset, _ in seizures:
        p0, p1 = preictal_bounds(onset)
        if gstart >= p0 - 1e-9 and gend <= p1 + 1e-9:
            return 1
    for onset, end in seizures:
        if gend > onset - SIH_SEC + 1e-9 and gstart < end + SIH_SEC - 1e-9:
            return -1
    return 0


def point_region(t: float, seizures: Sequence[Tuple[float, float]]) -> int:
    for onset, _ in seizures:
        p0, p1 = preictal_bounds(onset)
        if p0 <= t < p1:
            return 1
    for onset, end in seizures:
        if onset - SIH_SEC <= t < end + SIH_SEC:
            return -1
    return 0


def load_patient(name: str, root: Path, merge_gap: float) -> PatientData:
    pdir = root / name
    meta_path = pdir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(meta_path)
    meta = json.loads(meta_path.read_text())
    files = []
    seizures = []
    raw_count = 0
    for entry in meta["files"]:
        path = pdir / (Path(entry["file"]).stem + ".npy")
        if not path.exists():
            raise FileNotFoundError(path)
        offset = float(entry["offset"])
        duration = float(entry["duration"])
        files.append(FileRec(path=path, offset=offset, duration=duration))
        local = []
        for s, e in entry["seizures"]:
            local.append((offset + float(s), offset + float(e)))
            raw_count += 1
        # Merge only inside one EDF recording, never across file boundaries.
        if local:
            seizures.extend(merge_seizures(local, merge_gap))
    seizures.sort()
    total = sum(f.duration for f in files)
    return PatientData(name=name, files=files, seizures=seizures,
                       total_duration=total, raw_seizures=raw_count)


def build_windows(p: PatientData) -> None:
    inter, test_items, times, starts, labels = [], [], [], [], []
    for f in p.files:
        n = int(round(f.duration * FS))
        for start in range(0, max(0, n - WIN + 1), WIN):
            gstart = f.offset + start / FS
            gend = gstart + WIN_SEC
            label = region_of(gstart, gend, p.seizures)
            test_items.append((f.path, start, label))
            times.append(gend)
            starts.append(gstart)
            labels.append(label)
            if label == 0:
                inter.append((f.path, start, 0))

    segs = []
    by_sz = []
    for onset, _ in p.seizures:
        cur = []
        p0, p1 = preictal_bounds(onset)
        for f in p.files:
            g0 = max(p0, f.offset)
            g1 = min(p1, f.offset + f.duration)
            if g1 - g0 < WIN_SEC:
                continue
            n = int(round(f.duration * FS))
            l0 = int(math.ceil((g0 - f.offset) * FS - 1e-9))
            l1 = int(math.floor((g1 - f.offset) * FS + 1e-9))
            l0 = max(0, l0)
            l1 = min(n, l1)
            if l1 - l0 < WIN:
                continue
            item = (f.path, l0, l1)
            cur.append(item)
            segs.append(item)
        by_sz.append(cur)

    p.inter_items = inter
    p.pre_segments = segs
    p.pre_segments_by_sz = by_sz
    p.test_items = test_items
    p.test_times = times
    p.test_starts = starts
    p.test_labels = labels
    p.inter_hours = len(inter) * WIN_SEC / 3600.0
    p.pre_seconds = sum((b - a) / FS for _, a, b in segs)


def build_pre_items(patients: Sequence[PatientData], step_samples: int):
    segments = [seg for p in patients for seg in p.pre_segments]
    return build_pre_items_from_segments(segments, step_samples)


def build_pre_items_from_segments(segments, step_samples: int):
    step_samples = max(1, int(step_samples))
    items = []
    seen = set()
    for path, start, end in segments:
        last = end - WIN
        if last < start:
            continue
        for s in range(start, last + 1, step_samples):
            key = (str(path), s)
            if key in seen:
                continue
            seen.add(key)
            items.append((path, s, 1))
    return items


def split_train_val(items, seed: int, val_frac: float = 0.2):
    rng = random.Random(seed)
    train, val = [], []
    for lab in (0, 1):
        group = [x for x in items if x[2] == lab]
        rng.shuffle(group)
        n_val = int(round(len(group) * val_frac)) if len(group) > 1 else 0
        val.extend(group[:n_val])
        train.extend(group[n_val:])
    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


class WindowDataset(Dataset):
    def __init__(self, items, scale: float):
        self.items = items
        self.scale = float(scale)
        self._cache = {}

    def __len__(self):
        return len(self.items)

    def _arr(self, path: Path):
        key = str(path)
        arr = self._cache.get(key)
        if arr is None:
            arr = np.load(key, mmap_mode="r")
            self._cache[key] = arr
        return arr

    def __getitem__(self, index: int):
        path, start, label = self.items[index]
        arr = self._arr(path)
        x = arr[:, start:start + WIN].T.astype(np.float32) / self.scale
        return torch.from_numpy(x), int(label)


def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d):
    w = conv.weight.detach().clone()
    if conv.bias is None:
        b = torch.zeros(w.shape[0], dtype=w.dtype, device=w.device)
    else:
        b = conv.bias.detach().clone()
    gamma = bn.weight.detach()
    beta = bn.bias.detach()
    mean = bn.running_mean
    var = bn.running_var
    scale = gamma / torch.sqrt(var + bn.eps)
    w = w * scale.reshape(-1, 1, 1, 1)
    b = (b - mean) * scale + beta
    return w, b


class ReparamBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self.dw3 = nn.Conv2d(channels, channels, 3, padding=1,
                             groups=channels, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)
        self.dw5 = nn.Conv2d(channels, channels, 5, padding=2,
                             groups=channels, bias=False)
        self.bn5 = nn.BatchNorm2d(channels)
        self.fused_conv = None

    def forward(self, x):
        if self.fused_conv is not None:
            return self.fused_conv(x)
        return self.bn3(self.dw3(x)) + self.bn5(self.dw5(x)) + x

    def fuse(self):
        if self.fused_conv is not None:
            return
        w3, b3 = fuse_conv_bn(self.dw3, self.bn3)
        w5, b5 = fuse_conv_bn(self.dw5, self.bn5)
        w = w5.clone()
        w[:, :, 1:4, 1:4] += w3
        b = b5 + b3
        # fold the identity shortcut into the centre tap of the 5x5 kernel
        w[:, :, 2, 2] += 1.0
        conv = nn.Conv2d(self.channels, self.channels, 5, padding=2,
                         groups=self.channels, bias=True)
        conv = conv.to(device=self.dw5.weight.device, dtype=self.dw5.weight.dtype)
        conv.weight.data.copy_(w)
        conv.bias.data.copy_(b)
        self.fused_conv = conv


class Downsample1(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.conv = nn.Conv2d(out_ch, out_ch, 2, stride=2, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return self.bn(self.conv(self.pw(self.relu(x))))


class Downsample2(nn.Module):
    def __init__(self, channels: int, dropout: float = 0.1):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.pw = nn.Conv2d(channels, channels, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.conv = nn.Conv2d(channels, channels, (7, 5),
                              stride=(2, 1), bias=False)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        x = self.relu(x)
        x = self.pw(x)
        x = self.dropout(x)
        x = self.conv(x)
        return self.bn(x)


class RepNet(nn.Module):
    def __init__(self, widths=(16, 32, 64), dropout=0.1):
        super().__init__()
        w1, w2, w3 = widths
        self.widths = tuple(widths)
        self.stem_conv = nn.Conv2d(1, w1, (21, 1), stride=(10, 1), bias=False)
        self.stem_ln = nn.LayerNorm(w1)
        self.reparam1 = ReparamBlock(w1)
        self.down1 = Downsample1(w1, w2)
        self.reparam2 = ReparamBlock(w2)
        self.down2 = Downsample1(w2, w3)
        self.reparam3 = ReparamBlock(w3)
        self.down3 = Downsample2(w3, dropout=dropout)
        self.fc = nn.Linear(w3, 2)

    def forward(self, x):
        # x: (B, 3840, 22) -> (B, 1, 3840, 22)
        x = x.unsqueeze(1)
        x = self.stem_conv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.stem_ln(x)
        x = x.permute(0, 3, 1, 2)
        x = self.reparam1(x)
        x = self.down1(x)
        x = self.reparam2(x)
        x = self.down2(x)
        x = self.reparam3(x)
        x = self.down3(x)
        x = x.mean(dim=(2, 3))
        return self.fc(x)

    def fuse(self):
        for m in self.modules():
            if isinstance(m, ReparamBlock):
                m.fuse()


def make_loader(items, batch_size, shuffle, workers, scale, pin=True):
    ds = WindowDataset(items, scale=scale)
    kwargs = dict(dataset=ds, batch_size=batch_size, shuffle=shuffle,
                  num_workers=workers, pin_memory=pin and torch.cuda.is_available())
    return DataLoader(**kwargs)


def run_epoch(model, loader, device, optimizer=None, max_batches=None):
    training = optimizer is not None
    model.train(training)
    criterion = nn.CrossEntropyLoss()
    total_loss, total_n = 0.0, 0
    probs, labels = [], []
    for step, (x, y) in enumerate(loader, 1):
        if max_batches and step > max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                loss.backward()
                optimizer.step()
        n = y.numel()
        total_loss += loss.item() * n
        total_n += n
        probs.append(F.softmax(logits.detach(), dim=1)[:, 1].cpu().numpy())
        labels.append(y.detach().cpu().numpy())
    if total_n == 0:
        return float("nan"), float("nan")
    probs = np.concatenate(probs)
    labels = np.concatenate(labels)
    loss = total_loss / total_n
    if roc_auc_score is not None and len(np.unique(labels)) > 1:
        auc = float(roc_auc_score(labels, probs))
    else:
        auc = float("nan")
    return loss, auc


def predict_probs(model, loader, device, mode: str,
                  T: int = 5, D: int = 2, max_batches=None,
                  causal_mmcd: bool = False):
    model.eval()
    if mode == "mcd":
        for m in model.modules():
            if isinstance(m, nn.Dropout):
                m.train()
    all_probs = []
    with torch.no_grad():
        for step, (x, _) in enumerate(loader, 1):
            if max_batches and step > max_batches:
                break
            x = x.to(device, non_blocking=True)
            if mode == "mcd":
                acc = 0.0
                for _ in range(T):
                    acc = acc + F.softmax(model(x), dim=1)[:, 1]
                p = (acc / T).cpu().numpy()
            else:
                p = F.softmax(model(x), dim=1)[:, 1].cpu().numpy()
            all_probs.append(p)
    model.eval()
    probs = np.concatenate(all_probs) if all_probs else np.zeros(0, np.float32)
    if mode == "mmcd":
        out = probs.copy()
        if causal_mmcd:
            # Causal MMCD: only current and previous D-1 windows are available.
            for i in range(len(probs)):
                lo = max(0, i - D + 1)
                out[i] = probs[lo:i + 1].mean()
        else:
            # Legacy offline block averaging (uses a future window when D > 1).
            for i in range(0, len(probs), D):
                j = min(i + D, len(probs))
                out[i:j] = probs[i:j].mean()
        probs = out
    return probs


def postprocess(times, probs, k=K_OF_N[0], n=K_OF_N[1],
                threshold=THRESHOLD, refractory=REFRACTORY):
    q = deque(maxlen=n)
    alarms = []
    last = -1e18
    for t, p in zip(times, probs):
        q.append(bool(p >= threshold))
        if len(q) == n and sum(q) >= k and t - last >= refractory:
            alarms.append(float(t))
            last = float(t)
    return alarms


def evaluate_patient(p: PatientData, probs, threshold=THRESHOLD):
    labels = np.asarray(p.test_labels, dtype=int)
    times = np.asarray(p.test_times, dtype=float)
    mask = labels >= 0
    if roc_auc_score is not None and mask.sum() and len(np.unique(labels[mask])) > 1:
        auc = float(roc_auc_score(labels[mask], probs[mask]))
    else:
        auc = float("nan")

    alarms = postprocess(times, probs, threshold=threshold)
    predicted = set()
    false_alarms = 0
    ignored_alarms = 0
    for t in alarms:
        matched = False
        for i, (onset, _) in enumerate(p.seizures):
            p0, p1 = preictal_bounds(onset)
            if p0 <= t < p1:
                predicted.add(i)
                matched = True
        if matched:
            continue
        reg = point_region(t, p.seizures)
        if reg == 0:
            false_alarms += 1
        else:
            ignored_alarms += 1

    inter_hours = float(np.sum(labels == 0)) * WIN_SEC / 3600.0
    n_sz = len(p.seizures)
    return {
        "auc": auc,
        "n_seizures": int(n_sz),
        "n_predicted": int(len(predicted)),
        "sensitivity": (len(predicted) / n_sz) if n_sz else float("nan"),
        "false_alarms": int(false_alarms),
        "ignored_alarms": int(ignored_alarms),
        "interictal_hours": inter_hours,
        "fpr": (false_alarms / inter_hours) if inter_hours > 0 else float("nan"),
        "alarms": alarms,
        "n_windows": int(len(labels)),
        "n_test_pos": int(np.sum(labels == 1)),
        "n_test_neg": int(np.sum(labels == 0)),
    }


def heldout_test_labels(p: PatientData, heldout: int):
    onset, _ = p.seizures[heldout]
    p0, p1 = preictal_bounds(onset)
    labels = []
    for gstart, gend in zip(p.test_starts, p.test_times):
        if gstart >= p0 - 1e-9 and gend <= p1 + 1e-9:
            labels.append(1)
        elif region_of(gstart, gend, p.seizures) == 0:
            labels.append(0)
        else:
            labels.append(-1)
    return labels


def evaluate_loso(p: PatientData, heldout: int, probs, labels,
                  threshold=THRESHOLD, times=None):
    labels = np.asarray(labels, dtype=int)
    times = (np.asarray(p.test_times, dtype=float)
             if times is None else np.asarray(times, dtype=float))
    mask = labels >= 0
    if roc_auc_score is not None and mask.sum() and len(np.unique(labels[mask])) > 1:
        auc = float(roc_auc_score(labels[mask], probs[mask]))
    else:
        auc = float("nan")

    onset, _ = p.seizures[heldout]
    p0, p1 = preictal_bounds(onset)
    alarms = postprocess(times, probs, threshold=threshold)
    success = False
    false_alarms = 0
    ignored_alarms = 0
    for t in alarms:
        if p0 <= t < p1:
            success = True
            continue
        in_other_pre = False
        for j, (o, _) in enumerate(p.seizures):
            if j == heldout:
                continue
            q0, q1 = preictal_bounds(o)
            if q0 <= t < q1:
                in_other_pre = True
                break
        if in_other_pre:
            ignored_alarms += 1
        elif point_region(t, p.seizures) == 0:
            false_alarms += 1
        else:
            ignored_alarms += 1

    inter_hours = float(np.sum(labels == 0)) * WIN_SEC / 3600.0
    return {
        "success": bool(success),
        "auc": auc,
        "false_alarms": int(false_alarms),
        "ignored_alarms": int(ignored_alarms),
        "interictal_hours": inter_hours,
        "fpr": (false_alarms / inter_hours) if inter_hours > 0 else float("nan"),
        "alarms": alarms,
        "n_windows": int(len(labels)),
        "n_test_pos": int(np.sum(labels == 1)),
        "n_test_neg": int(np.sum(labels == 0)),
    }


def fit_model(args, train_items, val_items, probe_items, device, tag,
              fuse: bool = True):
    scale = 10.0
    train_loader = make_loader(train_items, args.batch_size, True,
                               args.workers, scale)
    val_loader = make_loader(val_items, args.eval_batch, False,
                             args.workers, scale)
    probe_loader = make_loader(probe_items, args.eval_batch, False,
                               args.workers, scale)
    model = RepNet(args.widths).to(device)
    print(f"[{tag}] widths={args.widths} "
          f"params={sum(p.numel() for p in model.parameters()):,}", flush=True)
    fc_ids = {id(p) for p in model.fc.parameters()}
    main_params = [p for p in model.parameters() if id(p) not in fc_ids]
    optimizer = torch.optim.AdamW(
        [{"params": main_params, "lr": args.lr},
         {"params": list(model.fc.parameters()), "lr": args.fc_lr}],
        betas=(0.9, 0.999), weight_decay=args.weight_decay)

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    bad = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_auc = run_epoch(model, train_loader, device,
                                     optimizer=optimizer,
                                     max_batches=args.max_batches)
        va_loss, va_auc = run_epoch(model, val_loader, device, optimizer=None,
                                     max_batches=args.max_batches)
        history.append({"epoch": epoch, "train_loss": tr_loss,
                        "train_auc": tr_auc, "val_loss": va_loss,
                        "val_auc": va_auc})
        print(f"[{tag}] epoch {epoch:02d}/{args.epochs} "
              f"train {tr_loss:.4f}/{tr_auc:.4f}  "
              f"val {va_loss:.4f}/{va_auc:.4f}", flush=True)
        if va_loss < best_loss - 1e-5:
            best_loss = va_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[{tag}] early stop at epoch {epoch}", flush=True)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    if fuse:
        with torch.no_grad():
            probe = next(iter(probe_loader))[0][:2].to(device)
            before = model(probe)
            model.fuse()
            after = model(probe)
            fuse_diff = float((before - after).abs().max().item())
    else:
        fuse_diff = float("nan")
    print(f"[{tag}] best epoch={best_epoch}  fusion_max_diff={fuse_diff:.3e}",
          flush=True)
    del train_loader, val_loader, probe_loader
    gc.collect()
    return model, {"best_epoch": best_epoch, "best_val_loss": best_loss,
                   "history": history, "fusion_max_diff": fuse_diff}


def build_strict_fold_test(p: PatientData, heldout: int, frac: float,
                           seed: int):
    """File-level disjoint interictal train/test split for one fold."""
    all_files = sorted({item[0] for item in p.inter_items})
    if not all_files:
        raise RuntimeError(f"{p.name}: no interictal files")
    onset, _ = p.seizures[heldout]
    p0, p1 = preictal_bounds(onset)
    # Keep the held-out seizure's EDF file(s) even if they contain no
    # label-0 interictal window outside the 4 h SIH exclusion zone.
    held_files = {path for path, _, _ in p.pre_segments_by_sz[heldout]}
    rng = random.Random(seed + sum(ord(c) for c in p.name) + 1000 * heldout)
    test_files = set(held_files)
    # Always add a deterministic sample of interictal files in addition to
    # the held-out seizure files, so the strict test set has negative windows.
    n_extra = max(1, int(round(frac * len(all_files)))) if all_files else 0
    others = [f for f in all_files if f not in test_files]
    if others:
        test_files.update(rng.sample(others, min(n_extra, len(others))))
    if not test_files:
        test_files.add(rng.choice(all_files))

    train_inter = [item for item in p.inter_items if item[0] not in test_files]
    test_keys = None
    if not train_inter:
        # Fallback for patients whose EDFs are too short/few for a file-level
        # split: choose a deterministic window-level test subset from all
        # interictal windows, leaving the remaining windows for training.
        n_test_w = max(1, int(round(frac * len(p.inter_items))))
        idxs = list(range(len(p.inter_items)))
        rng.shuffle(idxs)
        test_keys = {(p.inter_items[i][0], p.inter_items[i][1])
                     for i in idxs[:n_test_w]}
        train_inter = [it for it in p.inter_items
                       if (it[0], it[1]) not in test_keys]
    train_keys = {(it[0], it[1]) for it in train_inter}
    test_items, test_times, test_starts, labels = [], [], [], []
    for item, t, st in zip(p.test_items, p.test_times, p.test_starts):
        key = (item[0], item[1])
        if test_keys is None:
            include = item[0] in test_files
        else:
            include = (key in test_keys or
                       (item[0] in held_files and key not in train_keys))
        if not include:
            continue
        test_items.append(item)
        test_times.append(float(t))
        test_starts.append(float(st))
        if st >= p0 - 1e-9 and t <= p1 + 1e-9:
            labels.append(1)
        elif region_of(st, t, p.seizures) == 0:
            labels.append(0)
        else:
            labels.append(-1)
    if not train_inter or not test_items:
        raise RuntimeError(
            f"{p.name} holdout={heldout}: empty strict split "
            f"train_inter={len(train_inter)} test={len(test_items)}")
    return test_items, test_times, test_starts, labels, train_inter, test_files


def build_fold_test(p: PatientData, heldout: int, strict: bool, frac: float,
                    seed: int):
    if strict:
        return build_strict_fold_test(p, heldout, frac, seed)
    return (p.test_items, p.test_times, p.test_starts,
            heldout_test_labels(p, heldout), p.inter_items, None)


def train_patient_fold(args, p: PatientData, heldout: int, device,
                       out_dir: Path):
    train_segments = [
        seg
        for j, segs in enumerate(p.pre_segments_by_sz)
        if j != heldout
        for seg in segs
    ]
    pre_seconds = sum((b - a) / FS for _, a, b in train_segments)
    (test_items, test_times, test_starts, labels, train_inter,
     test_files) = build_fold_test(
        p, heldout, args.strict_interictal, args.strict_interictal_frac,
        args.seed)
    inter_seconds = len(train_inter) * WIN_SEC
    if pre_seconds <= 0 or inter_seconds <= 0:
        raise RuntimeError(f"{p.name}: empty training data for heldout {heldout}")
    step_sec = WIN_SEC * (pre_seconds / inter_seconds)
    step_samples = max(1, int(round(step_sec * FS)))
    pre = build_pre_items_from_segments(train_segments, step_samples)
    items = train_inter + pre
    seed = args.seed + sum(ord(c) for c in p.name) + 1000 * heldout
    train_items, val_items = split_train_val(items, seed)
    tag = f"{p.name}_sz{heldout:02d}"

    print(f"\n[{tag}] heldout={p.seizures[heldout]}  "
          f"strict={args.strict_interictal} causal_mmcd={args.causal_mmcd}  "
          f"inter={len(train_inter)} pre={len(pre)} test_windows={len(test_items)}  "
          f"P={pre_seconds/3600:.2f} h I={inter_seconds/3600:.2f} h "
          f"step={step_sec:.2f} s  train={len(train_items)} val={len(val_items)}",
          flush=True)
    model, info = fit_model(args, train_items, val_items, test_items,
                            device, tag)
    test_loader = make_loader(test_items, args.eval_batch, False,
                              args.workers, 10.0)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    fold = {
        "heldout": int(heldout),
        "widths": list(args.widths),
        "seizure_start": float(p.seizures[heldout][0]),
        "seizure_end": float(p.seizures[heldout][1]),
        "step_sec": step_sec,
        "strict_interictal": bool(args.strict_interictal),
        "causal_mmcd": bool(args.causal_mmcd),
        "train_windows": len(train_items),
        "val_windows": len(val_items),
        "modes": {},
        **info,
    }
    probs_store = {"times": np.asarray(test_times),
                   "labels": np.asarray(labels)}
    for mode in modes:
        probs = predict_probs(model, test_loader, device, mode=mode,
                              T=args.mcd_t, D=args.mmcd_d,
                              max_batches=None,
                              causal_mmcd=args.causal_mmcd)
        metrics = evaluate_loso(p, heldout, probs, labels,
                                times=test_times)
        fold["modes"][mode] = metrics
        probs_store[mode] = probs.astype(np.float32)
        print(f"[{tag}] {mode:5s} success={metrics['success']}  "
              f"AUC={metrics['auc']:.4f}  FA={metrics['false_alarms']}  "
              f"alarms={len(metrics['alarms'])}", flush=True)

    (out_dir / f"patient_{p.name}_sz{heldout:02d}_probs.npz").parent.mkdir(
        parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"patient_{p.name}_sz{heldout:02d}_probs.npz",
                        **probs_store)
    del test_loader
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return fold


def summarize_patient(p: PatientData, folds):
    out = {"patient": p.name, "n_seizures": len(folds),
           "interictal_hours": p.inter_hours, "folds": folds,
           "modes": {}}
    modes = folds[0]["modes"].keys() if folds else []
    for mode in modes:
        n_folds = len(folds)
        successes = sum(1 for f in folds if f["modes"][mode]["success"])
        false = sum(f["modes"][mode]["false_alarms"] for f in folds)
        inter = sum(f["modes"][mode]["interictal_hours"] for f in folds)
        aucs = [f["modes"][mode]["auc"] for f in folds
                if not math.isnan(f["modes"][mode]["auc"])]
        out["modes"][mode] = {
            "n_folds": n_folds,
            "n_predicted": successes,
            "sensitivity": successes / n_folds if n_folds else float("nan"),
            "false_alarms": false,
            "interictal_hours": inter,
            "fpr": false / inter if inter > 0 else float("nan"),
            "auc": float(np.mean(aucs)) if aucs else float("nan"),
        }
    return out


def run_patient(args, p: PatientData, device, out_dir: Path):
    folds = []
    for heldout in range(len(p.seizures)):
        if args.max_folds and heldout >= args.max_folds:
            break
        folds.append(train_patient_fold(args, p, heldout, device, out_dir))
    summary = summarize_patient(p, folds)
    (out_dir / f"patient_{p.name}.json").write_text(
        json.dumps(summary, indent=2))
    lines = [f"{p.name}: folds={summary['n_seizures']}"]
    for mode, m in summary["modes"].items():
        lines.append(f"  {mode:5s} Sn={m['sensitivity']*100:6.2f}%  "
                     f"FPR={m['fpr']:.4f}/h  AUC={m['auc']:.4f}  "
                     f"{m['n_predicted']}/{m['n_folds']}")
    print("\n".join(lines), flush=True)
    return summary


def aggregate_patient_results(out_dir: Path, modes: Sequence[str]):
    files = sorted(out_dir.glob("patient_*.json"))
    files = [f for f in files if not f.name.startswith("patient_aggregate")]
    if not files:
        print(f"No patient_*.json in {out_dir}")
        return
    agg = {}
    for mode in modes:
        aucs, sens = [], []
        total_folds = total_pred = total_false = 0
        total_inter = 0.0
        for fp in files:
            r = json.loads(fp.read_text())
            m = r.get("modes", {}).get(mode)
            if not m:
                continue
            total_folds += m["n_folds"]
            total_pred += m["n_predicted"]
            total_false += m["false_alarms"]
            total_inter += float(r.get("interictal_hours", m["interictal_hours"]))
            if not math.isnan(m["auc"]):
                aucs.append(m["auc"])
            sens.append(m["sensitivity"])
        if not total_folds:
            continue
        agg[mode] = {
            "patients": len(files),
            "folds": total_folds,
            "predicted": total_pred,
            "sensitivity": total_pred / total_folds,
            "mean_patient_sensitivity": float(np.nanmean(sens)),
            "false_alarms": total_false,
            "interictal_hours": total_inter,
            "fpr": total_false / total_inter if total_inter else float("nan"),
            "auc_mean": float(np.nanmean(aucs)) if aucs else float("nan"),
            "auc_std": float(np.nanstd(aucs)) if aucs else float("nan"),
        }
    (out_dir / "patient_aggregate.json").write_text(json.dumps(agg, indent=2))
    print("\n============ PATIENT-SPECIFIC AGGREGATE ============")
    for mode, m in agg.items():
        print(f"{mode:5s}  Sn={m['sensitivity']*100:6.2f}%  "
              f"FPR={m['fpr']:.4f}/h  AUC={m['auc_mean']:.4f}  "
              f"seizures={m['predicted']}/{m['folds']}  "
              f"inter={m['interictal_hours']:.2f} h")


def aggregate_results(out_dir: Path, modes: Sequence[str]):
    files = sorted(out_dir.glob("fold_*.json"))
    if not files:
        print(f"No fold_*.json in {out_dir}")
        return
    agg = {}
    for mode in modes:
        aucs = []
        total_sz = total_pred = total_false = 0
        total_inter = 0.0
        sens = []
        for fp in files:
            r = json.loads(fp.read_text())
            m = r["modes"].get(mode)
            if not m:
                continue
            total_sz += m["n_seizures"]
            total_pred += m["n_predicted"]
            total_false += m["false_alarms"]
            total_inter += float(r.get("interictal_hours", m["interictal_hours"]))
            if not math.isnan(m["auc"]):
                aucs.append(m["auc"])
            sens.append(m["sensitivity"])
        if not total_sz:
            continue
        agg[mode] = {
            "folds": len(files),
            "seizures": total_sz,
            "predicted": total_pred,
            "sensitivity": total_pred / total_sz,
            "mean_patient_sensitivity": float(np.nanmean(sens)) if sens else float("nan"),
            "false_alarms": total_false,
            "interictal_hours": total_inter,
            "fpr": total_false / total_inter if total_inter else float("nan"),
            "auc_mean": float(np.nanmean(aucs)) if aucs else float("nan"),
            "auc_std": float(np.nanstd(aucs)) if aucs else float("nan"),
        }
    (out_dir / "aggregate.json").write_text(json.dumps(agg, indent=2))
    print("\n================ AGGREGATE ================")
    for mode, m in agg.items():
        print(f"{mode:5s}  Sn={m['sensitivity']*100:6.2f}%  "
              f"FPR={m['fpr']:.4f}/h  AUC={m['auc_mean']:.4f}  "
              f"seizures={m['predicted']}/{m['seizures']}  "
              f"inter={m['interictal_hours']:.2f} h")


def train_fold(args, test_patient: PatientData,
               train_patients: Sequence[PatientData], device, out_dir: Path):
    t0 = time.time()
    fold = test_patient.name
    seed = args.seed + sum(ord(c) for c in fold)

    inter = [item for p in train_patients for item in p.inter_items]
    pre_seconds = sum(p.pre_seconds for p in train_patients)
    inter_seconds = len(inter) * WIN_SEC
    if pre_seconds <= 0 or inter_seconds <= 0:
        raise RuntimeError(f"{fold}: empty preictal/interictal training data")
    step_sec = WIN_SEC * (pre_seconds / inter_seconds)
    step_samples = max(1, int(round(step_sec * FS)))
    pre = build_pre_items(train_patients, step_samples)
    items = inter + pre
    train_items, val_items = split_train_val(items, seed)

    print(f"\n[{fold}] train patients={len(train_patients)}  "
          f"inter={len(inter)}  pre={len(pre)}  P={pre_seconds/3600:.2f} h  "
          f"I={inter_seconds/3600:.2f} h  step={step_sec:.2f} s", flush=True)
    print(f"[{fold}] split train={len(train_items)} val={len(val_items)}  "
          f"test={len(test_patient.test_items)}", flush=True)

    scale = 10.0
    train_loader = make_loader(train_items, args.batch_size, True,
                               args.workers, scale)
    val_loader = make_loader(val_items, args.eval_batch, False,
                             args.workers, scale)
    test_loader = make_loader(test_patient.test_items, args.eval_batch, False,
                              args.workers, scale)

    model = RepNet(args.widths).to(device)
    print(f"[{fold}] widths={args.widths} "
          f"params={sum(p.numel() for p in model.parameters()):,}", flush=True)
    fc_ids = {id(p) for p in model.fc.parameters()}
    main_params = [p for p in model.parameters() if id(p) not in fc_ids]
    optimizer = torch.optim.AdamW(
        [{"params": main_params, "lr": args.lr},
         {"params": list(model.fc.parameters()), "lr": args.fc_lr}],
        betas=(0.9, 0.999), weight_decay=args.weight_decay)

    best_loss = float("inf")
    best_state = None
    best_epoch = 0
    bad = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_auc = run_epoch(model, train_loader, device,
                                     optimizer=optimizer,
                                     max_batches=args.max_batches)
        va_loss, va_auc = run_epoch(model, val_loader, device, optimizer=None,
                                     max_batches=args.max_batches)
        history.append({"epoch": epoch, "train_loss": tr_loss,
                        "train_auc": tr_auc, "val_loss": va_loss,
                        "val_auc": va_auc})
        print(f"[{fold}] epoch {epoch:02d}/{args.epochs} "
              f"train {tr_loss:.4f}/{tr_auc:.4f}  "
              f"val {va_loss:.4f}/{va_auc:.4f}", flush=True)
        if va_loss < best_loss - 1e-5:
            best_loss = va_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[{fold}] early stop at epoch {epoch}", flush=True)
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    # Verify structural reparameterization before using it.
    with torch.no_grad():
        probe = next(iter(test_loader))[0][:2].to(device)
        before = model(probe)
        model.fuse()
        after = model(probe)
        fuse_diff = float((before - after).abs().max().item())
    print(f"[{fold}] best epoch={best_epoch}  fusion_max_diff={fuse_diff:.3e}",
          flush=True)

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    results = {"patient": fold, "widths": list(args.widths),
               "best_epoch": best_epoch,
               "best_val_loss": best_loss, "history": history,
               "fusion_max_diff": fuse_diff,
               "train_windows": len(train_items),
               "val_windows": len(val_items),
               "test_windows": len(test_patient.test_items),
               "seizures": len(test_patient.seizures),
               "interictal_hours": test_patient.inter_hours,
               "modes": {}}
    probs_store = {"times": np.asarray(test_patient.test_times),
                   "labels": np.asarray(test_patient.test_labels)}
    for mode in modes:
        probs = predict_probs(model, test_loader, device, mode=mode,
                              T=args.mcd_t, D=args.mmcd_d,
                              max_batches=None,
                              causal_mmcd=args.causal_mmcd)
        metrics = evaluate_patient(test_patient, probs)
        results["modes"][mode] = metrics
        probs_store[mode] = probs.astype(np.float32)
        print(f"[{fold}] {mode:5s} AUC={metrics['auc']:.4f}  "
              f"Sn={metrics['sensitivity']*100:.1f}%  "
              f"FPR={metrics['fpr']:.4f}/h  "
              f"FA={metrics['false_alarms']}  alarms={len(metrics['alarms'])}",
              flush=True)

    (out_dir / f"fold_{fold}.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(out_dir / f"fold_{fold}_probs.npz", **probs_store)
    print(f"[{fold}] done in {(time.time()-t0)/60:.1f} min", flush=True)
    return results


def width_triplet(text: str):
    try:
        vals = tuple(int(x) for x in text.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected three integers") from exc
    if len(vals) != 3 or min(vals) <= 0:
        raise argparse.ArgumentTypeError("expected three positive integers")
    return vals


def parse_args():
    default_root = Path.home() / "simulation" / "epilepsy_repro_full" / "repnet"
    default_out = Path.home() / "simulation" / "epilepsy_repro_full" / "repnet_runs"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=default_root)
    p.add_argument("--out", type=Path, default=default_out)
    p.add_argument("--protocol", choices=("cross", "patient"), default="patient",
                   help="cross = leave-one-patient-out; patient = per-patient leave-one-seizure-out")
    p.add_argument("--patients", default=",".join(REPNET_PATIENTS))
    p.add_argument("--folds", default="", help="comma separated; default all")
    p.add_argument("--max-folds", type=int, default=0,
                   help="limit held-out seizures per patient for debugging")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--widths", type=width_triplet, default=(16, 32, 64),
                   help="three stage widths, e.g. 8,16,32 or 16,32,64")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--eval-batch", type=int, default=256)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=4e-3)
    p.add_argument("--fc-lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--mcd-t", type=int, default=5)
    p.add_argument("--mmcd-d", type=int, default=2)
    p.add_argument("--causal-mmcd", action="store_true",
                   help="use only current/past D windows for MMCD (deployment-consistent)")
    p.add_argument("--strict-interictal", action="store_true",
                   help="file-level disjoint interictal train/test split per fold")
    p.add_argument("--strict-interictal-frac", type=float, default=0.2,
                   help="fraction of EDF files used as test interictal files")
    p.add_argument("--modes", default="base,mcd,mmcd")
    p.add_argument("--merge-gap", type=float, default=MERGE_GAP)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-batches", type=int, default=0)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--aggregate", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        modes = [m.strip() for m in args.modes.split(",") if m.strip()]
        if args.protocol == "patient":
            aggregate_patient_results(args.out, modes)
        else:
            aggregate_results(args.out, modes)
        return

    if args.smoke:
        args.epochs = 1
        args.patience = 1
        args.max_batches = args.max_batches or 5
        args.max_folds = 1
        args.workers = 0
        args.modes = "base"
        args.num_shards = 1
        args.shard = 0
        if not args.folds:
            args.folds = "chb01"

    if args.strict_interictal and args.protocol != "patient":
        raise SystemExit("--strict-interictal is implemented for --protocol patient only")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    print(f"device={device}  torch={torch.__version__}", flush=True)

    patients = [p.strip() for p in args.patients.split(",") if p.strip()]
    data = []
    for name in patients:
        p = load_patient(name, args.root, args.merge_gap)
        build_windows(p)
        data.append(p)
        print(f"{name}: files={len(p.files)}  seizures={len(p.seizures)}"
              f"/{p.raw_seizures}  inter={p.inter_hours:.2f} h  "
              f"pre={p.pre_seconds/3600:.2f} h  windows={len(p.test_items)}",
              flush=True)
    print(f"TOTAL patients={len(data)}  "
          f"seizures={sum(len(p.seizures) for p in data)}"
          f"/{sum(p.raw_seizures for p in data)}  "
          f"inter={sum(p.inter_hours for p in data):.2f} h", flush=True)

    if args.audit:
        return

    if args.folds:
        folds = [x.strip() for x in args.folds.split(",") if x.strip()]
    else:
        folds = [p.name for p in data]
    if args.num_shards > 1:
        folds = [p for i, p in enumerate(folds) if i % args.num_shards == args.shard]
    print(f"folds={folds}", flush=True)

    by_name = {p.name: p for p in data}
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    if args.protocol == "patient":
        for name in folds:
            patient = by_name[name]
            if args.resume and (args.out / f"patient_{name}.json").exists():
                print(f"[{name}] exists, skip", flush=True)
                continue
            run_patient(args, patient, device, args.out)
        aggregate_patient_results(args.out, modes)
        return

    for fold in folds:
        if args.resume and (args.out / f"fold_{fold}.json").exists():
            print(f"[{fold}] exists, skip", flush=True)
            continue
        test_patient = by_name[fold]
        train_patients = [p for p in data if p.name != fold]
        train_fold(args, test_patient, train_patients, device, args.out)

    aggregate_results(args.out, modes)


if __name__ == "__main__":
    main()
