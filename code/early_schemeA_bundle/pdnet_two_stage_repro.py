#!/usr/bin/env python
"""Train paper-style PDNet and evaluate paper Fig.5 predictor-gated two-stage.

New standalone script (original pdnet_full.py unchanged).  It trains the
paper-style PDNet variant (ResConv residual, Eq.9 GFL, alpha positive ratio,
epoch detection resampling) and evaluates two-stage metrics from the live
model outputs in the same fold: predictor alarm activates the detector; false
prediction closes after APT/SOP; ictal prediction alarm is included; no
detection-only global rescue.  No saved-probability replay is used.


New standalone script; original pdnet_full.py is unchanged.


Data: the 16-channel, 0.5-45 Hz filtered 256 Hz int16 caches built by
repro_data.py --paper pdnet.

Method implemented from the paper:
  * 2 s non-overlapping windows (16 x 512)
  * shared grouped 1D convolution stem
  * prediction head (2 classes) + detection head (11 CSL classes)
  * semisupervised temporal ensembling for the prediction head
  * focal loss + MSE + Gaussian focal loss
  * patient-specific leave-one-seizure-out LOOCV
  * adaptive SOP = APT of training seizures (capped at 1 h)
  * prediction postprocessing: 18 s of 30 s (9 of 15 two-second windows)
"""
import argparse
import copy
import gc
import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Sequence, Tuple

from summarize_det_far import group_events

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
WIN_SEC = 2
WIN = FS * WIN_SEC
N_CH = 16
MERGE_GAP = 30 * 60
SIH_SEC = 2 * 3600          # interictal starts at least 2 h from seizure
PRE_LABEL_SEC = 5 * 60      # last 5 min before onset = labeled preictal
SOP_MAX = 3600
K_OF_N = (9, 15)            # 18 s of 30 s
PRED_THRESHOLD = 0.5
CSL_N = 11
CSL_SIGMA = 1.0

PDNET_PATIENTS = [
    "chb01", "chb02", "chb03", "chb04", "chb05", "chb06",
    "chb07", "chb08", "chb09", "chb10", "chb11", "chb14",
    "chb16", "chb17", "chb18", "chb19", "chb20", "chb21",
    "chb22", "chb23",
]


@dataclass
class FileRec:
    path: Path
    offset: float
    duration: float


@dataclass
class WindowRec:
    path: Path
    start: int
    gstart: float
    gend: float
    cat: int
    pred_label: int
    unlabeled: bool
    is_ictal: bool


@dataclass
class PatientData:
    name: str
    files: List[FileRec]
    seizures: List[Tuple[float, float]]
    total_duration: float
    raw_seizures: int
    windows: List[WindowRec] = field(default_factory=list)
    inter_hours: float = 0.0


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


def load_patient(name: str, root: Path, merge_gap: float) -> PatientData:
    pdir = root / name
    meta = json.loads((pdir / "meta.json").read_text())
    files, seizures = [], []
    raw = 0
    for entry in meta["files"]:
        path = pdir / (Path(entry["file"]).stem + ".npy")
        if not path.exists():
            raise FileNotFoundError(path)
        offset = float(entry["offset"])
        duration = float(entry["duration"])
        files.append(FileRec(path, offset, duration))
        local = []
        for s, e in entry["seizures"]:
            local.append((offset + float(s), offset + float(e)))
            raw += 1
        # Same convention used for RepNet Table IV: merge within one EDF only.
        if local:
            seizures.extend(merge_seizures(local, merge_gap))
    seizures.sort()
    total = sum(f.duration for f in files)
    return PatientData(name=name, files=files, seizures=seizures,
                       total_duration=total, raw_seizures=raw)


def det_category(t: float, seizures: Sequence[Tuple[float, float]]) -> int:
    for onset, end in seizures:
        if onset - PRE_LABEL_SEC <= t < onset:
            dt = t - (onset - PRE_LABEL_SEC)
            return 1 + min(2, int(dt / (PRE_LABEL_SEC / 3.0)))
        if onset <= t < end:
            dur = max(1e-6, end - onset)
            dt = t - onset
            return 4 + min(2, int(dt / (dur / 3.0)))
        if end <= t < end + PRE_LABEL_SEC:
            dt = t - end
            return 7 + min(2, int(dt / (PRE_LABEL_SEC / 3.0)))
    return 0


def pred_state(gstart: float, gend: float,
               seizures: Sequence[Tuple[float, float]],
               pred_label_sec: float = PRE_LABEL_SEC):
    """Return (hard label, is_unlabeled).

    Label 1: fully inside the last pred_label_sec before onset.
    Label 0: fully interictal (outside the 2 h SIH of every seizure).
    Label -1: ignored for focal loss.
    Unlabeled: preictal gap between the 2 h SIH and the labeled preictal.
    """
    for onset, _ in seizures:
        p0 = onset - pred_label_sec
        if gstart >= p0 - 1e-9 and gend <= onset + 1e-9:
            return 1, False
    for onset, _ in seizures:
        p0 = onset - SIH_SEC
        p1 = onset - pred_label_sec
        if gstart >= p0 - 1e-9 and gend <= p1 + 1e-9:
            return -1, True
    for onset, end in seizures:
        if gend > onset - SIH_SEC + 1e-9 and gstart < end + SIH_SEC - 1e-9:
            return -1, False
    return 0, False


def build_windows(p: PatientData, pred_label_sec: float = PRE_LABEL_SEC) -> None:
    windows = []
    inter = 0
    for f in p.files:
        n = int(round(f.duration * FS))
        for start in range(0, max(0, n - WIN + 1), WIN):
            gstart = f.offset + start / FS
            gend = gstart + WIN_SEC
            label, unlabeled = pred_state(gstart, gend, p.seizures,
                                          pred_label_sec)
            cat = det_category(gstart + WIN_SEC / 2, p.seizures)
            is_ictal = 4 <= cat <= 6
            windows.append(WindowRec(f.path, start, gstart, gend, cat,
                                     label, unlabeled, is_ictal))
            if label == 0:
                inter += 1
    p.windows = windows
    p.inter_hours = inter * WIN_SEC / 3600.0


def csl_vector(cat: int, sigma: float = CSL_SIGMA) -> np.ndarray:
    out = np.empty(CSL_N, dtype=np.float32)
    for n in range(CSL_N):
        nt = n - cat
        if nt >= CSL_N / 2:
            nt -= CSL_N
        elif nt < -CSL_N / 2:
            nt += CSL_N
        out[n] = math.exp(-(nt * nt) / (2.0 * sigma * sigma))
    return out


class PDNetDataset(Dataset):
    def __init__(self, windows: List[WindowRec], scale: float = 10.0,
                 norm: bool = False):
        self.windows = windows
        self.scale = scale
        self.norm = norm
        self._cache = {}

    def __len__(self):
        return len(self.windows)

    def _arr(self, path: Path):
        key = str(path)
        arr = self._cache.get(key)
        if arr is None:
            arr = np.load(key, mmap_mode="r")
            self._cache[key] = arr
        return arr

    def __getitem__(self, idx: int):
        w = self.windows[idx]
        arr = self._arr(w.path)
        x = arr[:, w.start:w.start + WIN].astype(np.float32) / self.scale
        if self.norm:
            x = (x - x.mean()) / (x.std() + 1e-6)
        return (torch.from_numpy(x), int(w.pred_label),
                torch.from_numpy(csl_vector(w.cat)),
                bool(w.unlabeled), bool(w.is_ictal), idx)


def make_loader(windows, batch_size, shuffle, workers, norm=False):
    return DataLoader(PDNetDataset(windows, norm=norm),
                      batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers,
                      pin_memory=torch.cuda.is_available())


def act():
    return nn.LeakyReLU(0.01, inplace=True)


class SharedStem(nn.Module):
    def __init__(self, ungroup_conv1=False, ungroup_late=False,
                 group_count=N_CH):
        super().__init__()
        groups = group_count if group_count else N_CH
        if ungroup_conv1:
            groups = 1
        late_groups = group_count if group_count else N_CH
        if ungroup_late:
            late_groups = 1
        self.conv1 = nn.Conv1d(N_CH, N_CH * 8, 5, padding=2, groups=groups)
        self.conv2a = nn.Conv1d(N_CH * 8, N_CH * 2, 1, groups=late_groups)
        self.conv2b = nn.Conv1d(N_CH * 2, N_CH * 16, 5, padding=2, groups=late_groups)
        self.conv3a = nn.Conv1d(N_CH * 16, N_CH * 4, 1, groups=late_groups)
        self.conv3b = nn.Conv1d(N_CH * 4, N_CH * 16, 5, padding=2, groups=late_groups)
        self.act = act()
        self.pool = nn.MaxPool2d((1, 2))

    def forward(self, x):
        b = x.shape[0]
        x = self.act(self.conv1(x))
        x = x.view(b, N_CH, 8, WIN)
        x = self.pool(x)
        x = self.act(self.conv2a(x.reshape(b, N_CH * 8, WIN // 2)))
        x = x.view(b, N_CH, 2, WIN // 2)
        x = self.act(self.conv2b(x.reshape(b, N_CH * 2, WIN // 2)))
        x = x.view(b, N_CH, 16, WIN // 2)
        x = self.pool(x)
        x = self.act(self.conv3a(x.reshape(b, N_CH * 16, WIN // 4)))
        x = x.view(b, N_CH, 4, WIN // 4)
        x = self.act(self.conv3b(x.reshape(b, N_CH * 4, WIN // 4)))
        return x.reshape(b, N_CH * 16, WIN // 4)


class PredictionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(256, 8, 1)
        self.conv2 = nn.Conv1d(8, 64, 5, padding=2)
        self.act = act()
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = x.mean(dim=2)
        x = self.drop(x)
        return self.fc(x)


class ResConvBlock(nn.Module):
    """Three-conv residual block with a 1x1 projection shortcut."""
    def __init__(self, in_ch, hidden, out_ch):
        super().__init__()
        self.conv1 = nn.Conv1d(in_ch, hidden, 1)
        self.conv2 = nn.Conv1d(hidden, hidden, 5, padding=2)
        self.conv3 = nn.Conv1d(hidden, out_ch, 1)
        self.shortcut = (nn.Identity() if in_ch == out_ch
                         else nn.Conv1d(in_ch, out_ch, 1))
        self.act = act()

    def forward(self, x):
        main = self.act(self.conv1(x))
        main = self.act(self.conv2(main))
        main = self.act(self.conv3(main))
        return self.act(main + self.shortcut(x))


class DetectionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.res5 = ResConvBlock(256, 16, 32)
        self.res6 = ResConvBlock(32, 32, 48)
        self.res7 = ResConvBlock(48, 48, 64)
        self.drop = nn.Dropout(0.5)
        self.fc = nn.Linear(64, CSL_N)

    def forward(self, x):
        x = self.res7(self.res6(self.res5(x)))
        x = x.mean(dim=2)
        x = self.drop(x)
        return self.fc(x)


class PDNet(nn.Module):
    def __init__(self, ungroup_conv1=False, ungroup_late=False,
                 group_count=N_CH):
        super().__init__()
        self.shared = SharedStem(ungroup_conv1=ungroup_conv1,
                                 ungroup_late=ungroup_late,
                                 group_count=group_count)
        self.pred = PredictionHead()
        self.det = DetectionHead()

    def forward(self, x):
        feat = self.shared(x)
        return self.pred(feat), self.det(feat)


def focal_loss(logits, labels, alpha, gamma=2.0):
    mask = labels >= 0
    if mask.sum() == 0:
        return logits.sum() * 0.0
    logits = logits[mask]
    labels = labels[mask].float()
    p = torch.softmax(logits, dim=1)[:, 1].clamp(1e-6, 1 - 1e-6)
    pos = labels
    loss = -alpha * (1 - p).pow(gamma) * torch.log(p) * pos
    loss = loss - (1 - alpha) * p.pow(gamma) * torch.log(1 - p) * (1 - pos)
    return loss.mean()


def gaussian_focal_loss(logits, target, beta=1.5, lam=3.0):
    """Paper Eq.9 segmented Gaussian focal loss.

    yd == 1: -(1-p)^lambda * log(p)
    yd != 1: -(1-yd)^beta * p^lambda * log(1-p)
    """
    p = torch.sigmoid(logits).clamp(1e-6, 1 - 1e-6)
    pos = -(1 - p).pow(lam) * torch.log(p)
    neg = -(1 - target).pow(beta) * p.pow(lam) * torch.log(1 - p)
    center = torch.isclose(target, torch.ones_like(target),
                           atol=1e-6, rtol=0.0)
    loss = torch.where(center, pos, neg)
    return loss.sum(dim=1).mean()


def detection_batch_loss(logits_d, dt, ict):
    pos_idx = ict.nonzero(as_tuple=False).flatten()
    neg_idx = (~ict).nonzero(as_tuple=False).flatten()
    if pos_idx.numel() > 0:
        k = min(pos_idx.numel(), neg_idx.numel())
        if k > 0:
            neg_idx = neg_idx[torch.randperm(neg_idx.numel(),
                                             device=logits_d.device)[:k]]
        sel = torch.cat([pos_idx, neg_idx])
    else:
        k = min(32, neg_idx.numel())
        sel = neg_idx[torch.randperm(neg_idx.numel(),
                                     device=logits_d.device)[:k]]
    if sel.numel() == 0:
        return logits_d.sum() * 0.0
    return gaussian_focal_loss(logits_d[sel], dt[sel])


def make_det_epoch_mask(train_windows, seed, epoch, device):
    """Paper-style detection resampling: all ictal windows + equal random nonictal."""
    pos_idx = [i for i, w in enumerate(train_windows) if w.is_ictal]
    neg_idx = [i for i, w in enumerate(train_windows) if not w.is_ictal]
    if not pos_idx or not neg_idx:
        return None
    k = min(len(pos_idx), len(neg_idx))
    rng = random.Random(seed + 7919 * epoch)
    chosen = pos_idx + rng.sample(neg_idx, k)
    mask = torch.zeros(len(train_windows), dtype=torch.bool, device=device)
    mask[chosen] = True
    return mask


def detection_selected_loss(logits_d, dt, sel):
    if not bool(sel.any()):
        return logits_d.sum() * 0.0
    return gaussian_focal_loss(logits_d[sel], dt[sel])


def merge_intervals(intervals):
    iv = sorted((float(a), float(b)) for a, b in intervals if b >= a)
    out = []
    for a, b in iv:
        if out and a <= out[-1][1] + 1e-9:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def activation_intervals(pred_alarms, onset, end, sop):
    iv = []
    for t in pred_alarms:
        if onset - sop <= t < onset:
            iv.append((t, end))
        elif onset <= t <= end:
            iv.append((t, end))
        else:
            iv.append((t, t + sop))
    return merge_intervals(iv)


def active_detection_events(times, det_pos, intervals, event_gap, refractory):
    events = []
    for a, b in intervals:
        mask = (times >= a) & (times <= b)
        if not np.any(mask):
            continue
        events.extend(group_events(times[mask], det_pos[mask],
                                   event_gap, refractory))
    return events


def paper_two_stage_metrics(times, pred_alarms, det_pos, is_ictal,
                            onset, end, sop, args):
    ivals = activation_intervals(pred_alarms, onset, end, sop)
    active = np.zeros(len(times), dtype=bool)
    for a, b in ivals:
        active |= (times >= a) & (times <= b)
    events = active_detection_events(
        times, det_pos, ivals, args.event_gap, args.refractory)
    success = any(a <= end and b >= onset for a, b in events)
    held_active = times[(times >= onset) & (times <= end) & active & det_pos]
    latency = (float(held_active.min() - onset)
               if len(held_active) else float("nan"))
    false_events = 0
    for a, b in events:
        inside = (times >= a) & (times <= b)
        if not np.any(inside & is_ictal):
            false_events += 1
    det_hours = float(np.sum(~is_ictal)) * WIN_SEC / 3600.0
    total_hours = float(len(times)) * WIN_SEC / 3600.0
    return {
        "success": bool(success),
        "latency": latency,
        "events": len(events),
        "false_events": int(false_events),
        "far": false_events / det_hours if det_hours else float("nan"),
        "far_total_hours": false_events / total_hours if total_hours else float("nan"),
        "detector_active_fraction": float(active.mean()),
        "activation_intervals": [[float(a), float(b)] for a, b in ivals],
    }


def train_fold(args, p: PatientData, heldout: int, device, out_dir: Path):
    onset, end = p.seizures[heldout]
    lo, hi = onset - SIH_SEC, end + SIH_SEC
    if args.include_heldout:
        train_windows = list(p.windows)
    else:
        train_windows = [w for w in p.windows
                         if not (w.gend > lo and w.gstart < hi)]
    if not train_windows:
        raise RuntimeError(f"{p.name}: no training windows")
    loader = make_loader(train_windows, args.batch_size, True, args.workers,
                         norm=args.window_norm)
    test_loader = make_loader(p.windows, args.eval_batch, False, args.workers,
                              norm=args.window_norm)
    model = PDNet(ungroup_conv1=args.ungroup_conv1,
                  ungroup_late=args.ungroup_late,
                  group_count=args.group_count).to(device)
    n_train = len(train_windows)
    ensemble = torch.zeros(n_train, 2, device=device)
    # Dp = labeled preictal + labeled interictal + unlabeled preictal.
    # The paper applies the temporal-ensemble MSE to all Dp samples.
    dp_mask = torch.tensor(
        [(w.pred_label >= 0) or w.unlabeled for w in train_windows],
        dtype=torch.bool, device=device)
    pos = sum(1 for w in train_windows if w.pred_label == 1)
    neg = sum(1 for w in train_windows if w.pred_label == 0)
    # Paper PDNet: alpha is the positive-sample ratio in the training set.
    alpha = pos / max(1, pos + neg)
    tag = f"{p.name}_sz{heldout:02d}"
    print(f"[{tag}] train={n_train} pos={pos} neg={neg} alpha={alpha:.4f} "
          f"thr={args.pred_threshold:.2f} pred_only={args.pred_only} "
          f"pw={args.pred_weight} dw={args.det_weight} "
          f"norm={args.window_norm} ungroup_conv1={args.ungroup_conv1} "
          f"ungroup_late={args.ungroup_late} group_count={args.group_count} "
          f"leak={args.include_heldout} test={len(p.windows)} "
          f"pred_label_sec={args.pred_label_sec} "
          f"det_pretrain={args.det_pretrain} "
          f"det_epoch_resample={not args.legacy_det_batch}", flush=True)

    det_pretrain_loss = float("nan")
    det_ckpt = None
    if args.det_pretrain:
        det_opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        for epoch in range(1, args.pretrain_epochs + 1):
            model.train()
            det_mask = (None if args.legacy_det_batch else
                        make_det_epoch_mask(train_windows, args.seed, epoch, device))
            t0 = time.time()
            total, count = 0.0, 0
            for x, _, dt, _, ict, idx in loader:
                x = x.to(device, non_blocking=True)
                dt = dt.to(device, non_blocking=True)
                ict = ict.to(device, non_blocking=True)
                idx = idx.to(device, non_blocking=True)
                if args.noise_std > 0:
                    x = x + torch.randn_like(x) * args.noise_std
                _, logits_d = model(x)
                if det_mask is None:
                    loss = detection_batch_loss(logits_d, dt, ict)
                else:
                    loss = detection_selected_loss(logits_d, dt, det_mask[idx])
                det_opt.zero_grad(set_to_none=True)
                loss.backward()
                det_opt.step()
                total += loss.item() * x.size(0)
                count += x.size(0)
            det_pretrain_loss = total / max(1, count)
            print(f"[{tag}] detpretrain {epoch:02d}/{args.pretrain_epochs} "
                  f"loss={det_pretrain_loss:.4f} "
                  f"{time.time()-t0:.1f}s", flush=True)
        det_ckpt = out_dir / f"pdnet_detpretrain_{p.name}_sz{heldout:02d}.pt"
        torch.save({
            "shared": model.shared.state_dict(),
            "det": model.det.state_dict(),
            "pretrain_epochs": args.pretrain_epochs,
            "det_loss": det_pretrain_loss,
        }, det_ckpt)
        del det_opt

    if args.det_pretrain:
        shared_params = list(model.shared.parameters())
        head_params = [param for name, param in model.named_parameters()
                       if not name.startswith("shared.")]
        opt = torch.optim.Adam([
            {"params": shared_params, "lr": args.shared_lr},
            {"params": head_params, "lr": args.lr},
        ])
        if args.freeze_shared_epochs > 0:
            for param in shared_params:
                param.requires_grad = False
            print(f"[{tag}] freeze shared for "
                  f"{args.freeze_shared_epochs} epochs", flush=True)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(1, args.epochs + 1):
        if (args.det_pretrain and args.freeze_shared_epochs > 0
                and epoch == args.freeze_shared_epochs + 1):
            for param in model.shared.parameters():
                param.requires_grad = True
            print(f"[{tag}] unfreeze shared at epoch {epoch}", flush=True)
        model.train()
        t0 = time.time()
        total, count = 0.0, 0
        m = 0.6
        denom = 1.0 - m ** epoch
        target_all = ensemble / denom
        new_pred = torch.zeros_like(ensemble)
        det_mask = (None if args.legacy_det_batch else
                    make_det_epoch_mask(train_windows, args.seed, epoch, device))
        for x, pl, dt, unlab, ict, idx in loader:
            x = x.to(device, non_blocking=True)
            pl = pl.to(device, non_blocking=True)
            dt = dt.to(device, non_blocking=True)
            unlab = unlab.to(device, non_blocking=True)
            ict = ict.to(device, non_blocking=True)
            idx = idx.to(device, non_blocking=True)
            if args.noise_std > 0:
                x = x + torch.randn_like(x) * args.noise_std
            logits_p, logits_d = model(x)
            p_all = torch.softmax(logits_p, dim=1)

            loss_p = focal_loss(logits_p, pl, alpha)
            loss = args.pred_weight * loss_p

            # Detection auxiliary loss; after pretraining use a smaller weight.
            det_w = args.det_aux_weight if args.det_pretrain else args.det_weight
            if (not args.pred_only) and det_w > 0:
                if det_mask is None:
                    loss_d = detection_batch_loss(logits_d, dt, ict)
                else:
                    loss_d = detection_selected_loss(logits_d, dt, det_mask[idx])
                loss = loss + det_w * loss_d

            if epoch > 1:
                sel_dp = dp_mask[idx]
                if sel_dp.any():
                    loss_mse = ((target_all[idx][sel_dp] - p_all[sel_dp]) ** 2).mean()
                    omega = 1.0 * math.exp(-5.0 * (1.0 - min(epoch, 10) / 10.0) ** 2)
                else:
                    loss_mse = logits_p.sum() * 0.0
                    omega = 0.0
            else:
                loss_mse = logits_p.sum() * 0.0
                omega = 0.0

            loss = loss + args.mse_weight * omega * loss_mse
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

            with torch.no_grad():
                new_pred[idx] = p_all.detach()

            total += loss.item() * x.size(0)
            count += x.size(0)
        ensemble = m * ensemble + (1.0 - m) * new_pred
        stage = "finetune" if args.det_pretrain else "epoch"
        print(f"[{tag}] {stage} {epoch:02d}/{args.epochs} "
              f"loss={total/max(1,count):.4f} {time.time()-t0:.1f}s", flush=True)

    model.eval()
    pred_probs, det_probs, times = [], [], []
    with torch.no_grad():
        for x, _, _, _, _, _ in test_loader:
            x = x.to(device, non_blocking=True)
            lp, ld = model(x)
            pred_probs.append(torch.softmax(lp, dim=1)[:, 1].cpu().numpy())
            det_probs.append(torch.sigmoid(ld).cpu().numpy())
    pred_probs = np.concatenate(pred_probs)
    det_probs = np.concatenate(det_probs)
    times = np.asarray([w.gend for w in p.windows])
    auc_labels = np.full(len(p.windows), -1, dtype=int)
    for i, w in enumerate(p.windows):
        if w.gstart >= onset - args.pred_label_sec - 1e-9 and w.gend <= onset + 1e-9:
            auc_labels[i] = 1
        elif w.pred_label == 0:
            auc_labels[i] = 0
    is_ictal = np.asarray([w.is_ictal for w in p.windows], dtype=bool)
    np.savez_compressed(
        out_dir / f"pdnet_{p.name}_sz{heldout:02d}_probs.npz",
        pred=pred_probs.astype(np.float32),
        det=det_probs.astype(np.float32),
        times=times.astype(np.float64),
        auc_labels=auc_labels,
        is_ictal=is_ictal)
    mask = auc_labels >= 0
    if roc_auc_score is not None and mask.sum() and len(np.unique(auc_labels[mask])) > 1:
        auc = float(roc_auc_score(auc_labels[mask], pred_probs[mask]))
    else:
        auc = float("nan")

    # Prediction alarms: 9 of 15 windows.
    alarms = []
    q = []
    for t, pr in zip(times, pred_probs):
        q.append(bool(pr >= args.pred_threshold))
        if len(q) > K_OF_N[1]:
            q.pop(0)
        if len(q) == K_OF_N[1] and sum(q) >= K_OF_N[0]:
            alarms.append(float(t))

    # APT from training seizures.
    leads = []
    train_seizures = [s for j, s in enumerate(p.seizures) if j != heldout]
    for s0, _ in train_seizures:
        cand = [t for t in alarms if s0 - SOP_MAX <= t < s0]
        if cand:
            leads.append(s0 - min(cand))
    apt = float(np.mean(leads)) if leads else float(SOP_MAX)
    sop = min(SOP_MAX, max(0.0, apt))

    pred_alarms = [t for t in alarms if onset - sop <= t < onset]
    predicted = bool(pred_alarms)
    false_alarms = 0
    for t in alarms:
        if onset - sop <= t < onset:
            continue
        idx = int(np.argmin(np.abs(times - t)))
        if auc_labels[idx] == 0:
            false_alarms += 1
    inter_hours = float(np.sum(auc_labels == 0)) * WIN_SEC / 3600.0
    far = false_alarms / inter_hours if inter_hours > 0 else float("nan")
    lead = (onset - min(pred_alarms)) if pred_alarms else float("nan")
    twi = (lead / p.total_duration) if pred_alarms else 0.0

    # Detection branch (no postprocessing in the paper).
    det_cls = det_probs.argmax(axis=1)
    det_pos = (det_cls >= 4) & (det_cls <= 6)
    ictal_mask = np.asarray([w.is_ictal for w in p.windows])
    nonictal_mask = ~ictal_mask
    det_hours = float(np.sum(nonictal_mask)) * WIN_SEC / 3600.0
    det_false = int(np.sum(det_pos & nonictal_mask))
    det_far = det_false / det_hours if det_hours > 0 else float("nan")
    held_ictal = ictal_mask
    # A held-out ictal window is one inside the held-out seizure interval.
    held_ictal = np.asarray([onset <= w.gstart < end for w in p.windows])
    det_success = bool(np.any(det_pos & held_ictal))
    if det_success:
        first = int(np.argmax(det_pos & held_ictal))
        det_latency = float(max(0.0, times[first] - onset))
    else:
        det_latency = float("nan")

    # Paper Fig.5 predictor-gated detector, computed from live model outputs.
    two_stage = paper_two_stage_metrics(
        times, alarms, det_pos, ictal_mask, onset, end, sop, args)

    res = {
        "heldout": int(heldout),
        "onset": onset, "end": end,
        "apt": apt, "sop": sop,
        "auc": auc,
        "predicted": predicted,
        "lead": lead,
        "far": far,
        "twi": twi,
        "alarms": int(len(alarms)),
        "false_alarms": false_alarms,
        "inter_hours": inter_hours,
        "det_success": det_success,
        "det_latency": det_latency,
        "det_far": det_far,
        "two_stage": two_stage,
        "train_windows": n_train,
        "test_windows": len(p.windows),
        "pred_label_sec": int(args.pred_label_sec),
        "det_pretrain": bool(args.det_pretrain),
        "pretrain_epochs": int(args.pretrain_epochs) if args.det_pretrain else 0,
        "freeze_shared_epochs": int(args.freeze_shared_epochs),
        "shared_lr": float(args.shared_lr),
        "det_aux_weight": float(args.det_aux_weight),
        "det_pretrain_loss": det_pretrain_loss,
        "det_checkpoint": str(det_ckpt) if det_ckpt is not None else None,
    }
    print(f"[{tag}] pred={predicted} AUC={auc:.4f} FAR={far:.4f} "
          f"lead={lead:.1f}s SOP={sop:.1f}s det={det_success} "
          f"lat={det_latency:.1f}s two={two_stage['success']} "
          f"twoLat={two_stage['latency']:.1f}s "
          f"twoFAR={two_stage['far']:.4f}/h", flush=True)
    del loader, test_loader, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return res


def run_patient(args, p: PatientData, device, out_dir: Path):
    folds = []
    for k in range(len(p.seizures)):
        if args.max_folds and k >= args.max_folds:
            break
        folds.append(train_fold(args, p, k, device, out_dir))
    out = {"patient": p.name, "n_seizures": len(folds),
           "interictal_hours": p.inter_hours, "folds": folds}
    (out_dir / f"patient_{p.name}.json").write_text(json.dumps(out, indent=2))
    if folds:
        print(f"{p.name}: folds={len(folds)}  "
              f"Sn={sum(f['predicted'] for f in folds)/len(folds)*100:.1f}%  "
              f"FAR={np.nanmean([f['far'] for f in folds]):.4f}/h  "
              f"AUC={np.nanmean([f['auc'] for f in folds]):.4f}  "
              f"detSn={sum(f['det_success'] for f in folds)/len(folds)*100:.1f}%  "
              f"lat={np.nanmean([f['det_latency'] for f in folds]):.1f}s",
              flush=True)
    return out


def aggregate_results(out_dir: Path):
    files = sorted(out_dir.glob("patient_chb*.json"))
    if not files:
        print("no patient results")
        return
    pred_sn, far, aucs, det_sn, det_lat = [], [], [], [], []
    two_sn, two_lat, two_far, active_fr = [], [], [], []
    total_folds = total_pred = 0
    for fp in files:
        d = json.loads(fp.read_text())
        folds = d["folds"]
        total_folds += len(folds)
        total_pred += sum(1 for f in folds if f["predicted"])
        pred_sn.append(sum(1 for f in folds if f["predicted"]) / len(folds))
        far.extend(f["far"] for f in folds)
        aucs.extend(f["auc"] for f in folds)
        det_sn.append(sum(1 for f in folds if f["det_success"]) / len(folds))
        det_lat.extend(f["det_latency"] for f in folds)
        two_sn.append(sum(1 for f in folds
                          if f.get("two_stage", {}).get("success")) / len(folds))
        two_lat.extend(f.get("two_stage", {}).get("latency", float("nan"))
                       for f in folds)
        two_far.extend(f.get("two_stage", {}).get("far", float("nan"))
                       for f in folds)
        active_fr.extend(f.get("two_stage", {}).get(
            "detector_active_fraction", float("nan")) for f in folds)
    out = {
        "patients": len(files), "folds": total_folds,
        "predicted": total_pred,
        "sensitivity": total_pred / total_folds,
        "far_mean": float(np.nanmean(far)),
        "auc_mean": float(np.nanmean(aucs)),
        "detection_sensitivity": float(np.nanmean(det_sn)),
        "detection_latency": float(np.nanmean(det_lat)),
        "two_stage_sensitivity": float(np.nanmean(two_sn)),
        "two_stage_latency": float(np.nanmean(two_lat)),
        "two_stage_far_mean": float(np.nanmean(two_far)),
        "detector_active_fraction": float(np.nanmean(active_fr)),
    }
    (out_dir / "pdnet_aggregate.json").write_text(json.dumps(out, indent=2))
    print("\n============ PDNET AGGREGATE ============")
    print(f"Sn={out['sensitivity']*100:.2f}%  FAR={out['far_mean']:.4f}/h  "
          f"AUC={out['auc_mean']:.4f}  "
          f"detSn={out['detection_sensitivity']*100:.2f}%  "
          f"lat={out['detection_latency']:.2f}s  "
          f"{out['predicted']}/{out['folds']}")
    print(f"two-stage: Sn={out['two_stage_sensitivity']*100:.2f}% "
          f"lat={out['two_stage_latency']:.2f}s "
          f"FAR={out['two_stage_far_mean']:.4f}/h "
          f"active={out['detector_active_fraction']*100:.1f}%")


def parse_args():
    default_root = Path.home() / "simulation" / "epilepsy_repro_full" / "pdnet"
    default_out = Path.home() / "simulation" / "epilepsy_repro_full" / "pdnet_runs"
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=default_root)
    p.add_argument("--out", type=Path, default=default_out)
    p.add_argument("--patients", default=",".join(PDNET_PATIENTS))
    p.add_argument("--folds", default="")
    p.add_argument("--max-folds", type=int, default=0)
    p.add_argument("--include-heldout", action="store_true",
                   help="diagnostic leakage test: train on the held-out seizure too")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--eval-batch", type=int, default=256)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--alpha", type=float, default=-1.0,
                   help="ignored in this paper-faithful script; alpha is always positive-sample ratio")
    p.add_argument("--legacy-det-batch", action="store_true",
                   help="disable per-epoch detection negative resampling (old batch balancing)")
    p.add_argument("--pred-weight", type=float, default=1.0)
    p.add_argument("--det-weight", type=float, default=1.0)
    p.add_argument("--pred-only", action="store_true",
                   help="train only the prediction head for diagnostics")
    p.add_argument("--det-pretrain", action="store_true",
                   help="pretrain the shared stem with detection, then fine-tune prediction")
    p.add_argument("--pretrain-epochs", type=int, default=10)
    p.add_argument("--freeze-shared-epochs", type=int, default=5,
                   help="freeze the pretrained shared stem for this many fine-tune epochs")
    p.add_argument("--shared-lr", type=float, default=1e-4,
                   help="shared-stem learning rate after unfreezing")
    p.add_argument("--det-aux-weight", type=float, default=0.1,
                   help="detection loss weight during prediction fine-tuning")
    p.add_argument("--mse-weight", type=float, default=1.0)
    p.add_argument("--window-norm", action="store_true",
                   help="z-score each 2 s window globally")
    p.add_argument("--ungroup-conv1", action="store_true",
                   help="mix all 16 channels in the first shared conv")
    p.add_argument("--ungroup-late", action="store_true",
                   help="mix channels in Conv2/Conv3 shared layers")
    p.add_argument("--group-count", type=int, default=N_CH,
                   help="group count for all shared conv layers")
    p.add_argument("--pred-label-min", type=float, default=5.0,
                   help="minutes before onset labeled preictal for prediction")
    p.add_argument("--pred-threshold", type=float, default=0.5)
    p.add_argument("--event-gap", type=float, default=2.0)
    p.add_argument("--refractory", type=float, default=30.0)
    p.add_argument("--noise-std", type=float, default=0.05)
    p.add_argument("--merge-gap", type=float, default=MERGE_GAP)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--aggregate", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.aggregate:
        aggregate_results(args.out)
        return
    if args.smoke:
        args.epochs = 1
        args.max_folds = 1
        args.workers = 0
        args.folds = "chb01" if not args.folds else args.folds
        args.batch_size = min(args.batch_size, 32)
        args.eval_batch = min(args.eval_batch, 64)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    print(f"device={device} torch={torch.__version__}", flush=True)

    names = [x.strip() for x in args.patients.split(",") if x.strip()]
    args.pred_label_sec = int(round(args.pred_label_min * 60.0))
    if args.pred_label_sec <= 0 or args.pred_label_sec > SIH_SEC:
        raise SystemExit("--pred-label-min must be in (0, 120] minutes")
    data = []
    for name in names:
        p = load_patient(name, args.root, args.merge_gap)
        build_windows(p, args.pred_label_sec)
        data.append(p)
        print(f"{name}: files={len(p.files)} seizures={len(p.seizures)}"
              f"/{p.raw_seizures} windows={len(p.windows)} "
              f"inter={p.inter_hours:.2f}h", flush=True)
    print(f"TOTAL patients={len(data)} "
          f"seizures={sum(len(p.seizures) for p in data)}"
          f"/{sum(p.raw_seizures for p in data)}", flush=True)
    if args.audit:
        return

    folds = args.folds.split(",") if args.folds else [p.name for p in data]
    folds = [f.strip() for f in folds if f.strip()]
    if args.num_shards > 1:
        folds = [p for i, p in enumerate(folds) if i % args.num_shards == args.shard]
    by_name = {p.name: p for p in data}
    for name in folds:
        if args.resume and (args.out / f"patient_{name}.json").exists():
            print(f"[{name}] exists, skip", flush=True)
            continue
        run_patient(args, by_name[name], device, args.out)
    aggregate_results(args.out)


if __name__ == "__main__":
    main()
