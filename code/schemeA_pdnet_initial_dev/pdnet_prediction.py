#!/usr/bin/env python3
"""Patient-specific PDNet prediction experiments on the existing CHB-MIT cache.
Research only. File-grouped evaluation; fixed pre-onset interval, no detector.
"""
import argparse
import copy
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

FS, WIN, N_CH = 256, 512, 16
STEP = WIN // FS
GUARD = 7200
CHANNELS = ("FP1-F7 F7-T7 T7-P7 P7-O1 FP1-F3 F3-C3 C3-P3 P3-O1 "
            "FP2-F4 F4-C4 C4-P4 P4-O2 FP2-F8 F8-T8 T8-P8 P8-O2").split()
PDNET_PATIENTS = [
    "chb01", "chb02", "chb03", "chb04", "chb05", "chb06",
    "chb07", "chb08", "chb09", "chb10", "chb11", "chb14",
    "chb16", "chb17", "chb18", "chb19", "chb20", "chb21",
    "chb22", "chb23",
]


# SharedStem and PredictionHead from the supplied pdnet_full.py.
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


class PDNetPrediction(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = SharedStem()
        self.pred = PredictionHead()

    def forward(self, x):
        return self.pred(self.shared(x))


@dataclass
class Record:
    path: Path
    offset: float
    events: list  # seconds in this EDF
    y: np.ndarray  # -2 excluded, -1 unlabeled, 0 interictal, 1 preictal

    @property
    def times(self):
        return STEP * np.arange(1, len(self.y) + 1)

    @property
    def negative(self):
        return int(np.sum(self.y == 0))


def merge(events, duration):
    merged = []
    for a, b in sorted(events):
        if not 0 <= a < b <= duration:
            raise ValueError(f"Invalid annotation {(a, b)} in {duration}s")
        if merged and a - merged[-1][1] < 1800:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([float(a), float(b)])
    return merged


def read_array(path):
    x = np.load(path, mmap_mode="r", allow_pickle=False)
    if x.ndim != 2 or x.shape[0] != N_CH or x.dtype != np.int16 or x.shape[1] < WIN:
        raise ValueError(f"{path}: need int16 [16, samples>=512]")
    return x


def load_records(folder, cfg):
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8-sig"))
    if (meta.get("paper") != "pdnet" or meta["fs"] != FS or meta["channels"] != CHANNELS
            or meta.get("patient") != folder.name):
        raise ValueError(f"{folder}: expected original PDNet cache, patient, fs and channel order")
    scale = float(meta["scale"])
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid scale")
    records, all_events, paths = [], [], set()
    last = 0
    for f in meta["files"]:
        path = folder / (Path(f["file"]).stem + ".npy")
        arr = read_array(path)
        duration, offset = float(f["duration"]), float(f["offset"])
        if (not math.isfinite(offset + duration) or offset < last - 1e-6
                or path.resolve() in paths or abs(arr.shape[1] / FS - duration) > 1 / FS):
            raise ValueError(f"Inconsistent metadata or duplicate file: {path}")
        paths.add(path.resolve())
        last = offset + duration
        events = merge(f["seizures"], duration)
        all_events.extend((offset+a, offset+b) for a, b in events)
        records.append(Record(path, offset, events, np.zeros(arr.shape[1] // WIN, np.int8)))

    # Offset is the existing cache timeline. Never borrow positive windows from
    # another EDF. Exclude pre-onset data of other records from negative training.
    for r in records:
        t = r.times
        for a, b in all_events:
            r.y[(t + r.offset > a - GUARD) & (t - STEP + r.offset < b + GUARD)] = -2
        for a, b in r.events:
            stop = a - cfg.sph_sec
            start = stop - cfg.sop_sec
            r.y[(t - STEP >= a - GUARD) & (t <= start)] = -1
            r.y[(t - STEP >= start) & (t < stop)] = 1
        # A later event must not turn ictal/postictal samples into unlabeled data.
        for a, b in r.events:
            r.y[(t > a) & (t - STEP < b + 300)] = -2
    return records, scale


def make_groups(records):
    """Hold all events from one EDF together. Balance normal EDFs by eligible time."""
    groups = [[r] for r in records if r.events]
    if not groups:
        return []
    hours = [g[0].negative for g in groups]
    normal = sorted((r for r in records if not r.events), key=lambda r: -r.negative)
    for j, r in enumerate(normal):
        i = int(np.argmin(hours)) if r.negative else j % len(groups)
        groups[i].append(r)
        hours[i] += r.negative
    return groups


def counts(records):
    return {str(k): sum(int(np.sum(r.y == k)) for r in records) for k in (-1, 0, 1)}


def split(groups, i):
    if len(groups) < 3:
        raise ValueError("Need at least 3 independent seizure EDFs")
    test = groups[i]
    # Try the next EDF in cyclic order, skipping unusable validation groups
    # on training-side label counts only. Some patients have few normal EDFs.
    for step in range(1, len(groups)):
        val = groups[(i + step) % len(groups)]
        train = [r for g in groups if g is not test and g is not val for r in g]
        if all(any(r.negative for r in subset) and any(np.any(r.y == 1) for r in subset)
               for subset in (train, val)):
            break
    paths = [r.path.resolve() for rows in (train, val, test) for r in rows]
    if len(set(paths)) != len(paths):
        raise ValueError("EDF overlap")
    for name, subset in (("train", train), ("validation", val)):
        c = counts(subset)
        if not c["0"] or not c["1"]:
            raise ValueError(f"{name} lacks positives or negatives: {c}")
    return train, val, test


class Windows(Dataset):
    def __init__(self, rows, scale, train=False, semi=True):
        self.rows, self.scale, self.arrays = rows, scale, {}
        ids, starts, labels = [], [], []
        for i, r in enumerate(rows):
            ix = np.flatnonzero(r.y >= (-1 if semi else 0)) if train else np.arange(len(r.y))
            ids.append(np.full(len(ix), i, np.int32))
            starts.append(ix * WIN)
            labels.append(r.y[ix])
        self.ids, self.starts, self.y = map(np.concatenate, (ids, starts, labels))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        i, s = self.ids[idx], self.starts[idx]
        if i not in self.arrays:
            self.arrays[i] = read_array(self.rows[i].path)
        x = self.arrays[i][:, s:s+WIN].astype(np.float32)
        x /= self.scale
        return torch.from_numpy(x), int(self.y[idx]), idx


def loader(ds, cfg, device, shuffle=False):
    return DataLoader(ds, batch_size=cfg.batch_size, shuffle=shuffle,
                      num_workers=cfg.workers, persistent_workers=cfg.workers > 0,
                      pin_memory=device.type == "cuda")


def class_weights(y, mode, device):
    neg, pos = np.bincount(y[y >= 0], minlength=2)
    if min(neg, pos) == 0:
        raise ValueError("Both training classes required")
    if mode == "balanced":
        weights = [(neg + pos) / (2 * neg), (neg + pos) / (2 * pos)]
    elif mode == "original":
        weights = [neg / (neg + pos), pos / (neg + pos)]
    else:
        weights = [1., 1.]
    return torch.tensor(weights, dtype=torch.float32, device=device)


def focal(logits, y, weights, gamma=2.0):
    # Exclude -1 labels with a mask; use log-softmax via cross_entropy.
    ce = F.cross_entropy(logits, y, ignore_index=-1, reduction="none")
    loss = (-torch.expm1(-ce)).pow(gamma) * ce * weights[y.clamp_min(0)]
    return loss.sum() / (y >= 0).sum().clamp_min(1)


def history_target(history, completed, momentum=0.6):
    if completed < 1:
        raise ValueError("No completed epoch")
    return history / (1 - momentum ** completed)


def auc(y, p):
    """Mann-Whitney AUC with midranks for tied probabilities."""
    keep = y >= 0
    y, p = y[keep], p[keep]
    n = int(y.sum())
    if not 0 < n < len(y):
        return None
    _, inv, size = np.unique(p, return_inverse=True, return_counts=True)
    rank = np.cumsum(size) - (size - 1) / 2
    return float((rank[inv[y == 1]].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))


@torch.no_grad()
def predict(model, dl, device):
    model.eval()
    scores = [model(x.to(device, non_blocking=True)).softmax(1)[:, 1].cpu().numpy()
              for x, _, _ in dl]
    p = np.concatenate(scores)
    if not np.isfinite(p).all():
        raise FloatingPointError("Nonfinite prediction")
    return p


def fit(train, val, scale, cfg, device):
    semi = cfg.mse > 0
    data = Windows(train, scale, train=True, semi=semi)
    dl = loader(data, cfg, device, shuffle=True)
    valid = loader(Windows(val, scale), cfg, device)
    model = PDNetPrediction().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    weights = class_weights(data.y, cfg.weighting, device)
    history = torch.zeros(len(data), 2, device=device) if semi else None
    best, best_epoch, curve = -1., 0, []
    for epoch in range(1, cfg.epochs+1):
        model.train()
        total = torch.zeros((), device=device)
        ramp = cfg.mse * math.exp(-5 * (1 - min(1., epoch / 10)) ** 2)
        for x, y, idx in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if cfg.noise:
                x = x + cfg.noise * torch.randn_like(x)
            logits = model(x)
            loss = focal(logits, y, weights)
            if semi:
                # Every index occurs once per epoch, so in-place updates here
                # never change the target for another sample in this pass.
                idx = idx.to(device)
                p = logits.softmax(1)
                old = history[idx]
                if epoch > 1:
                    target = history_target(old, epoch - 1)
                    mask = (y < 0) if cfg.scope == "unlabeled" else torch.ones_like(y, dtype=torch.bool)
                    mse = (target - p).square().mean(1)
                    loss = loss + ramp * (mse * mask).sum() / mask.sum().clamp_min(1)
                history[idx] = 0.6 * old + 0.4 * p.detach()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            total += loss.detach() * len(x)
        vp = predict(model, valid, device)
        score = auc(valid.dataset.y, vp)
        curve.append(dict(epoch=epoch, loss=float(total) / len(data), val_auc=score))
        print(f"  epoch {epoch}: loss={curve[-1]['loss']:.5f} val_auc={score:.4f}", flush=True)
        if score > best:
            best, best_epoch, best_state, best_prob = score, epoch, copy.deepcopy(model.state_dict()), vp
        elif epoch - best_epoch >= cfg.patience:
            break
    model.load_state_dict(best_state)
    return model, best_prob, best_epoch, curve

def votes(p, k, n):
    """k-th highest of the last n scores. Only completed windows are used."""
    v = np.full(len(p), -np.inf, dtype=np.float64)
    if len(p) >= n:
        w = np.lib.stride_tricks.sliding_window_view(p, n)
        v[n-1:] = np.partition(w, n-k, axis=1)[:, n-k]
    return v


def alarm_indices(v, threshold):
    active = v >= threshold
    return np.flatnonzero(active & ~np.r_[False, active[:-1]]), active


def prepare(rows, p, cfg):
    if sum(len(r.y) for r in rows) != len(p):
        raise ValueError("Score/record length mismatch")
    pieces = np.split(p, np.cumsum([len(r.y) for r in rows])[:-1])
    return [(r, votes(part, cfg.k, cfg.n)) for r, part in zip(rows, pieces)]


def evaluate(prepared, threshold, cfg):
    events, alarms = [], []
    fp = negatives = active_neg = ticks = active_all = 0
    for r, v in prepared:
        idx, active = alarm_indices(v, threshold)
        at = STEP * (idx + 1)
        normal = r.y == 0
        fp += int(normal[idx].sum())
        negatives += int(normal.sum())
        active_neg += int((normal & active).sum())
        ticks += len(v)
        active_all += int(active.sum())
        alarms.append(dict(file=r.path.name, seconds=at.tolist()))
        # One rising edge can predict at most one event. Count short or missing
        # histories explicitly, keeping those events in the denominator.
        unused = np.ones(len(at), dtype=bool)
        for onset, _ in r.events:
            stop = onset - cfg.sph_sec
            start = stop - cfg.sop_sec
            ids = np.flatnonzero(unused & (at >= start) & (at < stop))
            lead = None
            if ids.size:
                lead = float(onset - at[ids[0]])
                unused[ids[0]] = False
            events.append(dict(file=r.path.name, onset_sec=onset, lead_sec=lead,
                               full_history=start >= 0, hit=lead is not None))
    hours = negatives * STEP / 3600
    hits = sum(e["hit"] for e in events)
    return dict(hits=hits, events=len(events), sensitivity=hits / len(events) if events else None,
                false_alarms=fp, inter_hours=hours, far_h=fp / hours if hours else None,
                active_inter=active_neg / negatives if negatives else None,
                active_all=active_all / ticks, details=events, alarms=alarms)


def calibrate(rows, p, cfg):
    # Coarse, prespecified grid plus a no-alarm fallback. Never access test labels.
    prepared = prepare(rows, p, cfg)
    candidates = []
    for th in range(1, 102):
        m = evaluate(prepared, th / 100., cfg)
        if m["far_h"] <= cfg.target_far and m["active_inter"] <= cfg.max_active:
            candidates.append(((m["hits"], -m["false_alarms"], -m["active_inter"],
                                -abs(th - 50)), th / 100., m))
    _, threshold, result = max(candidates, key=lambda t: t[0])
    return threshold, result


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def protocol(cfg):
    return {k: getattr(cfg, k) for k in ("sop_sec", "sph_sec", "n", "k", "target_far",
            "max_active", "weighting", "noise", "mse", "scope", "batch_size", "lr",
            "seed", "epochs", "patience")}


def train_fold(patient, i, sets, scale, cfg, device, folder):
    train, val, test = sets
    seed = cfg.seed + 1000 * sum(map(ord, patient)) + i
    torch.manual_seed(seed)
    model, vp, epoch, curve = fit(train, val, scale, cfg, device)
    threshold, vm = calibrate(val, vp, cfg)
    # Only now run the frozen model and alarm rule on the outer group.
    ds = Windows(test, scale)
    tp = predict(model, loader(ds, cfg, device), device)
    tm = evaluate(prepare(test, tp, cfg), threshold, cfg)
    tm["auc"] = auc(ds.y, tp)
    folder.mkdir(exist_ok=True, parents=True)
    torch.save(dict(state=model.cpu().state_dict(), patient=patient, fold=i, fs=FS,
                    scale=scale, channels=CHANNELS, threshold=threshold, k=cfg.k, n=cfg.n,
                    protocol=protocol(cfg)), folder / "model.pt")
    np.savez_compressed(folder / "scores.npz", pred=tp, labels=ds.y, file_index=ds.ids,
                        files=np.array([r.path.name for r in test]),
                        times=np.concatenate([r.offset + r.times for r in test]),
                        local_sec=np.concatenate([r.times for r in test]))
    report = dict(patient=patient, fold=i, seed=seed, best_epoch=epoch, curve=curve,
                  threshold=threshold, validation=vm, test=tm, protocol=protocol(cfg),
                  files={name: [r.path.name for r in rs]
                         for name, rs in zip(("train", "validation", "test"), sets)})
    write_json(folder / "metrics.json", report)
    print(f"  TEST {tm['hits']}/{tm['events']} FAR/h={tm['far_h']} threshold={threshold}", flush=True)
    return report


def summarize(reports):
    ms = [r["test"] for r in reports]
    hits = sum(m["hits"] for m in ms)
    events = sum(m["events"] for m in ms)
    fp = sum(m["false_alarms"] for m in ms)
    hours = sum(m["inter_hours"] for m in ms)
    leads = [e["lead_sec"] for m in ms for e in m["details"] if e["hit"]]
    return dict(folds=len(ms), hits=hits, events=events,
                sensitivity=hits / events if events else None,
                inter_hours=hours, false_alarms=fp, far_h=fp / hours if hours else None,
                median_lead_sec=float(np.median(leads)) if leads else None)


def experiment(cfg, device):
    names = PDNET_PATIENTS if cfg.patients == "all" else list(dict.fromkeys(
        name.strip() for name in cfg.patients.split(",") if name.strip()))
    if not names or any(not name.isalnum() for name in names):
        raise ValueError("Use comma-separated patient IDs or all")
    cfg.out.mkdir(exist_ok=True, parents=True)
    manifest = cfg.out / "config.json"
    settings = dict(protocol=protocol(cfg), patients=names, root=str(cfg.root.resolve()),
                    max_folds=cfg.max_folds, audit=cfg.audit)
    if manifest.exists():
        if not cfg.resume or json.loads(manifest.read_text(encoding="utf8")) != settings:
            raise ValueError("Use a fresh --out, or --resume with exactly the same settings.")
    elif any(cfg.out.iterdir()):
        raise ValueError("Use an empty output folder")
    else:
        write_json(manifest, settings)
    reports, problems, audit = [], [], []
    n_known = n_requested = 0
    for name in names:
        try:
            records, scale = load_records(cfg.root / name, cfg)
        except (OSError, ValueError, KeyError) as exc:
            problems.append(dict(patient=name, reason=str(exc)))
            print(name, exc, flush=True)
            continue
        groups = make_groups(records)
        n_known += sum(len(r.events) for r in records)
        if not groups:
            problems.append(dict(patient=name, reason="No annotated events"))
        for i, group in enumerate(groups):
            if cfg.max_folds and i >= cfg.max_folds:
                break
            n_requested += 1
            info = dict(patient=name, fold=i, test_events=sum(len(r.events) for r in group),
                        test_files=[r.path.name for r in group])
            audit.append(info)
            try:
                sets = split(groups, i)
            except ValueError as exc:
                info["error"] = str(exc)
                problems.append(info)
                print(name, i, exc, flush=True)
                continue
            info["counts"] = [counts(rows) for rows in sets]
            print(name, i, "train/val/test", info["counts"], flush=True)
            if cfg.audit:
                continue
            folder = cfg.out / name / f"fold_{i:02d}"
            result = folder / "metrics.json"
            if cfg.resume and all((folder / f).is_file() for f in ("metrics.json", "scores.npz", "model.pt")):
                report = json.loads(result.read_text(encoding="utf8"))
                if (report["protocol"] != protocol(cfg) or report["files"]["test"] != info["test_files"]):
                    raise ValueError("Incompatible saved fold")
            else:
                report = train_fold(name, i, sets, scale, cfg, device, folder)
            reports.append(report)
    write_json(cfg.out / "audit.json", dict(requested_folds=n_requested, known_events=n_known,
                                            folds=audit, problems=problems))
    if not cfg.audit:
        by_patient = {n: summarize([r for r in reports if r["patient"] == n]) for n in names}
        values = [x["sensitivity"] for x in by_patient.values() if x["events"]]
        summary = summarize(reports)
        summary.update(known_events=n_known, requested_folds=n_requested,
                       complete=not problems and summary["events"] == n_known and bool(reports),
                       patient_mean_sensitivity=float(np.mean(values)) if values else None,
                       by_patient=by_patient, problems=problems)
        write_json(cfg.out / "summary.json", summary)
        print("Summary:", {k: v for k, v in summary.items() if k not in ("by_patient", "problems")})
    if problems:
        raise SystemExit(f"Incomplete: {len(problems)} issues. See {cfg.out / 'audit.json'}")


def infer(cfg, device):
    ck = torch.load(cfg.checkpoint, map_location="cpu", weights_only=True)
    x = read_array(cfg.predict)
    if ck["fs"] != FS or ck["channels"] != CHANNELS:
        raise ValueError("Incompatible model")
    model = PDNetPrediction()
    model.load_state_dict(ck["state"])
    model.to(device)
    rec = Record(cfg.predict, 0., [], np.zeros(x.shape[1] // WIN, np.int8))
    probs = predict(model, loader(Windows([rec], ck["scale"]), cfg, device), device)
    idx, _ = alarm_indices(votes(probs, ck["k"], ck["n"]), ck["threshold"])
    cfg.out.mkdir(parents=True, exist_ok=True)
    dest = cfg.out / (cfg.predict.stem + "_prediction.json")
    if dest.exists():
        raise FileExistsError(dest)
    write_json(dest, dict(patient=ck["patient"], fold=ck["fold"], file=cfg.predict.name,
                          threshold=ck["threshold"], k=ck["k"], n=ck["n"],
                          times_sec=rec.times.tolist(), pred=probs.tolist(),
                          alarms_sec=rec.times[idx].tolist()))
    print(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.home() / "simulation/epilepsy_repro_full/pdnet")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--patients", default="chb01")
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--gpu", type=int, default=0, help="-1 for CPU")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--noise", type=float, default=.05, help="Gaussian SD in microvolts")
    ap.add_argument("--weighting", choices=["balanced", "original", "uniform"], default="balanced")
    ap.add_argument("--mse", type=float, default=1.)
    ap.add_argument("--scope", choices=["unlabeled", "all"], default="unlabeled")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--k", type=int, default=9)
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--target-far", type=float, default=.05)
    ap.add_argument("--max-active", type=float, default=.05)
    ap.add_argument("--sop-sec", type=int, default=300)
    ap.add_argument("--sph-sec", type=int, default=0)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--predict", type=Path, help="one filtered int16 .npy file")
    cfg = ap.parse_args()
    if not (1 <= cfg.k <= cfg.n and 0 <= cfg.max_active <= 1 and cfg.target_far >= 0
            and cfg.sph_sec >= 0 and STEP * 2 <= cfg.sop_sec <= 1800
            and cfg.sph_sec + cfg.sop_sec <= GUARD and cfg.max_folds >= 0
            and min(cfg.batch_size, cfg.epochs, cfg.patience) > 0 and cfg.workers >= 0
            and cfg.lr > 0 and cfg.noise >= 0 and cfg.mse >= 0):
        ap.error("Invalid hyperparameters or alarm protocol")
    if bool(cfg.predict) != bool(cfg.checkpoint) or (cfg.predict and cfg.audit):
        ap.error("Use --predict and --checkpoint together without --audit")
    cuda = not cfg.audit and cfg.gpu >= 0 and torch.cuda.is_available()
    device = torch.device(f"cuda:{cfg.gpu}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(device)
    else:
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print("device:", device, flush=True)
    if cfg.predict:
        infer(cfg, device)
    else:
        experiment(cfg, device)


if __name__ == "__main__":
    main()
