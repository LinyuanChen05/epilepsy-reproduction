#!/usr/bin/env python
"""PDNet prediction with long temporal context.

Each sample contains T consecutive 2 s windows.  The PDNet shared stem
is applied per window, then a GRU, Transformer encoder, or temporal
mean aggregates the sequence; the model predicts the preictal state of
the last window.
This is prediction-only: no detection head is trained.

The purpose is to test whether minute-scale context is the missing
signal in PDNet prediction.  It is deliberately separate from the paper
reproduction and does not change detection results.
"""
import argparse
import copy
import gc
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from pdnet_full import (
    FS, N_CH, PRE_LABEL_SEC, SIH_SEC, SOP_MAX, WIN, WIN_SEC,
    SharedStem, build_windows, focal_loss, load_patient,
)


class SeqDataset(Dataset):
    def __init__(self, items, scale=10.0):
        self.items = items
        self.scale = float(scale)
        self._cache = {}

    def __len__(self):
        return len(self.items)

    def _arr(self, path):
        if path is None:
            return None
        key = str(path)
        a = self._cache.get(key)
        if a is None:
            a = np.load(key, mmap_mode="r")
            self._cache[key] = a
        return a

    def __getitem__(self, idx):
        seq, label = self.items[idx]
        xs = []
        for w in seq:
            if w is None:
                xs.append(torch.zeros(N_CH, WIN, dtype=torch.float32))
            else:
                a = self._arr(w.path)
                x = a[:, w.start:w.start + WIN].astype(np.float32) / self.scale
                xs.append(torch.from_numpy(x))
        return torch.stack(xs, dim=0), int(label)


class TemporalPredNet(nn.Module):
    def __init__(self, temporal="gru", hidden=128, context=5,
                 transformer_layers=1, nhead=8, dim_feedforward=512,
                 dropout=0.1):
        super().__init__()
        self.shared = SharedStem()
        self.temporal = temporal
        if temporal == "gru":
            self.gru = nn.GRU(256, hidden, batch_first=True)
            self.fc = nn.Linear(hidden, 2)
        elif temporal == "transformer":
            self.norm = nn.LayerNorm(256)
            self.cls = nn.Parameter(torch.zeros(1, 1, 256))
            self.pos = nn.Parameter(torch.zeros(1, context + 1, 256))
            layer = nn.TransformerEncoderLayer(
                d_model=256, nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout, activation="gelu",
                batch_first=True, norm_first=True)
            self.encoder = nn.TransformerEncoder(
                layer, num_layers=transformer_layers,
                enable_nested_tensor=False)
            self.fc = nn.Linear(256, 2)
        else:
            self.fc = nn.Linear(256, 2)

    def forward(self, x):
        # x: (B, T, 16, 512)
        b, t = x.shape[0], x.shape[1]
        feat = self.shared(x.reshape(b * t, N_CH, WIN))
        feat = feat.mean(dim=2).reshape(b, t, 256)
        if self.temporal == "gru":
            out, _ = self.gru(feat)
            z = out[:, -1]
        elif self.temporal == "transformer":
            z = torch.cat([self.cls.expand(b, -1, -1), feat], dim=1)
            z = self.norm(z + self.pos[:, :t + 1])
            z = self.encoder(z)[:, 0]
        else:
            z = feat.mean(dim=1)
        return self.fc(z)


def build_sequences(windows, context, train, heldout_lo=None, heldout_hi=None):
    items = []
    for i, w in enumerate(windows):
        seq = []
        ok = True
        for j in range(context - 1, -1, -1):
            k = i - j
            if k < 0:
                if train:
                    ok = False
                    break
                seq.append(None)
                continue
            q = windows[k]
            if q.path != w.path or q.start != w.start - j * WIN:
                if train:
                    ok = False
                    break
                seq.append(None)
                continue
            seq.append(q)
        if not ok:
            continue
        if train:
            if w.pred_label not in (0, 1):
                continue
            if heldout_lo is not None:
                if any(x is not None and x.gend > heldout_lo
                       and x.gstart < heldout_hi for x in seq):
                    continue
            items.append((seq, w.pred_label))
        else:
            items.append((seq, -1))
    return items


def split_items(items, seed, val_frac=0.2):
    """Split by EDF file so neighbouring sequences cannot leak context."""
    groups = {}
    for item in items:
        seq, _ = item
        key = str(seq[-1].path)
        groups.setdefault(key, []).append(item)
    files = list(groups)
    rng = random.Random(seed)
    rng.shuffle(files)
    if len(files) < 2:
        rng.shuffle(items)
        n_val = max(1, int(round(len(items) * val_frac)))
        return items[n_val:], items[:n_val]

    target = max(1, int(round(len(items) * val_frac)))
    val_files, n_val = [], 0
    for f in files:
        if val_files and n_val >= target:
            break
        val_files.append(f)
        n_val += len(groups[f])

    def has_class(group, label):
        return any(x[1] == label for x in group)

    val_items = [x for f in val_files for x in groups[f]]
    train_files = [f for f in files if f not in set(val_files)]
    train_items = [x for f in train_files for x in groups[f]]
    # Ensure class coverage when possible by swapping one file.
    for label in (1, 0):
        if not has_class(val_items, label) and any(
                has_class(groups[f], label) for f in train_files):
            donor = next(f for f in train_files
                         if has_class(groups[f], label))
            victim = next((f for f in val_files
                           if not has_class(groups[f], label)), val_files[0])
            val_files.remove(victim)
            val_files.append(donor)
            train_files.remove(donor)
            train_files.append(victim)
            val_items = [x for f in val_files for x in groups[f]]
            train_items = [x for f in train_files for x in groups[f]]
    return train_items, val_items


def make_loader(items, batch_size, shuffle, workers):
    return DataLoader(SeqDataset(items), batch_size=batch_size,
                      shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available())


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, count = 0.0, 0
    probs, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if training:
                loss.backward()
                optimizer.step()
        total += loss.item() * y.numel()
        count += y.numel()
        probs.append(torch.softmax(logits.detach(), dim=1)[:, 1].cpu().numpy())
        labels.append(y.detach().cpu().numpy())
    if not probs:
        return float("nan"), float("nan")
    from sklearn.metrics import roc_auc_score
    p = np.concatenate(probs)
    y = np.concatenate(labels)
    auc = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    return total / max(1, count), auc


def alarms(times, probs, threshold, k=9, n=15):
    q, out = [], []
    for t, p in zip(times, probs):
        q.append(bool(p >= threshold))
        if len(q) > n:
            q.pop(0)
        if len(q) == n and sum(q) >= k:
            out.append(float(t))
    return out


def evaluate(p, heldout, probs, labels, threshold=0.5):
    onset, end = p.seizures[heldout]
    times = np.asarray([w.gend for w in p.windows])
    al = alarms(times, probs, threshold)
    tmap = dict(zip(times.tolist(), labels.tolist()))
    # APT from other training seizures.
    leads = []
    for j, (s0, _) in enumerate(p.seizures):
        if j == heldout:
            continue
        cand = [t for t in al if s0 - SOP_MAX <= t < s0]
        if cand:
            leads.append(s0 - min(cand))
    apt = float(np.mean(leads)) if leads else SOP_MAX
    sop = min(SOP_MAX, max(0.0, apt))
    pre = [t for t in al if onset - sop <= t < onset]
    success = bool(pre)
    fa = 0
    for t in al:
        if onset - sop <= t < onset:
            continue
        if tmap.get(t, -1) == 0:
            fa += 1
    inter = float(np.sum(labels == 0)) * WIN_SEC / 3600.0
    far = fa / inter if inter > 0 else float("nan")
    mask = labels >= 0
    from sklearn.metrics import roc_auc_score
    auc = (float(roc_auc_score(labels[mask], probs[mask]))
           if mask.sum() and len(np.unique(labels[mask])) > 1 else float("nan"))
    return success, far, auc, fa, sop


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet")
    ap.add_argument("--out", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet_temporal_pilot")
    ap.add_argument("--patients", default="chb03,chb10")
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--context-windows", type=int, default=15)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--temporal", choices=("gru", "mean", "transformer"),
                    default="gru")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--transformer-layers", type=int, default=1)
    ap.add_argument("--nhead", type=int, default=8)
    ap.add_argument("--dim-feedforward", type=int, default=512)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pred-threshold", type=float, default=0.5)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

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

    all_rows = []
    for name in [x.strip() for x in args.patients.split(",") if x.strip()]:
        p = load_patient(name, args.root, 30 * 60)
        build_windows(p)
        rows = []
        for heldout in range(len(p.seizures)):
            if args.max_folds and heldout >= args.max_folds:
                break
            onset, end = p.seizures[heldout]
            lo, hi = onset - SIH_SEC, end + SIH_SEC
            train_items = build_sequences(
                p.windows, args.context_windows, True, lo, hi)
            test_items = build_sequences(
                p.windows, args.context_windows, False)
            if not train_items:
                continue
            train_items, val_items = split_items(
                train_items, args.seed + 1000 * heldout, args.val_frac)
            train_loader = make_loader(
                train_items, args.batch_size, True, args.workers)
            val_loader = make_loader(
                val_items, args.eval_batch, False, args.workers)
            test_loader = make_loader(
                test_items, args.eval_batch, False, args.workers)
            model = TemporalPredNet(
                args.temporal, args.hidden, args.context_windows,
                args.transformer_layers, args.nhead,
                args.dim_feedforward, args.dropout).to(device)
            tag = f"{name}_sz{heldout:02d}"
            print(f"[{tag}] params="
                  f"{sum(p.numel() for p in model.parameters()):,}", flush=True)
            opt = torch.optim.Adam(model.parameters(), lr=args.lr)
            print(f"\n[{tag}] ctx={args.context_windows} "
                  f"train={len(train_items)} val={len(val_items)} "
                  f"test={len(test_items)}", flush=True)
            best, best_state, best_ep, bad = float("inf"), None, 0, 0
            for ep in range(1, args.epochs + 1):
                tr_loss, tr_auc = run_epoch(
                    model, train_loader, device, opt)
                va_loss, va_auc = run_epoch(
                    model, val_loader, device, None)
                print(f"[{tag}] epoch {ep:02d}/{args.epochs} "
                      f"train {tr_loss:.4f}/{tr_auc:.4f} "
                      f"val {va_loss:.4f}/{va_auc:.4f}", flush=True)
                if va_loss < best - 1e-5:
                    best, best_ep = va_loss, ep
                    best_state = copy.deepcopy(model.state_dict())
                    bad = 0
                else:
                    bad += 1
                    if bad >= args.patience:
                        break
            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()
            probs = []
            with torch.no_grad():
                for x, _ in test_loader:
                    x = x.to(device, non_blocking=True)
                    probs.append(torch.softmax(model(x), dim=1)[:, 1].cpu().numpy())
            probs = np.concatenate(probs)
            labels = []
            for w in p.windows:
                if (w.gstart >= onset - PRE_LABEL_SEC - 1e-9
                        and w.gend <= onset + 1e-9):
                    labels.append(1)
                elif w.pred_label == 0:
                    labels.append(0)
                else:
                    labels.append(-1)
            labels = np.asarray(labels, dtype=int)
            times = np.asarray([w.gend for w in p.windows], dtype=float)
            np.savez_compressed(
                args.out / f"pdnet_{name}_sz{heldout:02d}_probs.npz",
                pred=probs.astype(np.float32),
                times=times.astype(np.float64),
                auc_labels=labels.astype(np.int16))
            success, far, auc, fa, sop = evaluate(
                p, heldout, probs, labels, args.pred_threshold)
            rows.append({
                "heldout": int(heldout),
                "success": bool(success),
                "far": float(far),
                "auc": float(auc),
                "false_alarms": int(fa),
                "sop": float(sop),
                "best_epoch": int(best_ep),
            })
            print(f"[{tag}] Sn={success} AUC={auc:.4f} FAR={far:.4f} "
                  f"FA={fa} b={best_ep}", flush=True)
            del train_loader, val_loader, test_loader, model, opt
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if rows:
            all_rows.append({"patient": name, "folds": rows})
            meta_folds = [{
                "heldout": r["heldout"],
                "onset": float(p.seizures[r["heldout"]][0]),
                "end": float(p.seizures[r["heldout"]][1]),
                "auc": r["auc"],
                "far": r["far"],
                "success": r["success"],
                "sop": r["sop"],
            } for r in rows]
            (args.out / f"patient_{name}.json").write_text(
                json.dumps({"patient": name, "folds": meta_folds}, indent=2))
            n = len(rows)
            print(f"{name}: folds={n} Sn={sum(r['success'] for r in rows)}/"
                  f"{n}", flush=True)

    n = sum(len(p["folds"]) for p in all_rows)
    out = {
        "patients": all_rows,
        "args": vars(args),
        "overall": {
            "folds": n,
            "sn": sum(r["success"] for p in all_rows
                      for r in p["folds"]) / n if n else float("nan"),
            "far": float(np.nanmean([r["far"] for p in all_rows
                                     for r in p["folds"]]))
            if n else float("nan"),
            "auc": float(np.nanmean([r["auc"] for p in all_rows
                                     for r in p["folds"]]))
            if n else float("nan"),
        },
    }
    path = args.out / "pdnet_temporal_results.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    print("\n============ TEMPORAL PREDICTION SUMMARY ============")
    print(f"folds={n} Sn={out['overall']['sn']*100:.2f}% "
          f"FAR={out['overall']['far']:.4f}/h "
          f"AUC={out['overall']['auc']:.4f}")
    print("saved:", path)


if __name__ == "__main__":
    main()
