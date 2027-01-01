#!/usr/bin/env python
"""Normal-only anomaly detector for PDNet prediction.

Only interictal windows are used for training.  A PDNet SharedStem is
used as the encoder and a small transposed-convolution decoder
reconstructs the 16 x 512 input.  The per-window reconstruction error is
the anomaly score; a high score means the window deviates from the
normal training distribution.

Thresholds are quantiles of validation-normal scores.  Evaluation uses
the same 9-of-15 prediction postprocessing as PDNet.  No preictal labels
are used in training or threshold selection.
"""
import argparse
import copy
import gc
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from pdnet_full import (
    N_CH, PRE_LABEL_SEC, SOP_MAX, WIN, WIN_SEC,
    SharedStem, build_windows, load_patient,
)


class NormalWindows(Dataset):
    def __init__(self, windows, scale=10.0):
        self.windows = windows
        self.scale = float(scale)
        self._cache = {}

    def __len__(self):
        return len(self.windows)

    def _arr(self, path):
        key = str(path)
        a = self._cache.get(key)
        if a is None:
            a = np.load(key, mmap_mode="r")
            self._cache[key] = a
        return a

    def __getitem__(self, idx):
        w = self.windows[idx]
        a = self._arr(w.path)
        x = a[:, w.start:w.start + WIN].astype(np.float32) / self.scale
        return torch.from_numpy(x)


class NormalAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared = SharedStem()
        self.dec = nn.Sequential(
            nn.ConvTranspose1d(256, 128, 4, stride=2, padding=1),
            nn.LeakyReLU(0.01, inplace=True),
            nn.ConvTranspose1d(128, 64, 4, stride=2, padding=1),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv1d(64, N_CH, 1),
        )

    def forward(self, x):
        z = self.shared(x)
        return self.dec(z)


def make_loader(windows, batch_size, shuffle, workers):
    return DataLoader(NormalWindows(windows), batch_size=batch_size,
                      shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available())


def score_batch(model, x):
    rec = model(x)
    return ((rec - x) ** 2).mean(dim=(1, 2))


def run_train(model, loader, device, opt):
    model.train()
    total, count = 0.0, 0
    for x in loader:
        x = x.to(device, non_blocking=True)
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x), x)
        loss.backward()
        opt.step()
        total += loss.item() * x.size(0)
        count += x.size(0)
    return total / max(1, count)


def run_scores(model, loader, device):
    model.eval()
    out = []
    with torch.no_grad():
        for x in loader:
            x = x.to(device, non_blocking=True)
            out.append(score_batch(model, x).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def alarms(times, scores, threshold, k=9, n=15):
    q, out = [], []
    for t, s in zip(times, scores):
        q.append(bool(s >= threshold))
        if len(q) > n:
            q.pop(0)
        if len(q) == n and sum(q) >= k:
            out.append(float(t))
    return out


def evaluate(p, heldout, scores, labels, threshold):
    onset, _ = p.seizures[heldout]
    times = np.asarray([w.gend for w in p.windows])
    al = alarms(times, scores, threshold)
    tmap = dict(zip(times.tolist(), labels.tolist()))
    leads = []
    for j, (s0, _) in enumerate(p.seizures):
        if j == heldout:
            continue
        cand = [t for t in al if s0 - SOP_MAX <= t < s0]
        if cand:
            leads.append(s0 - min(cand))
    apt = float(np.mean(leads)) if leads else SOP_MAX
    sop = min(SOP_MAX, max(0.0, apt))
    success = any(onset - sop <= t < onset for t in al)
    fa = 0
    for t in al:
        if onset - sop <= t < onset:
            continue
        if tmap.get(t, -1) == 0:
            fa += 1
    inter = float(np.sum(labels == 0)) * WIN_SEC / 3600.0
    far = fa / inter if inter > 0 else float("nan")
    mask = labels >= 0
    if mask.sum() and len(np.unique(labels[mask])) > 1:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(labels[mask], scores[mask]))
    else:
        auc = float("nan")
    return bool(success), float(far), float(auc), int(fa), sop


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet")
    ap.add_argument("--out", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet_anomaly_pilot")
    ap.add_argument("--patients", default="chb03,chb10")
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--eval-batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--normal-quantile", type=float, default=0.999)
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
            normal = [w for w in p.windows if w.pred_label == 0]
            rng = random.Random(args.seed + 1000 * heldout)
            rng.shuffle(normal)
            n_val = max(1, int(round(len(normal) * args.val_frac)))
            val_windows = normal[:n_val]
            train_windows = normal[n_val:]
            train_loader = make_loader(
                train_windows, args.batch_size, True, args.workers)
            val_loader = make_loader(
                val_windows, args.eval_batch, False, args.workers)
            test_loader = make_loader(
                p.windows, args.eval_batch, False, args.workers)
            model = NormalAE().to(device)
            opt = torch.optim.Adam(model.parameters(), lr=args.lr)
            tag = f"{name}_sz{heldout:02d}"
            print(f"\n[{tag}] normal={len(normal)} "
                  f"train={len(train_windows)} val={len(val_windows)} "
                  f"test={len(p.windows)}", flush=True)
            best, best_state, best_ep, bad = float("inf"), None, 0, 0
            for ep in range(1, args.epochs + 1):
                loss = run_train(model, train_loader, device, opt)
                val_loader2 = make_loader(
                    val_windows, args.eval_batch, False, args.workers)
                model.eval()
                vl, vn = 0.0, 0
                with torch.no_grad():
                    for x in val_loader2:
                        x = x.to(device, non_blocking=True)
                        vl += F.mse_loss(model(x), x).item() * x.size(0)
                        vn += x.size(0)
                del val_loader2
                va = vl / max(1, vn)
                print(f"[{tag}] epoch {ep:02d}/{args.epochs} "
                      f"train={loss:.6f} val={va:.6f}", flush=True)
                if va < best - 1e-8:
                    best, best_ep = va, ep
                    best_state = copy.deepcopy(model.state_dict())
                    bad = 0
                else:
                    bad += 1
                    if bad >= args.patience:
                        break
            if best_state is not None:
                model.load_state_dict(best_state)
            val_scores = run_scores(model, val_loader, device)
            threshold = float(np.quantile(val_scores, args.normal_quantile))
            test_scores = run_scores(model, test_loader, device)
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
            success, far, auc, fa, sop = evaluate(
                p, heldout, test_scores, labels, threshold)
            rows.append({
                "heldout": int(heldout),
                "success": bool(success),
                "far": float(far),
                "auc": float(auc),
                "false_alarms": int(fa),
                "sop": float(sop),
                "threshold": threshold,
                "best_epoch": int(best_ep),
            })
            print(f"[{tag}] Sn={success} AUC={auc:.4f} FAR={far:.4f} "
                  f"FA={fa} thr={threshold:.6f} b={best_ep}", flush=True)
            del train_loader, val_loader, test_loader, model, opt
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if rows:
            all_rows.append({"patient": name, "folds": rows})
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
    path = args.out / "pdnet_anomaly_results.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    print("\n============ NORMAL-ONLY ANOMALY SUMMARY ============")
    print(f"folds={n} Sn={out['overall']['sn']*100:.2f}% "
          f"FAR={out['overall']['far']:.4f}/h "
          f"AUC={out['overall']['auc']:.4f}")
    print("saved:", path)


if __name__ == "__main__":
    main()
