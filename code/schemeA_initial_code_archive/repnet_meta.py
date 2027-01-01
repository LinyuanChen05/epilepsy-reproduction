#!/usr/bin/env python
"""RepNet-MMCD + metacognitive calibration layer (no EWC).

Each held-out seizure uses the normal patient-specific RepNet training:
all other seizures are used for training, with a validation split from
the training items.  A small logistic meta-head is fitted on validation
MCD/MMCD features and evaluated on the held-out seizure.  No sequential
task training, no EWC penalty and no weight pruning.
"""
import argparse
import gc
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from repnet_full import (
    FS, WIN_SEC, build_pre_items_from_segments, build_windows,
    evaluate_loso, fit_model, heldout_test_labels, load_patient,
    make_loader, split_train_val, width_triplet,
)


def infer_modes(model, loader, device, T=5, D=2):
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    base, mcd, labels = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            base.append(torch.softmax(model(x), dim=1)[:, 1].cpu().numpy())
            acc = 0.0
            for _ in range(T):
                acc = acc + torch.softmax(model(x), dim=1)[:, 1]
            mcd.append((acc / T).cpu().numpy())
            labels.append(y.numpy())
    model.eval()
    base = np.concatenate(base) if base else np.zeros(0)
    mcd = np.concatenate(mcd) if mcd else np.zeros(0)
    y = np.concatenate(labels) if labels else np.zeros(0, dtype=int)
    mmcd = mcd.copy()
    for i in range(0, len(mmcd), D):
        j = min(i + D, len(mmcd))
        mmcd[i:j] = mmcd[i:j].mean()
    return base, mcd, mmcd, y


def meta_features(base, mcd, mmcd):
    base = np.clip(base, 1e-6, 1 - 1e-6)
    mcd = np.clip(mcd, 1e-6, 1 - 1e-6)
    mmcd = np.clip(mmcd, 1e-6, 1 - 1e-6)
    unc = 0.5 * (np.abs(base - mcd) + np.abs(mcd - mmcd))
    ent = -(mmcd * np.log(mmcd) + (1 - mmcd) * np.log(1 - mmcd))
    return np.stack([base, mcd, mmcd, unc, ent], axis=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "repnet")
    ap.add_argument("--out", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "repnet_meta_pilot")
    ap.add_argument("--patients", default="chb01,chb03,chb10")
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--fc-lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--widths", type=width_triplet, default=(16, 32, 64))
    ap.add_argument("--pred-threshold", type=float, default=0.5)
    ap.add_argument("--meta-threshold", type=float, default=0.5)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-batches", type=int, default=0)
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

    patients = [x.strip() for x in args.patients.split(",") if x.strip()]
    all_rows = []
    for name in patients:
        p = load_patient(name, args.root, 30 * 60)
        build_windows(p)
        rows = []
        for heldout in range(len(p.seizures)):
            if args.max_folds and heldout >= args.max_folds:
                break
            train_segments = [
                seg for j, segs in enumerate(p.pre_segments_by_sz)
                if j != heldout for seg in segs
            ]
            pre_seconds = sum((b - a) / FS for _, a, b in train_segments)
            inter_seconds = len(p.inter_items) * WIN_SEC
            step_sec = WIN_SEC * (pre_seconds / inter_seconds)
            step_samples = max(1, int(round(step_sec * FS)))
            pre = build_pre_items_from_segments(train_segments, step_samples)
            items = p.inter_items + pre
            seed = args.seed + sum(ord(c) for c in name) + 1000 * heldout
            train_items, val_items = split_train_val(items, seed)
            tag = f"{name}_sz{heldout:02d}"
            print(f"\n[{tag}] train={len(train_items)} "
                  f"val={len(val_items)} test={len(p.test_items)}", flush=True)
            model, info = fit_model(
                args, train_items, val_items, p.test_items, device, tag)

            val_loader = make_loader(
                val_items, args.eval_batch, False, args.workers, 10.0)
            b, mcd, mmcd, y = infer_modes(model, val_loader, device)
            meta = {"auc": float("nan"), "success": False,
                    "false_alarms": 0, "fpr": float("nan")}
            if len(np.unique(y)) > 1:
                scaler = StandardScaler()
                X = scaler.fit_transform(meta_features(b, mcd, mmcd))
                clf = LogisticRegression(
                    class_weight="balanced", max_iter=2000,
                    solver="liblinear")
                clf.fit(X, y)
            else:
                scaler, clf = None, None

            labels = heldout_test_labels(p, heldout)
            test_loader = make_loader(
                p.test_items, args.eval_batch, False, args.workers, 10.0)
            b, mcd, mmcd, _ = infer_modes(model, test_loader, device)
            base_met = evaluate_loso(
                p, heldout, mmcd, labels, threshold=args.pred_threshold)
            if scaler is not None and clf is not None:
                Xt = scaler.transform(meta_features(b, mcd, mmcd))
                score = clf.predict_proba(Xt)[:, 1]
                meta = evaluate_loso(
                    p, heldout, score, labels, threshold=args.meta_threshold)

            rows.append({
                "heldout": int(heldout),
                "base_success": bool(base_met["success"]),
                "base_auc": float(base_met["auc"]),
                "base_fpr": float(base_met["fpr"]),
                "meta_success": bool(meta["success"]),
                "meta_auc": float(meta["auc"]),
                "meta_fpr": float(meta["fpr"]),
            })
            print(f"[{tag}] base Sn={base_met['success']} "
                  f"AUC={base_met['auc']:.4f} FPR={base_met['fpr']:.4f} | "
                  f"meta Sn={meta['success']} AUC={meta['auc']:.4f} "
                  f"FPR={meta['fpr']:.4f}", flush=True)
            del model, val_loader, test_loader
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if rows:
            all_rows.append({"patient": name, "folds": rows})
            n = len(rows)
            print(f"{name}: folds={n} base={sum(r['base_success'] for r in rows)}/"
                  f"{n} meta={sum(r['meta_success'] for r in rows)}/{n}",
                  flush=True)

    n = sum(len(p["folds"]) for p in all_rows)
    out = {
        "patients": all_rows,
        "args": vars(args),
        "overall": {
            "folds": n,
            "base_sn": sum(r["base_success"] for p in all_rows
                           for r in p["folds"]) / n if n else float("nan"),
            "meta_sn": sum(r["meta_success"] for p in all_rows
                           for r in p["folds"]) / n if n else float("nan"),
            "base_auc": float(np.nanmean([r["base_auc"] for p in all_rows
                                         for r in p["folds"]]))
            if n else float("nan"),
            "meta_auc": float(np.nanmean([r["meta_auc"] for p in all_rows
                                         for r in p["folds"]]))
            if n else float("nan"),
        },
    }
    path = args.out / "repnet_meta_results.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    print("\n============ REPNET + META SUMMARY ============")
    print(f"folds={n} base Sn={out['overall']['base_sn']*100:.2f}% "
          f"meta Sn={out['overall']['meta_sn']*100:.2f}%")
    print(f"base AUC={out['overall']['base_auc']:.4f} "
          f"meta AUC={out['overall']['meta_auc']:.4f}")
    print("saved:", path)


if __name__ == "__main__":
    main()
