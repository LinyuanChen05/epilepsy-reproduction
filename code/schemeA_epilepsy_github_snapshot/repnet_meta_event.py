#!/usr/bin/env python
"""Event-level metacognitive layer for RepNet-MMCD (no EWC).

For each held-out seizure, one of the other seizures is reserved as a
meta-validation seizure.  The base RepNet is trained without that
seizure; its alarms on the meta-validation seizure provide event-level
training samples for the meta-head.  The meta-head is then applied to
all test windows and evaluated with the same 8/10 event postprocessing.

This avoids the previous window-level meta-training mismatch and the
tiny random validation split.  It is still a pilot: one meta-validation
seizure gives few positive alarms.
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
    make_loader, point_region, postprocess, preictal_bounds,
    split_train_val, width_triplet,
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


def event_features(base, mcd, mmcd, threshold, n=10):
    base = np.clip(base, 1e-6, 1 - 1e-6)
    mcd = np.clip(mcd, 1e-6, 1 - 1e-6)
    mmcd = np.clip(mmcd, 1e-6, 1 - 1e-6)
    out = np.zeros((len(base), 8), dtype=np.float32)
    for i in range(len(base)):
        lo = max(0, i - n + 1)
        local = mmcd[lo:i + 1]
        unc = 0.5 * (abs(base[i] - mcd[i]) + abs(mcd[i] - mmcd[i]))
        ent = -(mmcd[i] * math.log(mmcd[i])
                + (1 - mmcd[i]) * math.log(1 - mmcd[i]))
        out[i] = [mmcd[i], mcd[i], base[i], unc, ent,
                  float(local.max()), float(local.mean()),
                  float(np.sum(local >= threshold))]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "repnet")
    ap.add_argument("--out", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "repnet_meta_event_pilot")
    ap.add_argument("--patients", default="chb03")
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
    ap.add_argument("--pred-threshold", type=float, default=0.1)
    ap.add_argument("--meta-alarm-threshold", type=float, default=0.02,
                    help="threshold used only to harvest meta-validation alarms")
    ap.add_argument("--meta-k", type=int, default=1,
                    help="k used only for meta-validation event harvesting")
    ap.add_argument("--meta-n", type=int, default=1,
                    help="n used only for meta-validation event harvesting")
    ap.add_argument("--meta-refractory", type=float, default=0.0,
                    help="refractory used only for meta-validation harvesting")
    ap.add_argument("--meta-threshold", type=float, default=0.5)
    ap.add_argument("--meta-val-count", type=int, default=1)
    ap.add_argument("--meta-C", type=float, default=0.1)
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

    all_rows = []
    for name in [x.strip() for x in args.patients.split(",") if x.strip()]:
        p = load_patient(name, args.root, 30 * 60)
        build_windows(p)
        rows = []
        for heldout in range(len(p.seizures)):
            if args.max_folds and heldout >= args.max_folds:
                break
            tasks = [j for j in range(len(p.seizures)) if j != heldout]
            n_meta = max(1, min(args.meta_val_count, max(1, len(tasks) - 1)))
            start = heldout % len(tasks)
            meta_vals = [tasks[(start + i) % len(tasks)]
                         for i in range(n_meta)]
            train_tasks = [j for j in tasks if j not in meta_vals]
            train_segments = [
                seg for j in train_tasks for seg in p.pre_segments_by_sz[j]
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
            print(f"\n[{tag}] tasks={train_tasks} meta_vals={meta_vals} "
                  f"train={len(train_items)} val={len(val_items)}",
                  flush=True)
            model, info = fit_model(
                args, train_items, val_items, p.test_items, device, tag)

            test_loader = make_loader(
                p.test_items, args.eval_batch, False, args.workers, 10.0)
            b, mcd, mmcd, _ = infer_modes(model, test_loader, device)
            labels = heldout_test_labels(p, heldout)
            base_met = evaluate_loso(
                p, heldout, mmcd, labels, threshold=args.pred_threshold)

            # Event-level meta training on the reserved seizures.
            alarms = postprocess(
                p.test_times, mmcd, k=args.meta_k, n=args.meta_n,
                threshold=args.meta_alarm_threshold,
                refractory=args.meta_refractory)
            if not alarms:
                print(f"[{tag}] meta harvest empty; "
                      f"max test mmcd={float(np.max(mmcd)):.6f}", flush=True)
            tmap = {float(t): i for i, t in enumerate(p.test_times)}
            meta_bounds = [preictal_bounds(p.seizures[j][0])
                           for j in meta_vals]
            x_all = event_features(b, mcd, mmcd,
                                   args.meta_alarm_threshold)
            X, y = [], []
            for t in alarms:
                idx = tmap.get(float(t))
                if idx is None:
                    continue
                in_meta_pre = any(p0 <= t < p1 for p0, p1 in meta_bounds)
                if in_meta_pre:
                    X.append(x_all[idx])
                    y.append(1)
                elif point_region(t, p.seizures) == 0:
                    X.append(x_all[idx])
                    y.append(0)
            meta_met = {"success": False, "auc": float("nan"),
                        "false_alarms": 0, "fpr": float("nan")}
            if len(X) >= 4 and len(np.unique(y)) > 1:
                X = np.asarray(X, dtype=float)
                y = np.asarray(y, dtype=int)
                scaler = StandardScaler()
                Xs = scaler.fit_transform(X)
                clf = LogisticRegression(
                    C=args.meta_C, class_weight="balanced",
                    max_iter=2000, solver="liblinear")
                clf.fit(Xs, y)
                scores = clf.predict_proba(
                    scaler.transform(x_all))[:, 1]
                meta_met = evaluate_loso(
                    p, heldout, scores, labels,
                    threshold=args.meta_threshold)

            rows.append({
                "heldout": int(heldout),
                "meta_vals": [int(j) for j in meta_vals],
                "base_success": bool(base_met["success"]),
                "base_auc": float(base_met["auc"]),
                "base_fpr": float(base_met["fpr"]),
                "meta_success": bool(meta_met["success"]),
                "meta_auc": float(meta_met["auc"]),
                "meta_fpr": float(meta_met["fpr"]),
                "meta_alarms": len(y),
                "meta_positive": int(np.sum(y)) if len(y) else 0,
            })
            print(f"[{tag}] base Sn={base_met['success']} "
                  f"AUC={base_met['auc']:.4f} FPR={base_met['fpr']:.4f} | "
                  f"meta Sn={meta_met['success']} AUC={meta_met['auc']:.4f} "
                  f"FPR={meta_met['fpr']:.4f} | meta_events={len(y)}",
                  flush=True)
            del test_loader, model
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
    path = args.out / "repnet_meta_event_results.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    print("\n============ EVENT META SUMMARY ============")
    print(f"folds={n} base Sn={out['overall']['base_sn']*100:.2f}% "
          f"meta Sn={out['overall']['meta_sn']*100:.2f}%")
    print(f"base AUC={out['overall']['base_auc']:.4f} "
          f"meta AUC={out['overall']['meta_auc']:.4f}")
    print("saved:", path)


if __name__ == "__main__":
    main()
