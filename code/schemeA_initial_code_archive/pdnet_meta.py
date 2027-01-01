#!/usr/bin/env python
"""Event-level metacognitive confirmation for saved PDNet predictions.

For each patient and target fold:
  * meta-training events come only from the other folds;
  * one training fold is used as validation to choose the meta threshold;
  * the target fold is never used to fit the meta-head or choose the threshold;
  * event candidates are class-balanced by negative undersampling;
  * Sn/FPR are reported at a fixed validation FAR target, not at 0.5.

Only prediction-branch information is used.  The detection head is not
used, so this remains a first-stage predictor rather than a two-stage
detector-dependent gate.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from sweep_pdnet import alarms as pd_alarms


def build_features(pred, high_threshold, local=10):
    p = np.clip(np.asarray(pred, dtype=np.float64), 1e-6, 1 - 1e-6)
    ent = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    out = np.zeros((len(p), 6), dtype=np.float32)
    for i in range(len(p)):
        lo = max(0, i - local + 1)
        seg = p[lo:i + 1]
        delta = p[i] - p[i - 1] if i > 0 else 0.0
        out[i] = [p[i], ent[i], float(seg.max()), float(seg.mean()),
                  float(np.sum(seg >= high_threshold)), float(delta)]
    return out


def fit_meta(Xtr, ytr, Xte, C):
    if len(Xte) == 0:
        return np.zeros(0, dtype=float)
    if len(Xtr) == 0 or len(np.unique(ytr)) < 2:
        return np.full(len(Xte), 0.5, dtype=float)
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xte = scaler.transform(Xte)
    clf = LogisticRegression(
        C=C, class_weight="balanced", max_iter=2000, solver="liblinear")
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1]


def balance_events(X, y, neg_ratio, seed):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        return X, y
    n_neg = min(len(neg), max(1, int(round(len(pos) * neg_ratio))))
    rng = np.random.default_rng(seed)
    keep = np.concatenate([pos, rng.choice(neg, size=n_neg, replace=False)])
    rng.shuffle(keep)
    return X[keep], y[keep]


def event_metric(score, times, labels, fold, threshold, k, n):
    al = pd_alarms(times, score, threshold, k, n)
    tmap = dict(zip(times.tolist(), labels.tolist()))
    onset = float(fold["onset"])
    end = float(fold["end"])
    sop = float(fold.get("sop", 3600.0))
    pre = [t for t in al if onset - sop <= t < onset]
    success = bool(pre)
    fa = 0
    for t in al:
        if onset - sop <= t < onset:
            continue
        if tmap.get(t, -1) == 0:
            fa += 1
    inter = float(np.sum(labels == 0)) * 2.0 / 3600.0
    far = fa / inter if inter > 0 else float("nan")
    mask = labels >= 0
    if mask.sum() and len(np.unique(labels[mask])) > 1:
        auc = float(roc_auc_score(labels[mask], score[mask]))
    else:
        auc = float("nan")
    return success, fa, far, auc


def select_threshold(score, times, labels, fold, grid, target_far, k, n):
    rows = []
    for thr in grid:
        ok, fa, far, _ = event_metric(
            score, times, labels, fold, thr, k, n)
        rows.append((thr, ok, fa, far))
    eligible = [r for r in rows if r[3] <= target_far]
    if eligible:
        return max(eligible, key=lambda r: (r[1], -r[3]))
    return min(rows, key=lambda r: (r[3], -r[1]))


def collect_events(raw, feats, fold_list, args):
    X, y = [], []
    for j in fold_list:
        p, t, labels = raw[j]
        al = pd_alarms(t, p, args.meta_alarm_threshold,
                       args.meta_k, args.meta_n)
        tmap = {float(x): i for i, x in enumerate(t)}
        for at in al:
            idx = tmap.get(float(at))
            if idx is None:
                continue
            lab = int(labels[idx])
            if lab not in (0, 1):
                continue
            X.append(feats[j][idx])
            y.append(lab)
    return X, y


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet_runs")
    ap.add_argument("--out", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet_meta_results.json")
    ap.add_argument("--patients", default="chb03,chb10")
    ap.add_argument("--pred-threshold", type=float, default=0.5)
    ap.add_argument("--target-far", type=float, default=0.01)
    ap.add_argument("--threshold-grid", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    ap.add_argument("--meta-alarm-threshold", type=float, default=0.05)
    ap.add_argument("--meta-k", type=int, default=1)
    ap.add_argument("--meta-n", type=int, default=1)
    ap.add_argument("--local-windows", type=int, default=10)
    ap.add_argument("--meta-C", type=float, default=0.1)
    ap.add_argument("--neg-ratio", type=float, default=1.0)
    ap.add_argument("--event-balance", choices=("none", "undersample"),
                    default="undersample")
    ap.add_argument("--k", type=int, default=9)
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    grid = [float(x) for x in args.threshold_grid.split(",") if x.strip()]

    names = [x.strip() for x in args.patients.split(",") if x.strip()]
    results = []
    for name in names:
        pf = args.root / f"patient_{name}.json"
        meta = json.loads(pf.read_text())
        folds = meta["folds"]
        raw, feats = {}, {}
        for f in folds:
            k = int(f["heldout"])
            z = np.load(args.root / f"pdnet_{name}_sz{k:02d}_probs.npz")
            pred = np.asarray(z["pred"], dtype=float)
            times = np.asarray(z["times"], dtype=float)
            labels = np.asarray(z["auc_labels"], dtype=int)
            raw[k] = (pred, times, labels)
            feats[k] = build_features(
                pred, args.meta_alarm_threshold, args.local_windows)

        fold_map = {int(f["heldout"]): f for f in folds}
        rows = []
        for target in sorted(raw):
            train_folds = [j for j in raw if j != target]
            val_fold = train_folds[0] if len(train_folds) > 1 else None
            if val_fold is None:
                rows.append({"heldout": target, "threshold": 0.5,
                             "meta_train_events": 0})
                continue

            Xt, yt = collect_events(
                raw, feats, [j for j in train_folds if j != val_fold], args)
            if args.event_balance == "undersample":
                Xt, yt = balance_events(Xt, yt, args.neg_ratio, args.seed)
            Xtr = np.asarray(Xt, dtype=float)
            ytr = np.asarray(yt, dtype=int)
            val_score = fit_meta(
                Xtr, ytr, feats[val_fold], args.meta_C)
            thr, val_ok, val_fa, val_far = select_threshold(
                val_score, raw[val_fold][1], raw[val_fold][2],
                fold_map[val_fold], grid, args.target_far, args.k, args.n)

            Xf, yf = collect_events(raw, feats, train_folds, args)
            if args.event_balance == "undersample":
                Xf, yf = balance_events(Xf, yf, args.neg_ratio, args.seed + 1)
            score = fit_meta(np.asarray(Xf, dtype=float),
                             np.asarray(yf, dtype=int),
                             feats[target], args.meta_C)
            meta_ok, meta_fa, meta_far, meta_auc = event_metric(
                score, raw[target][1], raw[target][2], fold_map[target],
                thr, args.k, args.n)
            base_ok, base_fa, base_far, base_auc = event_metric(
                raw[target][0], raw[target][1], raw[target][2],
                fold_map[target], args.pred_threshold, args.k, args.n)
            rows.append({
                "heldout": target,
                "val_fold": val_fold,
                "threshold": float(thr),
                "val_sn": bool(val_ok),
                "val_far": float(val_far),
                "meta_train_events": len(yf),
                "meta_positive": int(np.sum(np.asarray(yf) == 1))
                if len(yf) else 0,
                "base_success": bool(base_ok),
                "base_far": float(base_far),
                "base_auc": float(base_auc),
                "meta_success": bool(meta_ok),
                "meta_far": float(meta_far),
                "meta_auc": float(meta_auc),
            })
            print(f"{name}_sz{target:02d}: val_fold={val_fold} thr={thr:.2f} "
                  f"base Sn={base_ok} FAR={base_far:.4f} | "
                  f"meta Sn={meta_ok} FAR={meta_far:.4f} "
                  f"events={len(yf)}", flush=True)

        n = len(rows)
        base_sn = sum(r["base_success"] for r in rows) / n
        meta_sn = sum(r["meta_success"] for r in rows) / n
        base_far = np.nanmean([r["base_far"] for r in rows])
        meta_far = np.nanmean([r["meta_far"] for r in rows])
        base_auc = np.nanmean([r["base_auc"] for r in rows])
        meta_auc = np.nanmean([r["meta_auc"] for r in rows])
        results.append({
            "patient": name, "folds": n,
            "base": {"sensitivity": base_sn, "fpr_mean": base_far,
                     "auc": base_auc},
            "meta": {"sensitivity": meta_sn, "fpr_mean": meta_far,
                     "auc": meta_auc},
            "folds_detail": rows,
        })
        print(f"{name}: folds={n} base Sn={base_sn*100:.2f}% "
              f"FPR={base_far:.4f} AUC={base_auc:.4f} | "
              f"meta Sn={meta_sn*100:.2f}% FPR={meta_far:.4f} "
              f"AUC={meta_auc:.4f}", flush=True)

    n = sum(r["folds"] for r in results)
    out = {
        "patients": results,
        "overall": {
            "folds": n,
            "base_sn": sum(r["base"]["sensitivity"] * r["folds"]
                           for r in results) / n if n else float("nan"),
            "meta_sn": sum(r["meta"]["sensitivity"] * r["folds"]
                           for r in results) / n if n else float("nan"),
            "base_fpr": float(np.nanmean([r["base"]["fpr_mean"]
                                          for r in results]))
            if results else float("nan"),
            "meta_fpr": float(np.nanmean([r["meta"]["fpr_mean"]
                                          for r in results]))
            if results else float("nan"),
            "base_auc": float(np.nanmean([r["base"]["auc"]
                                          for r in results]))
            if results else float("nan"),
            "meta_auc": float(np.nanmean([r["meta"]["auc"]
                                          for r in results]))
            if results else float("nan"),
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=2, default=str))
    print("\n============ PDNET META SUMMARY ============")
    print(f"patients={len(results)} folds={n}")
    print(f"base Sn={out['overall']['base_sn']*100:.2f}% "
          f"FPR={out['overall']['base_fpr']:.4f} "
          f"AUC={out['overall']['base_auc']:.4f}")
    print(f"meta Sn={out['overall']['meta_sn']*100:.2f}% "
          f"FPR={out['overall']['meta_fpr']:.4f} "
          f"AUC={out['overall']['meta_auc']:.4f}")
    print("saved:", args.out)


if __name__ == "__main__":
    main()
