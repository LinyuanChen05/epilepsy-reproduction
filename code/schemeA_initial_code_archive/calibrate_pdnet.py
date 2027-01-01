#!/usr/bin/env python
"""Post-hoc temperature calibration for saved PDNet probabilities.

This is a diagnostic script.  Temperature is fitted on the held-out
probabilities in each patient/fold, so the calibrated event metrics are
optimistic and must not be reported as a clean validation result.

Temperature scaling is monotonic, so per-patient AUC is unchanged.  The
script is useful for checking whether probability scale, rather than
ranking, is the reason a patient has no alarm at the FAR target.
"""
import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

from sweep_pdnet import eval_threshold


def logit(p):
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1.0 - p))


def fit_temperature(pred, labels, grid_size=400):
    z = logit(pred)
    mask = labels >= 0
    z = z[mask]
    y = labels[mask].astype(np.float64)
    if len(np.unique(y)) < 2:
        return 1.0
    grid = np.linspace(0.05, 20.0, grid_size)
    best_t, best_loss = 1.0, float("inf")
    for t in grid:
        q = 1.0 / (1.0 + np.exp(-z / t))
        q = np.clip(q, 1e-6, 1 - 1e-6)
        loss = -np.mean(y * np.log(q) + (1.0 - y) * np.log(1.0 - q))
        if loss < best_loss:
            best_loss, best_t = loss, float(t)
    return best_t


def calibrate_probs(pred, labels, t):
    z = logit(pred)
    return (1.0 / (1.0 + np.exp(-z / t))).astype(np.float32)


def best_threshold(folds, probs, target_far, k, n):
    thresholds = np.arange(0.05, 0.75, 0.05)
    rows = []
    for thr in thresholds:
        sn, far, fa, ok = eval_threshold(folds, probs, float(thr), k, n)
        rows.append((float(thr), sn, far, fa, ok))
    eligible = [r for r in rows if r[2] <= target_far]
    if eligible:
        best = max(eligible, key=lambda r: (r[1], -r[2]))
    else:
        best = min(rows, key=lambda r: (r[2], -r[1]))
    return best, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet_detpretrain_pilot")
    ap.add_argument("--patients", default="chb10",
                    help="comma separated patient names; default chb10")
    ap.add_argument("--fit-scope", choices=("patient", "fold"), default="fold")
    ap.add_argument("--target-far", type=float, default=0.01)
    ap.add_argument("--k", type=int, default=9)
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    names = [x.strip() for x in args.patients.split(",") if x.strip()]
    results = []
    for name in names:
        pf = args.root / f"patient_{name}.json"
        if not pf.exists():
            raise SystemExit(f"missing {pf}")
        meta = json.loads(pf.read_text())
        folds = meta["folds"]
        raw = {}
        temperatures = {}
        for f in folds:
            kk = f["heldout"]
            z = np.load(args.root / f"pdnet_{name}_sz{kk:02d}_probs.npz")
            pred = z["pred"]
            labels = z["auc_labels"]
            times = z["times"]
            raw[kk] = (pred, times, labels)

        if args.fit_scope == "patient":
            all_pred = np.concatenate([raw[f["heldout"]][0] for f in folds])
            all_labels = np.concatenate([raw[f["heldout"]][2] for f in folds])
            t = fit_temperature(all_pred, all_labels)
            calibrated = {kk: (calibrate_probs(p, lab, t), times, lab)
                          for kk, (p, times, lab) in raw.items()}
            temperatures["patient"] = t
        else:
            calibrated = {}
            for f in folds:
                kk = f["heldout"]
                pred, times, labels = raw[kk]
                t = fit_temperature(pred, labels)
                temperatures[str(kk)] = t
                calibrated[kk] = (calibrate_probs(pred, labels, t), times, labels)

        before, _ = best_threshold(folds, raw, args.target_far, args.k, args.n)
        after, after_rows = best_threshold(folds, calibrated, args.target_far,
                                           args.k, args.n)
        aucs = [float(f["auc"]) for f in folds
                if not math.isnan(float(f["auc"]))]
        rec = {
            "patient": name,
            "fit_scope": args.fit_scope,
            "temperatures": temperatures,
            "auc": float(np.mean(aucs)) if aucs else float("nan"),
            "before": {
                "threshold": before[0], "sensitivity": before[1],
                "far": before[2], "false_alarms": before[3],
                "predicted": before[4], "folds": len(folds),
            },
            "after": {
                "threshold": after[0], "sensitivity": after[1],
                "far": after[2], "false_alarms": after[3],
                "predicted": after[4], "folds": len(folds),
            },
            "rows": [
                {"threshold": r[0], "sensitivity": r[1], "far": r[2],
                 "false_alarms": r[3], "predicted": r[4]}
                for r in after_rows
            ],
        }
        results.append(rec)
        print(f"{name} scope={args.fit_scope} AUC={rec['auc']:.4f}")
        print(f"  before thr={before[0]:.2f} Sn={before[1]*100:.2f}% "
              f"FAR={before[2]:.4f}/h FA={before[3]} pred={before[4]}/{len(folds)}")
        print(f"  after  thr={after[0]:.2f} Sn={after[1]*100:.2f}% "
              f"FAR={after[2]:.4f}/h FA={after[3]} pred={after[4]}/{len(folds)}")
        if args.fit_scope == "patient":
            print(f"  temperature={temperatures['patient']:.4f}")
        else:
            print("  temperatures=" + ", ".join(
                f"{k}:{v:.3f}" for k, v in temperatures.items()))

    out = {
        "root": str(args.root),
        "fit_scope": args.fit_scope,
        "target_far": args.target_far,
        "k": args.k,
        "n": args.n,
        "patients": results,
    }
    out_path = args.out or (args.root / f"pdnet_calibration_{args.fit_scope}.json")
    Path(out_path).write_text(json.dumps(out, indent=2))
    print("saved:", out_path)
    print("NOTE: temperature is fitted on held-out labels; diagnostic only.")


if __name__ == "__main__":
    main()
