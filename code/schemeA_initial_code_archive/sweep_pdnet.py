#!/usr/bin/env python
"""Sweep PDNet prediction postprocessing thresholds from saved probabilities.

Reads patient_chbXX.json and pdnet_chbXX_szYY_probs.npz produced by
pdnet_full.py.  For each patient and threshold it recomputes APT / SOP,
prediction sensitivity and FAR.  This is a diagnostic / tuning script; it
does not retrain anything.
"""
import argparse
import glob
import json
import math
import os
from pathlib import Path

import numpy as np


def alarms(times, probs, thr, k, n):
    q, out = [], []
    for t, pr in zip(times, probs):
        q.append(bool(pr >= thr))
        if len(q) > n:
            q.pop(0)
        if len(q) == n and sum(q) >= k:
            out.append(float(t))
    return out


def eval_threshold(folds, probs, thr, k, n):
    success = 0
    false_total = 0
    fprs = []
    for f in folds:
        kk = f["heldout"]
        onset = float(f["onset"])
        pred, times, labels = probs[kk]
        al = alarms(times, pred, thr, k, n)
        tmap = dict(zip(times.tolist(), labels.tolist()))

        # APT from the other (training) seizures of the same patient.
        leads = []
        for g in folds:
            if g["heldout"] == kk:
                continue
            s0 = float(g["onset"])
            cand = [t for t in al if s0 - 3600.0 <= t < s0]
            if cand:
                leads.append(s0 - min(cand))
        apt = float(np.mean(leads)) if leads else 3600.0
        sop = min(3600.0, max(0.0, apt))

        ok = any(onset - sop <= t < onset for t in al)
        success += int(ok)

        fa = 0
        for t in al:
            if onset - sop <= t < onset:
                continue
            if tmap.get(t, -1) == 0:
                fa += 1
        inter = float(np.sum(labels == 0)) * 2.0 / 3600.0
        false_total += fa
        fprs.append(fa / inter if inter > 0 else np.nan)
    return (success / len(folds), float(np.nanmean(fprs)),
            false_total, success)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" / "pdnet_runs")
    ap.add_argument("--target-far", type=float, default=0.01)
    ap.add_argument("--k", type=int, default=9)
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    patient_files = sorted(glob.glob(str(args.root / "patient_chb*.json")))
    if not patient_files:
        raise SystemExit(f"no patient JSON in {args.root}")

    thresholds = np.arange(0.05, 0.75, 0.05)
    patients = []

    for pf in patient_files:
        meta = json.loads(Path(pf).read_text())
        p = meta["patient"]
        folds = meta["folds"]
        probs = {}
        for f in folds:
            kk = f["heldout"]
            npz = args.root / f"pdnet_{p}_sz{kk:02d}_probs.npz"
            if not npz.exists():
                raise SystemExit(f"missing {npz}")
            z = np.load(npz)
            probs[kk] = (z["pred"], z["times"], z["auc_labels"])
        print(f"[{p}] loaded {len(folds)} folds", flush=True)

        rows = []
        for thr in thresholds:
            sn, far, fa, ok = eval_threshold(folds, probs, float(thr),
                                             args.k, args.n)
            rows.append((float(thr), sn, far, fa, ok))
        # Choose the highest sensitivity under the FAR target; if none is
        # under target, choose the smallest FAR.
        eligible = [r for r in rows if r[2] <= args.target_far]
        if eligible:
            best = max(eligible, key=lambda r: (r[1], -r[2]))
        else:
            best = min(rows, key=lambda r: (r[2], -r[1]))
        aucs = [float(f["auc"]) for f in folds if not math.isnan(float(f["auc"]))]
        patients.append({
            "patient": p, "folds": len(folds),
            "best_threshold": best[0], "sensitivity": best[1],
            "far": best[2], "false_alarms": best[3], "predicted": best[4],
            "auc": float(np.mean(aucs)) if aucs else float("nan"),
            "rows": [{"threshold": r[0], "sensitivity": r[1],
                      "far": r[2], "false_alarms": r[3],
                      "predicted": r[4]} for r in rows],
        })
        print(f"{p:5s} folds={len(folds):2d} best_thr={best[0]:.2f} "
              f"Sn={best[1]*100:6.2f}% FAR={best[2]:7.4f}/h "
              f"AUC={patients[-1]['auc']:.3f} FA={best[3]} "
              f"pred={best[4]}/{len(folds)}")

    total_folds = sum(r["folds"] for r in patients)
    total_pred = sum(r["predicted"] for r in patients)
    mean_far = float(np.nanmean([r["far"] for r in patients]))
    mean_auc = float(np.nanmean([r["auc"] for r in patients]))
    out = {
        "target_far": args.target_far, "k": args.k, "n": args.n,
        "patients": patients,
        "overall": {
            "folds": total_folds, "predicted": total_pred,
            "sensitivity": total_pred / total_folds,
            "far_mean": mean_far, "auc_mean": mean_auc,
        },
    }
    out_path = args.out or (args.root / "pdnet_threshold_sweep.json")
    Path(out_path).write_text(json.dumps(out, indent=2))
    print("\n===== PER-PATIENT THRESHOLD SWEEP =====")
    print(f"Sn={out['overall']['sensitivity']*100:.2f}%  "
          f"FAR={mean_far:.4f}/h  AUC={mean_auc:.4f}  "
          f"{total_pred}/{total_folds}")
    print("saved:", out_path)


if __name__ == "__main__":
    main()
