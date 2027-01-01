#!/usr/bin/env python
"""Reproduce the RepNet per-patient threshold evaluation from saved probs."""
import argparse
import glob
import json
import os
import time
from pathlib import Path

import numpy as np


def alarms(times, probs, thr, k, n, refractory=1800.0):
    q, out, last = [], [], -1e18
    for t, pr in zip(times, probs):
        q.append(bool(pr >= thr))
        if len(q) > n:
            q.pop(0)
        if len(q) == n and sum(q) >= k and t - last >= refractory:
            out.append(float(t))
            last = float(t)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" / "repnet_patient_runs")
    ap.add_argument("--threshold", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--mode", default="mmcd")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    rows, all_auc, all_fpr = [], [], []
    total_ok = total_fold = 0
    for jf in sorted(glob.glob(str(args.root / "patient_chb*.json"))):
        d = json.loads(Path(jf).read_text())
        p = d["patient"]
        folds = d["folds"]
        ok = 0
        fa_total = 0
        fprs = []
        aucs = []
        for f in folds:
            k = f["heldout"]
            onset = float(f["seizure_start"])
            z = np.load(args.root / f"patient_{p}_sz{k:02d}_probs.npz")
            times = z["times"]
            labels = z["labels"]
            probs = z[args.mode]
            tmap = dict(zip(times.tolist(), labels.tolist()))
            al = alarms(times, probs, args.threshold, args.k, args.n)
            p0, p1 = onset - 2100.0, onset - 300.0
            success = any(p0 <= t < p1 for t in al)
            ok += int(success)
            fa = 0
            for t in al:
                if p0 <= t < p1:
                    continue
                if tmap.get(t, -1) == 0:
                    fa += 1
            fa_total += fa
            inter = float(np.sum(labels == 0)) * 15.0 / 3600.0
            fprs.append(fa / inter if inter > 0 else np.nan)
            auc = f.get("auc")
            if auc is None:
                auc = f.get("modes", {}).get(args.mode, {}).get("auc")
            if auc is not None and not np.isnan(float(auc)):
                aucs.append(float(auc))
        n = len(folds)
        sn = ok / n
        fpr = float(np.nanmean(fprs))
        auc = float(np.nanmean(aucs)) if aucs else float("nan")
        total_ok += ok
        total_fold += n
        all_auc.append(auc)
        all_fpr.append(fpr)
        rows.append({"patient": p, "folds": n, "predicted": ok,
                     "sensitivity": sn, "false_alarms": fa_total,
                     "fpr": fpr, "auc": auc})
        print(f"{p} folds={n:2d} Sn={sn*100:6.2f}% FPR={fpr:.4f}/h "
              f"AUC={auc:.3f} {ok}/{n} FA={fa_total}")

    out = {
        "mode": args.mode, "threshold": args.threshold,
        "k": args.k, "n": args.n,
        "overall": {
            "folds": total_fold, "predicted": total_ok,
            "sensitivity": total_ok / total_fold,
            "fpr_mean": float(np.nanmean(all_fpr)),
            "auc_mean": float(np.nanmean(all_auc)),
        },
        "patients": rows,
    }
    path = args.out or (args.root / f"repnet_threshold_{args.threshold:.2f}.json")
    Path(path).write_text(json.dumps(out, indent=2))
    print(f"\nTOTAL Sn={out['overall']['sensitivity']*100:.2f}% "
          f"FPR={out['overall']['fpr_mean']:.4f}/h "
          f"AUC={out['overall']['auc_mean']:.4f} "
          f"{total_ok}/{total_fold}")
    print("saved:", path)


if __name__ == "__main__":
    main()
