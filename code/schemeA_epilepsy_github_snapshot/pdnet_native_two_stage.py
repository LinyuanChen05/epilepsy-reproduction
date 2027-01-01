#!/usr/bin/env python
"""PDNet-native two-stage replay from saved prediction/detection probabilities.

This is a post-hoc replay of the same PDNet folds used for the main result:
  * Stage 1: PDNet prediction alarms at 2 s resolution.
  * Stage 2: PDNet detection probabilities from the same fold.
  * Path 1: preictal prediction alarm -> detection confirmation.
  * Path 2: ictal prediction alarm -> detection confirmation, and/or
    detection-only rescue.

It does not retrain or rerun the network; it evaluates saved probabilities.
Report it as a native replay, not as a new end-to-end training result.
"""
import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

from pdnet_full import load_patient  # noqa: F401  (kept for path compatibility)
from sweep_pdnet import alarms
from summarize_det_far import group_events


def safe_mean(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return float(np.mean(xs)) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet_runs")
    ap.add_argument("--out", type=Path,
                    default=Path("pdnet_native_two_stage.json"))
    ap.add_argument("--pred-threshold", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=9)
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--gate-sec", type=float, default=3900.0)
    ap.add_argument("--event-gap", type=float, default=2.0)
    ap.add_argument("--refractory", type=float, default=30.0)
    ap.add_argument("--fallback", choices=("none", "prediction", "detection",
                                           "both"), default="both")
    ap.add_argument("--det-prob-threshold", type=float, default=0.0)
    ap.add_argument("--det-min-windows", type=int, default=1)
    args = ap.parse_args()

    results = []
    total = {
        "folds": 0, "stage1": 0, "early": 0, "rescue": 0,
        "early_false": 0, "fallback_false": 0,
        "pred_hours": 0.0, "det_hours": 0.0,
        "early_lat": [], "rescue_lat": [],
    }

    for pf in sorted(glob.glob(str(args.root / "patient_chb*.json"))):
        meta = json.loads(Path(pf).read_text())
        name = meta["patient"]
        folds = meta["folds"]
        rows = []
        for f in folds:
            k = int(f["heldout"])
            onset = float(f["onset"])
            end = float(f["end"])
            sop = float(f.get("sop", 3600.0))
            z = np.load(args.root / f"pdnet_{name}_sz{k:02d}_probs.npz")
            pt = np.asarray(z["times"], dtype=float)
            pp = np.asarray(z["pred"], dtype=float)
            pl = np.asarray(z["auc_labels"], dtype=int)
            dt = np.asarray(z["times"], dtype=float)
            dp = np.asarray(z["det"], dtype=float)
            dpos_raw = (dp.argmax(axis=1) >= 4) & (dp.argmax(axis=1) <= 6)
            dprob = dp[:, 4:7].max(axis=1)
            is_ictal = np.asarray(z["is_ictal"], dtype=bool)

            pal = alarms(pt, pp, args.pred_threshold, args.k, args.n)
            pre_alarms = [t for t in pal if onset - sop <= t < onset]
            ictal_alarms = [t for t in pal if onset <= t <= end]

            held_raw = dt[(dt >= onset) & (dt <= end) & dpos_raw]
            dpos_fb = dpos_raw & (dprob >= args.det_prob_threshold)
            fallback_events = []
            for a, b in group_events(dt, dpos_fb, args.event_gap,
                                     args.refractory):
                inside = (dt >= a) & (dt <= b)
                if int(np.sum(inside)) >= args.det_min_windows:
                    fallback_events.append((a, b))
            held_fb = [(a, b) for a, b in fallback_events
                       if b >= onset and a <= end]
            held_fb_times = dt[(dt >= onset) & (dt <= end) & dpos_fb]

            # Path 1: preictal prediction alarm + raw detection confirmation.
            early_ok = False
            early_lat = float("nan")
            for t in pre_alarms:
                lo = max(t, onset)
                hi = min(t + args.gate_sec, end)
                cand = held_raw[(held_raw >= lo) & (held_raw <= hi)]
                if len(cand):
                    early_ok = True
                    early_lat = float(cand.min() - onset)
                    break

            # Path 2: ictal prediction trigger and/or detection-only rescue.
            pred_rescue = False
            if args.fallback in ("prediction", "both"):
                for t in ictal_alarms:
                    lo = max(t, onset)
                    hi = min(t + args.gate_sec, end)
                    cand = held_fb_times[(held_fb_times >= lo)
                                         & (held_fb_times <= hi)]
                    if len(cand):
                        pred_rescue = True
                        break
            det_rescue = bool(held_fb)
            if args.fallback not in ("prediction", "detection", "both"):
                pred_rescue = det_rescue = False
            rescue_ok = (not early_ok) and (
                pred_rescue or (det_rescue and args.fallback in
                                ("detection", "both")))
            rescue_lat = (float(held_fb_times.min() - onset)
                          if rescue_ok and len(held_fb_times) else float("nan"))

            # Early-path false alarms use raw detection.
            tmap = dict(zip(pt.tolist(), pl.tolist()))
            early_false = 0
            for t in pal:
                if onset - sop <= t < onset:
                    continue
                if tmap.get(float(t), -1) != 0:
                    continue
                if np.any((dt >= t) & (dt <= t + args.gate_sec) & dpos_raw):
                    early_false += 1

            # Detection-only fallback false events are event-level.
            fallback_false = 0
            if args.fallback in ("detection", "both"):
                for a, b in fallback_events:
                    inside = (dt >= a) & (dt <= b)
                    if not np.any(inside & is_ictal):
                        fallback_false += 1

            pred_hours = float(np.sum(pl == 0)) * 2.0 / 3600.0
            det_hours = float(np.sum(~is_ictal)) * 2.0 / 3600.0
            rows.append({
                "heldout": k,
                "sop": sop,
                "stage1_success": bool(pre_alarms),
                "early_success": bool(early_ok),
                "rescue_success": bool(rescue_ok),
                "rescue_prediction": bool(pred_rescue),
                "rescue_detection": bool(det_rescue),
                "early_latency": early_lat,
                "rescue_latency": rescue_lat,
                "early_false": int(early_false),
                "fallback_false": int(fallback_false),
                "pred_hours": pred_hours,
                "det_hours": det_hours,
            })

        n = len(rows)
        stage1 = sum(r["stage1_success"] for r in rows)
        early = sum(r["early_success"] for r in rows)
        rescue = sum(r["rescue_success"] for r in rows)
        early_false = sum(r["early_false"] for r in rows)
        fallback_false = sum(r["fallback_false"] for r in rows)
        pred_hours = sum(r["pred_hours"] for r in rows)
        det_hours = sum(r["det_hours"] for r in rows)
        rec = {
            "patient": name, "folds": n,
            "stage1_sn": stage1 / n,
            "early_sn": early / n,
            "rescue_sn": rescue / n,
            "combined_sn": (early + rescue) / n,
            "early_false": early_false,
            "fallback_false": fallback_false,
            "pred_hours": pred_hours,
            "det_hours": det_hours,
            "early_fpr": early_false / pred_hours if pred_hours else float("nan"),
            "fallback_fpr": fallback_false / det_hours if det_hours else float("nan"),
            "early_latency": safe_mean([r["early_latency"] for r in rows]),
            "rescue_latency": safe_mean([r["rescue_latency"] for r in rows]),
            "folds_detail": rows,
        }
        results.append(rec)
        total["folds"] += n
        total["early_lat"].extend(
            [r["early_latency"] for r in rows
             if not math.isnan(r["early_latency"])])
        total["rescue_lat"].extend(
            [r["rescue_latency"] for r in rows
             if not math.isnan(r["rescue_latency"])])
        total["pred_hours"] += pred_hours
        total["det_hours"] += det_hours
        print(f"{name}: folds={n} stage1={stage1/n*100:.2f}% "
              f"early={early/n*100:.2f}% rescue={rescue/n*100:.2f}% "
              f"combined={(early+rescue)/n*100:.2f}%", flush=True)

    n = total["folds"]
    stage1 = sum(r["stage1_sn"] * r["folds"] for r in results)
    early = sum(r["early_sn"] * r["folds"] for r in results)
    rescue = sum(r["rescue_sn"] * r["folds"] for r in results)
    early_false = sum(r["early_false"] for r in results)
    fallback_false = sum(r["fallback_false"] for r in results)
    pred_hours = total["pred_hours"]
    det_hours = total["det_hours"]
    out = {
        "patients": results,
        "folds": n,
        "fallback": args.fallback,
        "det_prob_threshold": float(args.det_prob_threshold),
        "det_min_windows": int(args.det_min_windows),
        "stage1_sn": stage1 / n if n else float("nan"),
        "early_sn": early / n if n else float("nan"),
        "rescue_sn": rescue / n if n else float("nan"),
        "combined_sn": (early + rescue) / n if n else float("nan"),
        "early_false": early_false,
        "fallback_false": fallback_false,
        "pred_hours": pred_hours,
        "det_hours": det_hours,
        "early_fpr": early_false / pred_hours if pred_hours else float("nan"),
        "fallback_fpr": fallback_false / det_hours if det_hours else float("nan"),
        "early_latency": safe_mean(total["early_lat"]),
        "rescue_latency": safe_mean(total["rescue_lat"]),
    }
    Path(args.out).write_text(json.dumps(out, indent=2, default=str))
    print("\n============ PDNET NATIVE TWO-STAGE ============")
    print(f"folds={n} fallback={args.fallback}")
    print(f"Stage1 Sn={out['stage1_sn']*100:.2f}% "
          f"early={out['early_sn']*100:.2f}% "
          f"rescue={out['rescue_sn']*100:.2f}% "
          f"combined={out['combined_sn']*100:.2f}%")
    print(f"early FPR={out['early_fpr']:.4f}/h "
          f"fallback FPR={out['fallback_fpr']:.4f}/h")
    print(f"early latency={out['early_latency']:.2f}s "
          f"rescue latency={out['rescue_latency']:.2f}s")
    print("saved:", args.out)


if __name__ == "__main__":
    main()
