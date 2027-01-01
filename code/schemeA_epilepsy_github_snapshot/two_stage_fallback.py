#!/usr/bin/env python
"""Two-stage evaluation with an ictal fallback path.

Path 1 (early warning): a RepNet preictal alarm is confirmed by PDNet.
Path 2 (rescue): if Path 1 fails, a RepNet alarm during the held-out
seizure or a PDNet ictal detection can still produce an alarm.

The script reads saved RepNet and PDNet probabilities; it does not train.
"""
import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

from two_stage_eval import fold_key, repnet_sop
from sweep_repnet import alarms as repnet_alarms
from summarize_det_far import group_events


def safe_mean(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return float(np.mean(xs)) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repnet-root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "repnet_patient_runs")
    ap.add_argument("--pdnet-root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet_runs")
    ap.add_argument("--pred-threshold", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--gate-sec", type=float, default=3900.0)
    ap.add_argument("--event-gap", type=float, default=2.0)
    ap.add_argument("--refractory", type=float, default=30.0)
    ap.add_argument("--det-prob-threshold", type=float, default=0.0,
                    help="minimum max ictal-class probability for fallback detection")
    ap.add_argument("--det-min-windows", type=int, default=1,
                    help="minimum windows in a fallback detection event")
    ap.add_argument("--gate-pred-threshold", type=float, default=0.0,
                    help="optional RepNet probability gate at detection time; 0 disables")
    ap.add_argument("--fallback", choices=("none", "prediction", "detection",
                                           "both"), default="both")
    ap.add_argument("--out", type=Path,
                    default=Path("two_stage_fallback.json"))
    args = ap.parse_args()

    rep_files = {Path(p).stem.replace("patient_", ""): Path(p)
                 for p in glob.glob(str(args.repnet_root / "patient_chb*.json"))}
    pd_files = {Path(p).stem.replace("patient_", ""): Path(p)
                for p in glob.glob(str(args.pdnet_root / "patient_chb*.json"))}
    common = sorted(set(rep_files) & set(pd_files))
    if not common:
        raise SystemExit("no common patient JSONs")

    per_patient = []
    total = {
        "folds": 0, "stage1": 0, "early": 0, "rescue": 0,
        "early_false": 0, "fallback_false": 0, "inter_hours": 0.0,
        "early_lat": [], "rescue_lat": [],
    }

    for name in common:
        rep = json.loads(rep_files[name].read_text())
        pd = json.loads(pd_files[name].read_text())
        rep_folds = {fold_key(f): f for f in rep["folds"]}
        pd_folds = {fold_key(f): f for f in pd["folds"]}
        keys = sorted(set(rep_folds) & set(pd_folds))
        if not keys:
            continue

        modes, alarms = {}, {}
        dets = {}
        for k in keys:
            rf, pf = rep_folds[k], pd_folds[k]
            onset = float(rf["seizure_start"])
            if abs(onset - float(pf["onset"])) > 1e-6:
                raise SystemExit(f"{name} sz{k:02d}: onset mismatch")
            rz = np.load(args.repnet_root /
                         f"patient_{name}_sz{k:02d}_probs.npz")
            rt = np.asarray(rz["times"], dtype=float)
            rp = np.asarray(rz["mmcd"], dtype=float)
            rl = np.asarray(rz["labels"], dtype=int)
            modes[k] = (rt, rp, rl)
            alarms[k] = repnet_alarms(rt, rp, args.pred_threshold,
                                      args.k, args.n)
            pz = np.load(args.pdnet_root /
                         f"pdnet_{name}_sz{k:02d}_probs.npz")
            dt = np.asarray(pz["times"], dtype=float)
            dp = np.asarray(pz["det"], dtype=float)
            dpos = (dp.argmax(axis=1) >= 4) & (dp.argmax(axis=1) <= 6)
            is_ictal = np.asarray(pz["is_ictal"], dtype=bool)
            det_prob = dp[:, 4:7].max(axis=1)
            dets[k] = (dt, dpos, is_ictal, det_prob)

        sops = repnet_sop([rep_folds[k] for k in keys], alarms)
        rows = []
        for k in keys:
            rf = rep_folds[k]
            onset = float(rf["seizure_start"])
            end = float(rf["seizure_end"])
            rt, rp, rl = modes[k]
            al = alarms[k]
            dt_times, det_pos_raw, is_ictal, det_prob = dets[k]
            pre_alarms = [t for t in al
                          if onset - sops[k] <= t < onset]

            # Detection fallback gate: ictal-class confidence, minimum
            # event length, and an optional nearby RepNet score.
            if args.gate_pred_threshold > 0:
                j = np.searchsorted(rt, dt_times, side="right") - 1
                rep_at_det = np.where(j >= 0,
                                      rp[np.clip(j, 0, len(rp) - 1)], 0.0)
                pred_gate = rep_at_det >= args.gate_pred_threshold
            else:
                pred_gate = np.ones(len(dt_times), dtype=bool)
            det_fb = (det_pos_raw
                      & (det_prob >= args.det_prob_threshold)
                      & pred_gate)

            held_det_raw = dt_times[(dt_times >= onset) & (dt_times <= end)
                                    & det_pos_raw]
            held_det_fb = dt_times[(dt_times >= onset) & (dt_times <= end)
                                   & det_fb]
            fallback_events = []
            for a, b in group_events(dt_times, det_fb, args.event_gap,
                                     args.refractory):
                inside = (dt_times >= a) & (dt_times <= b)
                if int(np.sum(inside)) >= args.det_min_windows:
                    fallback_events.append((a, b))
            held_fallback_events = [
                (a, b) for a, b in fallback_events
                if b >= onset and a <= end
            ]
            det_rescue = bool(held_fallback_events)

            ictal_alarms = [t for t in al if onset <= t <= end]

            # Path 1: a preictal alarm confirmed by raw PDNet detection.
            early_ok = False
            early_lat = float("nan")
            for t in pre_alarms:
                lo = max(t, onset)
                hi = min(t + args.gate_sec, end)
                cand = held_det_raw[(held_det_raw >= lo)
                                     & (held_det_raw <= hi)]
                if len(cand):
                    early_ok = True
                    early_lat = float(cand.min() - onset)
                    break

            # Path 2: ictal prediction trigger and/or gated detection rescue.
            pred_rescue = False
            if args.fallback in ("prediction", "both"):
                for t in ictal_alarms:
                    lo = max(t, onset)
                    hi = min(t + args.gate_sec, end)
                    cand = held_det_fb[(held_det_fb >= lo)
                                       & (held_det_fb <= hi)]
                    if len(cand):
                        pred_rescue = True
                        break
            if args.fallback not in ("prediction", "detection", "both"):
                pred_rescue = det_rescue = False
            rescue_ok = (not early_ok) and (
                pred_rescue or (det_rescue and args.fallback in
                                ("detection", "both")))
            rescue_lat = (float(held_det_fb.min() - onset)
                          if rescue_ok and len(held_det_fb) else float("nan"))

            # Path-1 false alarms use the raw detector, unchanged.
            tmap = dict(zip(rt.tolist(), rl.tolist()))
            early_false = 0
            for t in al:
                if onset - sops[k] <= t < onset:
                    continue
                if tmap.get(float(t), -1) != 0:
                    continue
                if np.any((dt_times >= t) & (dt_times <= t + args.gate_sec)
                          & det_pos_raw):
                    early_false += 1

            # Fallback false events use the gated detection event set.
            fallback_false = 0
            if args.fallback in ("detection", "both"):
                for a, b in fallback_events:
                    inside = (dt_times >= a) & (dt_times <= b)
                    if not np.any(inside & is_ictal):
                        fallback_false += 1

            inter_hours = float(np.sum(rl == 0)) * 15.0 / 3600.0
            rows.append({
                "heldout": k,
                "sop": sops[k],
                "stage1_success": bool(pre_alarms),
                "early_success": bool(early_ok),
                "rescue_success": bool(rescue_ok),
                "rescue_prediction": bool(pred_rescue),
                "rescue_detection": bool(det_rescue),
                "early_latency": early_lat,
                "rescue_latency": rescue_lat,
                "early_false": int(early_false),
                "fallback_false": int(fallback_false),
                "inter_hours": inter_hours,
            })

        n = len(rows)
        stage1 = sum(r["stage1_success"] for r in rows)
        early = sum(r["early_success"] for r in rows)
        rescue = sum(r["rescue_success"] for r in rows)
        early_false = sum(r["early_false"] for r in rows)
        fallback_false = sum(r["fallback_false"] for r in rows)
        hours = sum(r["inter_hours"] for r in rows)
        rec = {
            "patient": name, "folds": n,
            "stage1_sn": stage1 / n,
            "early_sn": early / n,
            "rescue_sn": rescue / n,
            "combined_sn": (early + rescue) / n,
            "early_false": early_false,
            "fallback_false": fallback_false,
            "early_fpr": early_false / hours if hours else float("nan"),
            "fallback_fpr": fallback_false / hours if hours else float("nan"),
            "early_latency": safe_mean([r["early_latency"] for r in rows]),
            "rescue_latency": safe_mean([r["rescue_latency"] for r in rows]),
            "folds_detail": rows,
        }
        per_patient.append(rec)
        total["folds"] += n
        total["early_lat"].extend([r["early_latency"] for r in rows
                                   if not math.isnan(r["early_latency"])])
        total["rescue_lat"].extend([r["rescue_latency"] for r in rows
                                    if not math.isnan(r["rescue_latency"])])
        total["inter_hours"] += hours
        print(f"{name}: folds={n} stage1={stage1/n*100:.2f}% "
              f"early={early/n*100:.2f}% rescue={rescue/n*100:.2f}% "
              f"combined={(early+rescue)/n*100:.2f}%", flush=True)

    n = total["folds"]
    # Counts were accumulated below in a separate pass for clarity.
    stage1 = sum(r["stage1_sn"] * r["folds"] for r in per_patient)
    early = sum(r["early_sn"] * r["folds"] for r in per_patient)
    rescue = sum(r["rescue_sn"] * r["folds"] for r in per_patient)
    early_false = sum(r["early_false"] for r in per_patient)
    fallback_false = sum(r["fallback_false"] for r in per_patient)
    hours = total["inter_hours"]
    out = {
        "common_patients": common,
        "folds": n,
        "fallback": args.fallback,
        "det_prob_threshold": float(args.det_prob_threshold),
        "det_min_windows": int(args.det_min_windows),
        "gate_pred_threshold": float(args.gate_pred_threshold),
        "stage1_sn": stage1 / n if n else float("nan"),
        "early_sn": early / n if n else float("nan"),
        "rescue_sn": rescue / n if n else float("nan"),
        "combined_sn": (early + rescue) / n if n else float("nan"),
        "early_false": early_false,
        "fallback_false": fallback_false,
        "early_fpr": early_false / hours if hours else float("nan"),
        "fallback_fpr": fallback_false / hours if hours else float("nan"),
        "early_latency": safe_mean(total["early_lat"]),
        "rescue_latency": safe_mean(total["rescue_lat"]),
        "patients": per_patient,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, default=str))
    print("\n============ TWO-STAGE FALLBACK SUMMARY ============")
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
