#!/usr/bin/env python
"""Confidence-gated RepNet-MMCD + PDNet two-stage evaluation.

Stage 1 is RepNet-MMCD.  A Stage-1 alarm is passed to Stage 2 only when
its confidence passes a threshold.  Confidence combines the MMCD
probability with the disagreement among base/MCD/MMCD probabilities:

    uncertainty = 0.5 * (|base - mcd| + |mcd - mmcd|)
    confidence  = p_mmcd * max(0, 1 - unc_weight * uncertainty)

The PDNet gate is dynamic:

    gate = gate_min + (gate_max - gate_min) * (1 - confidence)

`--gating fixed` keeps the original behavior: every alarm activates
PDNet for --gate-sec seconds.  The script reads saved probabilities and
does not train anything.

This is a diagnostic system-level evaluation, not a new PDNet training
method.  MCD/MMCD mean probabilities are used because the saved RepNet
npz does not contain per-pass variance.
"""
import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

from sweep_repnet import alarms as repnet_alarms
from two_stage_eval import det_times_from_npz, fold_key, repnet_sop

SOP_MAX = 3600.0


def merge_seconds(intervals):
    if not intervals:
        return 0.0
    intervals = sorted(intervals)
    merged = [list(intervals[0])]
    for lo, hi in intervals[1:]:
        if lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return float(sum(hi - lo for lo, hi in merged))


def gate_for_alarm(args, t, idx, p, base, mcd, mmcd, sop):
    if args.gating == "fixed":
        return True, float(args.gate_sec), 1.0, 0.0
    unc = 0.5 * (abs(float(base[idx]) - float(mcd[idx]))
                 + abs(float(mcd[idx]) - float(mmcd[idx])))
    conf = float(p[idx]) * max(0.0, 1.0 - args.unc_weight * unc)
    conf = min(1.0, max(0.0, conf))
    if conf < args.confidence_threshold:
        return False, 0.0, conf, unc
    gate = args.gate_min + (args.gate_max - args.gate_min) * (1.0 - conf)
    # Never close the detector before the patient's predicted onset horizon.
    gate = max(gate, float(sop) + 300.0)
    gate = min(gate, float(args.gate_max))
    return True, float(gate), conf, unc


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repnet-root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "repnet_patient_runs")
    ap.add_argument("--pdnet-root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet_runs")
    ap.add_argument("--pred-threshold", type=float, default=0.1)
    ap.add_argument("--mode", default="mmcd")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--gating", choices=("fixed", "confidence"),
                    default="confidence")
    ap.add_argument("--gate-sec", type=float, default=3900.0,
                    help="gate duration for --gating fixed")
    ap.add_argument("--gate-min", type=float, default=600.0)
    ap.add_argument("--gate-max", type=float, default=3900.0)
    ap.add_argument("--confidence-threshold", type=float, default=0.3)
    ap.add_argument("--unc-weight", type=float, default=2.0)
    ap.add_argument("--out", type=Path,
                    default=Path("two_stage_adaptive_results.json"))
    args = ap.parse_args()

    rep_files = {Path(p).stem.replace("patient_", ""): Path(p)
                 for p in glob.glob(str(args.repnet_root / "patient_chb*.json"))}
    pd_files = {Path(p).stem.replace("patient_", ""): Path(p)
                for p in glob.glob(str(args.pdnet_root / "patient_chb*.json"))}
    common = sorted(set(rep_files) & set(pd_files))
    if not common:
        raise SystemExit("no common patient JSONs")

    print(f"common patients={len(common)}: {','.join(common)}")
    print(f"gating={args.gating} gate={args.gate_sec if args.gating == 'fixed' else (args.gate_min, args.gate_max)} "
          f"conf_thr={args.confidence_threshold} unc_weight={args.unc_weight}")

    per_patient = []
    total = {
        "folds": 0, "stage1_pred": 0, "stage2_pred": 0, "both_pred": 0,
        "stage1_false": 0, "accepted_false": 0, "suppressed_false": 0,
        "alarms": 0, "triggered": 0, "detector_seconds": 0.0,
        "test_seconds": 0.0, "inter_hours": 0.0,
        "latencies": [], "two_latencies": [],
    }

    for name in common:
        rep = json.loads(rep_files[name].read_text())
        pd = json.loads(pd_files[name].read_text())
        rep_folds = {fold_key(f): f for f in rep["folds"]}
        pd_folds = {fold_key(f): f for f in pd["folds"]}
        keys = sorted(set(rep_folds) & set(pd_folds))
        if not keys:
            print(f"{name}: no common folds")
            continue

        rep_modes = {}
        rep_alarms_by_fold = {}
        det_by_fold = {}
        for k in keys:
            rf = rep_folds[k]
            pf = pd_folds[k]
            onset = float(rf["seizure_start"])
            if abs(onset - float(pf["onset"])) > 1e-6:
                raise SystemExit(f"{name} sz{k:02d}: onset mismatch")
            rz = np.load(args.repnet_root /
                         f"patient_{name}_sz{k:02d}_probs.npz")
            for m in ("base", "mcd", "mmcd"):
                if m not in rz:
                    raise SystemExit(f"{name} sz{k:02d}: missing {m}")
            rt = np.asarray(rz["times"], dtype=float)
            modes = {m: np.asarray(rz[m], dtype=float)
                     for m in ("base", "mcd", "mmcd")}
            labels = np.asarray(rz["labels"], dtype=int)
            rep_modes[k] = (rt, modes, labels)
            rep_alarms_by_fold[k] = repnet_alarms(
                rt, modes[args.mode], args.pred_threshold, args.k, args.n)
            pz = np.load(args.pdnet_root /
                         f"pdnet_{name}_sz{k:02d}_probs.npz")
            det_by_fold[k] = det_times_from_npz(pz)

        sops = repnet_sop([rep_folds[k] for k in keys],
                          rep_alarms_by_fold)
        rows = []
        for k in keys:
            rf = rep_folds[k]
            onset = float(rf["seizure_start"])
            end = float(rf["seizure_end"])
            rt, modes, labels = rep_modes[k]
            al = rep_alarms_by_fold[k]
            dt_times, det_pos = det_by_fold[k]
            idx_map = {float(t): i for i, t in enumerate(rt)}
            fold_duration = float(len(dt_times) * 2.0)
            detector_intervals = []
            triggered = 0
            alarm_info = []
            for t in al:
                idx = idx_map[float(t)]
                p = modes[args.mode]
                act, gate, conf, unc = gate_for_alarm(
                    args, t, idx, p, modes["base"], modes["mcd"],
                    modes["mmcd"], sops[k])
                alarm_info.append({
                    "t": float(t), "idx": idx, "activated": act,
                    "gate": gate, "confidence": conf, "uncertainty": unc,
                })
                if act:
                    triggered += 1
                    detector_intervals.append(
                        (float(t), min(float(t) + gate, fold_duration)))

            pre_alarms = [a for a in alarm_info
                          if onset - sops[k] <= a["t"] < onset]
            stage1_ok = bool(pre_alarms)
            held_det = dt_times[(dt_times >= onset) & (dt_times <= end)
                                 & det_pos]
            stage2_ok = bool(len(held_det))
            det_lat = float(held_det.min() - onset) if stage2_ok else float("nan")

            confirmed = []
            for a in pre_alarms:
                if not a["activated"]:
                    continue
                lo = max(a["t"], onset)
                hi = min(a["t"] + a["gate"], end)
                cand = held_det[(held_det >= lo) & (held_det <= hi)]
                if len(cand):
                    confirmed.append(float(cand.min()))
            both_ok = bool(confirmed)
            both_lat = (min(confirmed) - onset) if confirmed else float("nan")

            tmap = dict(zip(rt.tolist(), labels.tolist()))
            stage1_false = 0
            accepted_false = 0
            for a in alarm_info:
                t = a["t"]
                if onset - sops[k] <= t < onset:
                    continue
                if tmap.get(float(t), -1) != 0:
                    continue
                stage1_false += 1
                if a["activated"]:
                    lo = float(t)
                    hi = float(t) + a["gate"]
                    if np.any((dt_times >= lo) & (dt_times <= hi) & det_pos):
                        accepted_false += 1
            suppressed_false = stage1_false - accepted_false
            inter_hours = float(np.sum(labels == 0)) * 15.0 / 3600.0

            detector_seconds = merge_seconds(detector_intervals)
            n_alarms = len(al)

            rows.append({
                "heldout": k,
                "onset": onset,
                "end": end,
                "sop": sops[k],
                "stage1_success": stage1_ok,
                "stage2_success": stage2_ok,
                "two_stage_success": both_ok,
                "det_latency": det_lat,
                "two_stage_latency": both_lat,
                "stage1_false_alarms": stage1_false,
                "accepted_false_alarms": accepted_false,
                "suppressed_false_alarms": suppressed_false,
                "interictal_hours": inter_hours,
                "alarms": n_alarms,
                "triggered": triggered,
                "detector_seconds": detector_seconds,
                "test_seconds": fold_duration,
            })

        n = len(rows)
        s1 = sum(r["stage1_success"] for r in rows)
        s2 = sum(r["stage2_success"] for r in rows)
        both = sum(r["two_stage_success"] for r in rows)
        sf = sum(r["stage1_false_alarms"] for r in rows)
        af = sum(r["accepted_false_alarms"] for r in rows)
        sup = sum(r["suppressed_false_alarms"] for r in rows)
        ih = sum(r["interictal_hours"] for r in rows)
        alarms_n = sum(r["alarms"] for r in rows)
        trig = sum(r["triggered"] for r in rows)
        det_s = sum(r["detector_seconds"] for r in rows)
        test_s = sum(r["test_seconds"] for r in rows)
        lats = [r["det_latency"] for r in rows
                if not math.isnan(r["det_latency"])]
        two_lats = [r["two_stage_latency"] for r in rows
                    if not math.isnan(r["two_stage_latency"])]
        rec = {
            "patient": name, "folds": n,
            "stage1_sn": s1 / n, "stage2_sn": s2 / n,
            "two_stage_sn": both / n,
            "stage1_false_alarms": sf,
            "accepted_false_alarms": af,
            "suppressed_false_alarms": sup,
            "stage1_fpr": sf / ih if ih > 0 else float("nan"),
            "two_stage_fpr": af / ih if ih > 0 else float("nan"),
            "det_latency": float(np.nanmean(lats)) if lats else float("nan"),
            "two_stage_latency": float(np.nanmean(two_lats))
            if two_lats else float("nan"),
            "alarms": alarms_n,
            "triggered": trig,
            "trigger_rate": trig / alarms_n if alarms_n else 0.0,
            "detector_seconds": det_s,
            "test_seconds": test_s,
            "detector_fraction": det_s / test_s if test_s else float("nan"),
            "folds_detail": rows,
        }
        per_patient.append(rec)
        total["folds"] += n
        total["stage1_pred"] += s1
        total["stage2_pred"] += s2
        total["both_pred"] += both
        total["stage1_false"] += sf
        total["accepted_false"] += af
        total["suppressed_false"] += sup
        total["alarms"] += alarms_n
        total["triggered"] += trig
        total["detector_seconds"] += det_s
        total["test_seconds"] += test_s
        total["inter_hours"] += ih
        total["latencies"].extend(lats)
        total["two_latencies"].extend(two_lats)
        print(f"{name:5s} folds={n:2d} S1={s1/n*100:6.2f}% "
              f"S2={s2/n*100:6.2f}% Two={both/n*100:6.2f}% "
              f"trigger={trig}/{alarms_n} det_frac={rec['detector_fraction']:.3f} "
              f"FA={sf}->{af}")

    n = total["folds"]
    s1 = total["stage1_pred"]
    s2 = total["stage2_pred"]
    both = total["both_pred"]
    sf = total["stage1_false"]
    af = total["accepted_false"]
    sup = total["suppressed_false"]
    ih = total["inter_hours"]
    out = {
        "common_patients": common,
        "folds": n,
        "gating": args.gating,
        "gate_sec": args.gate_sec,
        "gate_min": args.gate_min,
        "gate_max": args.gate_max,
        "confidence_threshold": args.confidence_threshold,
        "unc_weight": args.unc_weight,
        "stage1_sn": s1 / n if n else float("nan"),
        "stage2_sn": s2 / n if n else float("nan"),
        "two_stage_sn": both / n if n else float("nan"),
        "stage1_false_alarms": sf,
        "accepted_false_alarms": af,
        "suppressed_false_alarms": sup,
        "stage1_fpr": sf / ih if ih else float("nan"),
        "two_stage_fpr": af / ih if ih else float("nan"),
        "alarms": total["alarms"],
        "triggered": total["triggered"],
        "trigger_rate": total["triggered"] / total["alarms"]
        if total["alarms"] else 0.0,
        "detector_seconds": total["detector_seconds"],
        "test_seconds": total["test_seconds"],
        "detector_fraction": total["detector_seconds"] / total["test_seconds"]
        if total["test_seconds"] else float("nan"),
        "det_latency": float(np.nanmean(total["latencies"]))
        if total["latencies"] else float("nan"),
        "two_stage_latency": float(np.nanmean(total["two_latencies"]))
        if total["two_latencies"] else float("nan"),
        "patients": per_patient,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("\n============ ADAPTIVE TWO-STAGE SUMMARY ============")
    print(f"patients={len(common)} folds={n} gating={args.gating}")
    print(f"Stage1 RepNet Sn={out['stage1_sn']*100:.2f}%  FA={sf}")
    print(f"Stage2 PDNet Sn={out['stage2_sn']*100:.2f}%  "
          f"lat={out['det_latency']:.2f}s")
    print(f"Two-stage Sn={out['two_stage_sn']*100:.2f}%  "
          f"FA {sf}->{af} (suppressed {sup})  "
          f"lat={out['two_stage_latency']:.2f}s")
    print(f"Triggered={out['triggered']}/{out['alarms']} "
          f"({out['trigger_rate']*100:.2f}%)  "
          f"detector_fraction={out['detector_fraction']*100:.2f}%")
    print("saved:", args.out)


if __name__ == "__main__":
    main()
