#!/usr/bin/env python
"""Evaluate RepNet prediction gated by PDNet detection on common patients.

Stage 1: RepNet-MMCD prediction at 15 s resolution.
Stage 2: PDNet detection at 2 s resolution, used only to confirm a
Stage-1 alarm.  This script reads saved probabilities; it does not train.

The common patient set is the intersection of patients present in both
run directories.  RepNet has chb13 while PDNet does not; PDNet has
chb04/06/07 while RepNet does not, so the current common set is 17
patients / 84 folds.
"""
import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np

from sweep_repnet import alarms as repnet_alarms

SOP_MAX = 3600.0


def fold_key(f):
    return int(f["heldout"])


def repnet_sop(folds, alarms_by_fold):
    out = {}
    for f in folds:
        k = fold_key(f)
        s0 = float(f["seizure_start"])
        leads = []
        for g in folds:
            if fold_key(g) == k:
                continue
            g0 = float(g["seizure_start"])
            cand = [t for t in alarms_by_fold[fold_key(g)]
                    if g0 - SOP_MAX <= t < g0]
            if cand:
                leads.append(g0 - min(cand))
        apt = float(np.mean(leads)) if leads else SOP_MAX
        out[k] = min(SOP_MAX, max(0.0, apt))
    return out


def det_times_from_npz(z):
    times = np.asarray(z["times"], dtype=float)
    det = np.asarray(z["det"])
    cls = det.argmax(axis=1)
    return times, (cls >= 4) & (cls <= 6)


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
    ap.add_argument("--gate-sec", type=float, default=3900.0,
                    help="PDNet is allowed to confirm a Stage-1 alarm for "
                         "this many seconds (covers the 1 h SOP)")
    ap.add_argument("--out", type=Path, default=Path("two_stage_results.json"))
    args = ap.parse_args()

    rep_files = {Path(p).stem.replace("patient_", ""): Path(p)
                 for p in glob.glob(str(args.repnet_root / "patient_chb*.json"))}
    pd_files = {Path(p).stem.replace("patient_", ""): Path(p)
                for p in glob.glob(str(args.pdnet_root / "patient_chb*.json"))}
    common = sorted(set(rep_files) & set(pd_files))
    if not common:
        raise SystemExit("no common patient JSONs")

    print(f"common patients={len(common)}: {','.join(common)}")
    per_patient = []
    total = {
        "folds": 0, "stage1_pred": 0, "stage2_pred": 0, "both_pred": 0,
        "stage1_false": 0, "accepted_false": 0, "suppressed_false": 0,
        "inter_hours": 0.0, "latencies": [], "two_latencies": [],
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

        rep_probs = {}
        rep_times = {}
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
            if args.mode not in rz:
                raise SystemExit(f"{name} sz{k:02d}: missing {args.mode}")
            rt = np.asarray(rz["times"], dtype=float)
            rp = np.asarray(rz[args.mode], dtype=float)
            rl = np.asarray(rz["labels"], dtype=int)
            rep_probs[k] = (rp, rt, rl)
            rep_alarms_by_fold[k] = repnet_alarms(
                rt, rp, args.pred_threshold, args.k, args.n)

            pz = np.load(args.pdnet_root /
                         f"pdnet_{name}_sz{k:02d}_probs.npz")
            dt_times, det_pos = det_times_from_npz(pz)
            det_by_fold[k] = (dt_times, det_pos)

        sops = repnet_sop([rep_folds[k] for k in keys],
                          rep_alarms_by_fold)
        rows = []
        for k in keys:
            rf = rep_folds[k]
            pf = pd_folds[k]
            onset = float(rf["seizure_start"])
            end = float(rf["seizure_end"])
            rp, rt, rl = rep_probs[k]
            al = rep_alarms_by_fold[k]
            dt_times, det_pos = det_by_fold[k]
            pre_alarms = [t for t in al
                          if onset - sops[k] <= t < onset]
            stage1_ok = bool(pre_alarms)

            held_det = dt_times[(dt_times >= onset) & (dt_times <= end)
                                 & det_pos]
            stage2_ok = bool(len(held_det))
            det_lat = float(held_det.min() - onset) if stage2_ok else float("nan")

            # A Stage-1 alarm is confirmed only if PDNet detects ictal
            # activity after that alarm and after the held-out onset.
            confirmed = []
            for t in pre_alarms:
                lo = max(float(t), onset)
                hi = min(float(t) + args.gate_sec, end)
                cand = held_det[(held_det >= lo) & (held_det <= hi)]
                if len(cand):
                    confirmed.append(float(cand.min()))
            both_ok = bool(confirmed)
            both_lat = (min(confirmed) - onset) if confirmed else float("nan")

            tmap = dict(zip(rt.tolist(), rl.tolist()))
            accepted_false = 0
            stage1_false = 0
            for t in al:
                if onset - sops[k] <= t < onset:
                    continue
                if tmap.get(float(t), -1) != 0:
                    continue
                stage1_false += 1
                lo = float(t)
                hi = float(t) + args.gate_sec
                if np.any((dt_times >= lo) & (dt_times <= hi) & det_pos):
                    accepted_false += 1
            suppressed_false = stage1_false - accepted_false
            inter_hours = float(np.sum(rl == 0)) * 15.0 / 3600.0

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
            })

        n = len(rows)
        s1 = sum(r["stage1_success"] for r in rows)
        s2 = sum(r["stage2_success"] for r in rows)
        both = sum(r["two_stage_success"] for r in rows)
        sf = sum(r["stage1_false_alarms"] for r in rows)
        af = sum(r["accepted_false_alarms"] for r in rows)
        sup = sum(r["suppressed_false_alarms"] for r in rows)
        ih = sum(r["interictal_hours"] for r in rows)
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
        total["inter_hours"] += ih
        total["latencies"].extend(lats)
        total["two_latencies"].extend(two_lats)
        print(f"{name:5s} folds={n:2d} "
              f"S1={s1/n*100:6.2f}% S2={s2/n*100:6.2f}% "
              f"Two={both/n*100:6.2f}%  FA={sf}->{af}  "
              f"lat={rec['det_latency']:.1f}s")

    n = total["folds"]
    s1 = total["stage1_pred"]
    s2 = total["stage2_pred"]
    both = total["both_pred"]
    sf = total["stage1_false"]
    af = total["accepted_false"]
    sup = total["suppressed_false"]
    ih = total["inter_hours"]
    lats = total["latencies"]
    out = {
        "common_patients": common,
        "folds": n,
        "gate_sec": args.gate_sec,
        "repnet_root": str(args.repnet_root),
        "pdnet_root": str(args.pdnet_root),
        "stage1_sn": s1 / n if n else float("nan"),
        "stage2_sn": s2 / n if n else float("nan"),
        "two_stage_sn": both / n if n else float("nan"),
        "stage1_false_alarms": sf,
        "accepted_false_alarms": af,
        "suppressed_false_alarms": sup,
        "stage1_fpr": sf / ih if ih else float("nan"),
        "two_stage_fpr": af / ih if ih else float("nan"),
        "det_latency": float(np.nanmean(lats)) if lats else float("nan"),
        "two_stage_latency": float(np.nanmean(total["two_latencies"]))
        if total["two_latencies"] else float("nan"),
        "patients": per_patient,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("\n============ TWO-STAGE SUMMARY ============")
    print(f"patients={len(common)} folds={n}")
    print(f"Stage1 RepNet Sn={out['stage1_sn']*100:.2f}%  "
          f"FPR={out['stage1_fpr']:.4f}/h  FA={sf}")
    print(f"Stage2 PDNet Sn={out['stage2_sn']*100:.2f}%  "
          f"lat={out['det_latency']:.2f}s")
    print(f"Two-stage Sn={out['two_stage_sn']*100:.2f}%  "
          f"FPR={out['two_stage_fpr']:.4f}/h  "
          f"FA {sf}->{af} (suppressed {sup})  "
          f"lat={out['two_stage_latency']:.2f}s")
    print("saved:", args.out)


if __name__ == "__main__":
    main()
