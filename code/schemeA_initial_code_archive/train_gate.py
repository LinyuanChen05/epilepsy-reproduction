#!/usr/bin/env python
"""Train a small joint confirmation gate on frozen RepNet + PDNet outputs.

The gate is a logistic regression over RepNet probability/uncertainty and
PDNet detection features.  It is trained patient-specifically with
leave-one-fold-out: for each held-out seizure, the gate is fitted only on
alarms from the other seizures of that patient.

This is a confirmation layer after PDNet has run; it is not an
end-to-end differentiable two-stage model.  A learned gate is evaluated
without tuning its threshold on the held-out fold.
"""
import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from sweep_repnet import alarms as repnet_alarms
from two_stage_eval import fold_key, repnet_sop

FEATURES = [
    "p_mmcd", "p_mcd", "p_base", "unc", "conf",
    "p_local_max", "p_local_mean",
    "det_max", "det_count", "det_first_norm",
]


def load_evidence(args, name, rep_folds, pd_folds, keys):
    modes = {}
    alarms = {}
    det = {}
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
        rtimes = np.asarray(rz["times"], dtype=float)
        rmodes = {m: np.asarray(rz[m], dtype=float)
                  for m in ("base", "mcd", "mmcd")}
        rlabels = np.asarray(rz["labels"], dtype=int)
        modes[k] = (rtimes, rmodes, rlabels)
        alarms[k] = repnet_alarms(
            rtimes, rmodes[args.mode], args.pred_threshold, args.k, args.n)

        pz = np.load(args.pdnet_root /
                     f"pdnet_{name}_sz{k:02d}_probs.npz")
        dtimes = np.asarray(pz["times"], dtype=float)
        dprobs = np.asarray(pz["det"], dtype=float)
        dmax = dprobs[:, 4:7].max(axis=1)
        dcls = dprobs.argmax(axis=1)
        dpos = (dcls >= 4) & (dcls <= 6)
        det[k] = (dtimes, dmax, dpos)
    return modes, alarms, det


def make_samples(args, name, keys, rep_folds, pd_folds, modes, alarms, det,
                 sops):
    samples = {}
    for k in keys:
        rf = rep_folds[k]
        onset = float(rf["seizure_start"])
        end = float(rf["seizure_end"])
        rtimes, rmodes, rlabels = modes[k]
        dt_times, det_max, det_pos = det[k]
        idx_map = {float(t): i for i, t in enumerate(rtimes)}
        rows = []
        for t in alarms[k]:
            idx = idx_map[float(t)]
            lab = int(rlabels[idx])
            if lab not in (0, 1):
                continue
            p = float(rmodes[args.mode][idx])
            mcd = float(rmodes["mcd"][idx])
            base = float(rmodes["base"][idx])
            mmcd = float(rmodes["mmcd"][idx])
            unc = 0.5 * (abs(base - mcd) + abs(mcd - mmcd))
            conf = p * max(0.0, 1.0 - args.unc_weight * unc)
            lo = max(0, idx - args.local_windows)
            local = rmodes[args.mode][lo:idx + 1]
            local_max = float(local.max()) if len(local) else p
            local_mean = float(local.mean()) if len(local) else p

            gate_end = float(t) + args.gate_sec
            in_gate = (dt_times >= float(t)) & (dt_times <= gate_end)
            if in_gate.any():
                det_m = float(det_max[in_gate].max())
            else:
                det_m = 0.0
            det_c = int(np.sum(det_pos[in_gate]))
            first = dt_times[in_gate & det_pos]
            det_first = ((float(first.min()) - float(t)) / args.gate_sec
                         if len(first) else 1.0)

            true_det = dt_times[(dt_times >= onset) & (dt_times <= end)
                                & det_pos]
            det_confirm = bool(np.any(
                (true_det >= max(float(t), onset)) &
                (true_det <= min(gate_end, end))))
            is_pre = lab == 1
            label = int(is_pre and (det_confirm or args.label_mode == "preictal"))
            rows.append({
                "t": float(t),
                "label": label,
                "is_pre": is_pre,
                "det_confirm": det_confirm,
                "p_mmcd": p,
                "confidence": conf,
                "x": [p, mcd, base, unc, conf, local_max, local_mean,
                      det_m, float(det_c), det_first],
            })
        samples[k] = rows
    return samples


def fit_predict(Xtr, ytr, Xte, C):
    if len(Xte) == 0:
        return np.zeros(0, dtype=float)
    if len(Xtr) == 0:
        return np.full(len(Xte), 0.5, dtype=float)
    if len(np.unique(ytr)) < 2:
        score = 1.0 if ytr[0] == 1 else 0.0
        return np.full(len(Xte), score, dtype=float)
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(Xtr)
    Xte = scaler.transform(Xte)
    clf = LogisticRegression(
        C=C, class_weight="balanced", max_iter=2000, solver="liblinear")
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1]


def select_thresholds(samples, scores, gate_grid, bypass_grid,
                      lambda_fa, bypass_feature):
    best_gate, best_bypass = 0.5, 1.1
    best_obj = -float("inf")
    for byp in bypass_grid:
        for thr in gate_grid:
            tp = 0
            fp = 0
            for s, sc in zip(samples, scores):
                bypassed = s[bypass_feature] >= byp
                if not (bypassed or sc >= thr):
                    continue
                if s["is_pre"] and s["det_confirm"]:
                    tp += 1
                elif (not s["is_pre"]) and s["det_confirm"]:
                    fp += 1
            obj = tp - lambda_fa * fp
            if obj > best_obj:
                best_obj = obj
                best_gate, best_bypass = thr, byp
    return best_gate, best_bypass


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
    ap.add_argument("--gate-sec", type=float, default=3900.0)
    ap.add_argument("--local-windows", type=int, default=10)
    ap.add_argument("--unc-weight", type=float, default=1.0)
    ap.add_argument("--label-mode", choices=("preictal", "success"),
                    default="preictal")
    ap.add_argument("--threshold-mode", choices=("fixed", "oof"),
                    default="oof")
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="used when --threshold-mode fixed")
    ap.add_argument("--threshold-grid", default="0.2,0.3,0.4,0.5,0.6,0.7")
    ap.add_argument("--lambda-fa", type=float, default=5.0)
    ap.add_argument("--bypass-mode", choices=("none", "fixed", "oof"),
                    default="none")
    ap.add_argument("--bypass-threshold", type=float, default=0.5,
                    help="used when --bypass-mode fixed")
    ap.add_argument("--bypass-feature", choices=("p_mmcd", "confidence"),
                    default="p_mmcd")
    ap.add_argument("--bypass-grid", default="0.2,0.3,0.4,0.5,0.6,0.7,0.8")
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--out", type=Path,
                    default=Path("pdnet_gate_results.json"))
    args = ap.parse_args()

    rep_files = {Path(p).stem.replace("patient_", ""): Path(p)
                 for p in glob.glob(str(args.repnet_root / "patient_chb*.json"))}
    pd_files = {Path(p).stem.replace("patient_", ""): Path(p)
                for p in glob.glob(str(args.pdnet_root / "patient_chb*.json"))}
    common = sorted(set(rep_files) & set(pd_files))
    if not common:
        raise SystemExit("no common patient JSONs")

    print(f"common patients={len(common)}: {','.join(common)}")
    print(f"mode={args.mode} label_mode={args.label_mode} "
          f"threshold_mode={args.threshold_mode} "
          f"bypass_mode={args.bypass_mode} gate_sec={args.gate_sec}")
    grid = [float(x) for x in args.threshold_grid.split(",") if x.strip()]
    if args.bypass_mode == "none":
        bypass_grid = [1.1]
    elif args.bypass_mode == "fixed":
        bypass_grid = [args.bypass_threshold]
    else:
        bypass_grid = [float(x) for x in args.bypass_grid.split(",")
                       if x.strip()]

    per_patient = []
    total = {
        "folds": 0, "stage1_pred": 0, "two_stage_pred": 0,
        "stage1_false": 0, "accepted_false": 0, "suppressed_false": 0,
        "true_alarms": 0, "true_accepted": 0,
        "false_alarms": 0, "false_accepted": 0,
        "bypass_true": 0, "bypass_false": 0,
    }

    for name in common:
        rep = json.loads(rep_files[name].read_text())
        pd = json.loads(pd_files[name].read_text())
        rep_folds = {fold_key(f): f for f in rep["folds"]}
        pd_folds = {fold_key(f): f for f in pd["folds"]}
        keys = sorted(set(rep_folds) & set(pd_folds))
        if not keys:
            continue
        modes, alarms, det = load_evidence(
            args, name, rep_folds, pd_folds, keys)
        sops = repnet_sop([rep_folds[k] for k in keys], alarms)
        samples = make_samples(args, name, keys, rep_folds, pd_folds,
                               modes, alarms, det, sops)

        rows = []
        for k in keys:
            test = samples[k]
            train = [s for j in keys if j != k for s in samples[j]]
            Xtr = np.asarray([s["x"] for s in train], dtype=float)
            ytr = np.asarray([s["label"] for s in train], dtype=int)
            Xte = np.asarray([s["x"] for s in test], dtype=float)

            need_oof = (args.threshold_mode == "oof"
                        or args.bypass_mode == "oof")
            if len(train) == 0:
                thr = args.threshold
                byp = 1.1
            elif need_oof:
                oof_samples, oof_scores = [], []
                for j in keys:
                    if j == k:
                        continue
                    inner_train = [s for i in keys
                                   if i != k and i != j
                                   for s in samples[i]]
                    Xi = np.asarray([s["x"] for s in inner_train], dtype=float)
                    yi = np.asarray([s["label"] for s in inner_train], dtype=int)
                    Xj = np.asarray([s["x"] for s in samples[j]], dtype=float)
                    sj = fit_predict(Xi, yi, Xj, args.C)
                    oof_samples.extend(samples[j])
                    oof_scores.extend(sj.tolist())
                gate_grid = ([args.threshold]
                             if args.threshold_mode == "fixed" else grid)
                thr, byp = select_thresholds(
                    oof_samples, oof_scores, gate_grid, bypass_grid,
                    args.lambda_fa, args.bypass_feature)
            else:
                thr = args.threshold
                byp = bypass_grid[0]

            scores = fit_predict(Xtr, ytr, Xte, args.C)
            bypass_vals = np.asarray(
                [s[args.bypass_feature] for s in test], dtype=float)
            bypass_mask = bypass_vals >= byp
            confirmed = bypass_mask | (scores >= thr)

            rf = rep_folds[k]
            onset = float(rf["seizure_start"])
            stage1_ok = any(onset - sops[k] <= t < onset
                            for t in alarms[k])
            true_samples = [s for s in test if s["is_pre"]]
            true_acc = sum(s["det_confirm"] and c
                           for s, c in zip(test, confirmed) if s["is_pre"])
            false_acc = sum(c for s, c in zip(test, confirmed)
                            if (not s["is_pre"]) and s["det_confirm"])
            two_ok = bool(true_acc)
            stage1_false = sum(1 for s in test if not s["is_pre"])
            bypass_true = sum(1 for s, b in zip(test, bypass_mask)
                              if b and s["is_pre"])
            bypass_false = sum(1 for s, b in zip(test, bypass_mask)
                               if b and not s["is_pre"])
            rows.append({
                "heldout": k,
                "threshold": float(thr),
                "bypass_threshold": float(byp),
                "bypass_rate": float(bypass_mask.mean()) if len(test) else 0.0,
                "bypass_true": int(bypass_true),
                "bypass_false": int(bypass_false),
                "stage1_success": bool(stage1_ok),
                "two_stage_success": two_ok,
                "true_alarms": len(true_samples),
                "true_accepted": int(true_acc),
                "false_alarms": stage1_false,
                "false_accepted": int(false_acc),
                "suppressed_false": int(stage1_false - false_acc),
            })

        n = len(rows)
        s1 = sum(r["stage1_success"] for r in rows)
        two = sum(r["two_stage_success"] for r in rows)
        sf = sum(r["false_alarms"] for r in rows)
        fa = sum(r["false_accepted"] for r in rows)
        sup = sum(r["suppressed_false"] for r in rows)
        ta = sum(r["true_alarms"] for r in rows)
        tac = sum(r["true_accepted"] for r in rows)
        bt = sum(r["bypass_true"] for r in rows)
        bf = sum(r["bypass_false"] for r in rows)
        rec = {
            "patient": name, "folds": n,
            "stage1_sn": s1 / n, "two_stage_sn": two / n,
            "stage1_false_alarms": sf,
            "accepted_false_alarms": fa,
            "suppressed_false_alarms": sup,
            "true_alarms": ta,
            "true_accepted": tac,
            "gate_true_accept_rate": tac / ta if ta else float("nan"),
            "mean_threshold": float(np.mean([r["threshold"] for r in rows])),
            "mean_bypass_threshold": float(np.mean(
                [r["bypass_threshold"] for r in rows])),
            "bypass_true": bt,
            "bypass_false": bf,
            "false_alarms": sf,
            "false_accepted": fa,
            "folds_detail": rows,
        }
        per_patient.append(rec)
        total["folds"] += n
        total["stage1_pred"] += s1
        total["two_stage_pred"] += two
        total["stage1_false"] += sf
        total["accepted_false"] += fa
        total["suppressed_false"] += sup
        total["true_alarms"] += ta
        total["true_accepted"] += tac
        total["false_alarms"] += sf
        total["false_accepted"] += fa
        total["bypass_true"] += bt
        total["bypass_false"] += bf
        print(f"{name:5s} folds={n:2d} S1={s1/n*100:6.2f}% "
              f"Two={two/n*100:6.2f}% true_acc={tac}/{ta} "
              f"FA={sf}->{fa} suppressed={sup} byp={bt}/{bf}")

    n = total["folds"]
    out = {
        "common_patients": common,
        "folds": n,
        "mode": args.mode,
        "label_mode": args.label_mode,
        "threshold_mode": args.threshold_mode,
        "threshold": args.threshold,
        "threshold_grid": grid,
        "lambda_fa": args.lambda_fa,
        "bypass_mode": args.bypass_mode,
        "bypass_threshold": args.bypass_threshold,
        "bypass_feature": args.bypass_feature,
        "bypass_grid": bypass_grid,
        "mean_threshold": float(np.mean([r["threshold"]
                                         for p in per_patient
                                         for r in p["folds_detail"]]))
        if per_patient else float("nan"),
        "mean_bypass_threshold": float(np.mean(
            [r["bypass_threshold"] for p in per_patient
             for r in p["folds_detail"]]))
        if per_patient else float("nan"),
        "gate_sec": args.gate_sec,
        "stage1_sn": total["stage1_pred"] / n if n else float("nan"),
        "two_stage_sn": total["two_stage_pred"] / n if n else float("nan"),
        "stage1_false_alarms": total["stage1_false"],
        "accepted_false_alarms": total["accepted_false"],
        "suppressed_false_alarms": total["suppressed_false"],
        "true_alarms": total["true_alarms"],
        "true_accepted": total["true_accepted"],
        "gate_true_accept_rate": (total["true_accepted"] /
                                  total["true_alarms"]
                                  if total["true_alarms"] else float("nan")),
        "false_alarms": total["false_alarms"],
        "false_accepted": total["false_accepted"],
        "bypass_true": total["bypass_true"],
        "bypass_false": total["bypass_false"],
        "patients": per_patient,
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("\n============ GATE SUMMARY ============")
    print(f"patients={len(common)} folds={n} label_mode={args.label_mode} "
          f"threshold_mode={args.threshold_mode} "
          f"bypass_mode={args.bypass_mode} "
          f"mean_thr={out['mean_threshold']:.3f} "
          f"mean_byp={out['mean_bypass_threshold']:.3f}")
    print(f"Stage1 Sn={out['stage1_sn']*100:.2f}%  "
          f"Two-stage Sn={out['two_stage_sn']*100:.2f}%")
    print(f"True alarms accepted={out['true_accepted']}/{out['true_alarms']} "
          f"({out['gate_true_accept_rate']*100:.2f}%)")
    print(f"False alarms {out['false_alarms']}->{out['false_accepted']} "
          f"(suppressed {out['suppressed_false_alarms']})")
    print(f"Bypassed true={out['bypass_true']} false={out['bypass_false']}")
    print("saved:", args.out)


if __name__ == "__main__":
    main()
