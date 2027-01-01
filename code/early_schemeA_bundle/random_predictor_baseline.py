#!/usr/bin/env python
"""Compare RepNet/PDNet performance against a matched Poisson random predictor.

For a target window of length T seconds, a Poisson random predictor with alarm
rate lambda (alarms/hour) has hit probability

    p = 1 - exp(-lambda * T / 3600).

Primary rate matching follows the reported metric convention:
  * RepNet prediction: mean patient/fold FPR from repnet_final_threshold01.json;
  * PDNet prediction: mean per-fold FAR from patient JSON;
  * PDNet detection: pooled event-level FAR from pdnet_detection_far.json.
Pooled-rate and row-rate variants are also reported.

The one-sided p-value is P(K_random >= K_observed) under independent
Poisson-binomial variables.  This is an offline baseline/significance check;
it does not retrain any model.
"""
import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np


def poisson_binomial_upper(ps, k):
    """Exact P(sum Bernoulli(p_i) >= k) by dynamic programming."""
    ps = [min(1.0, max(0.0, float(p))) for p in ps]
    if k <= 0:
        return 1.0
    if k > len(ps):
        return 0.0
    dp = [1.0]
    for p in ps:
        ndp = [0.0] * (len(dp) + 1)
        for j, v in enumerate(dp):
            ndp[j] += v * (1.0 - p)
            ndp[j + 1] += v * p
        dp = ndp
    return float(sum(dp[k:]))


def p_hit(rate_per_hour, target_sec):
    if rate_per_hour <= 0 or target_sec <= 0:
        return 0.0
    return float(-math.expm1(-rate_per_hour * target_sec / 3600.0))


def summarize(rows, name, alpha=0.05, primary_rate=None,
              primary_basis="mean_fold_far"):
    n = sum(int(r.get("n_folds", 1)) for r in rows)
    if n == 0:
        return {"name": name, "n_folds": 0}
    observed_k = sum(int(r.get("n_success", int(r.get("success", False))))
                     for r in rows)
    false_total = sum(int(r.get("false_alarms", 0)) for r in rows)
    hours_total = sum(float(r.get("hours", 0.0)) for r in rows)
    pooled_rate = false_total / hours_total if hours_total > 0 else 0.0

    if primary_rate is None:
        if primary_basis == "pooled":
            primary_rate = pooled_rate
        else:
            primary_rate = sum(
                float(r.get("far", 0.0)) * int(r.get("n_folds", 1))
                for r in rows) / n

    def ps_for(rate_for_row):
        ps = []
        for r in rows:
            rate = rate_for_row(r)
            p = p_hit(rate, float(r.get("target_sec", 0.0)))
            ps.extend([p] * int(r.get("n_folds", 1)))
        return ps

    ps = ps_for(lambda r: primary_rate)
    expected = float(sum(ps))
    p_upper = poisson_binomial_upper(ps, observed_k)
    var = sum(p * (1.0 - p) for p in ps)
    z = ((observed_k - expected) / math.sqrt(var)) if var > 0 else float("nan")

    ps_pooled = ps_for(lambda r: pooled_rate)
    ps_row = ps_for(
        lambda r: (float(r["false_alarms"]) / float(r["hours"]))
        if float(r.get("hours", 0.0)) > 0 else 0.0)

    if p_upper < alpha and observed_k > expected:
        verdict = "significantly better than random"
    elif observed_k < expected:
        verdict = "not better than random (observed below random expectation)"
    else:
        verdict = "not better than random"

    return {
        "name": name,
        "n_folds": n,
        "observed_success": int(observed_k),
        "observed_sensitivity": observed_k / n,
        "observed_false_alarms": int(false_total),
        "observed_hours": hours_total,
        "observed_pooled_rate_per_hour": pooled_rate,
        "observed_reported_rate_per_hour": float(primary_rate),
        "primary_rate_basis": primary_basis,
        "random_expected_success": expected,
        "random_sensitivity": expected / n,
        "random_minus_observed": expected / n - observed_k / n,
        "p_value_upper": p_upper,
        "z_score": z,
        "verdict": verdict,
        "pooled_rate_sensitivity": {
            "rate_per_hour": pooled_rate,
            "random_expected_success": float(sum(ps_pooled)),
            "random_sensitivity": float(sum(ps_pooled)) / n,
            "p_value_upper": poisson_binomial_upper(ps_pooled, observed_k),
        },
        "row_rate_sensitivity": {
            "random_expected_success": float(sum(ps_row)),
            "random_sensitivity": float(sum(ps_row)) / n,
            "p_value_upper": poisson_binomial_upper(ps_row, observed_k),
        },
        "rows_detail": rows,
    }


def _patient_hours(root, patient, mode):
    pf = Path(root) / f"patient_{patient}.json"
    if not pf.exists():
        return 0.0
    try:
        meta = json.loads(pf.read_text())
    except Exception:
        return 0.0
    total = 0.0
    for f in meta.get("folds", []):
        m = (f.get("modes") or {}).get(mode, {})
        total += float(m.get("interictal_hours", 0.0))
    return total


def load_repnet_summary(path, target_sec):
    path = Path(path)
    data = json.loads(path.read_text())
    rows = []
    if data.get("rows"):
        # Format used by repnet_final_threshold01.json (old/non-strict run).
        for r in data.get("rows", []):
            rows.append({
                "patient": r.get("patient", "?"),
                "heldout": "all",
                "n_folds": int(r.get("n_folds", 0)),
                "n_success": int(r.get("n_predicted", 0)),
                "false_alarms": int(r.get("false_alarms", 0)),
                "hours": float(r.get("interictal_hours", 0.0)),
                "far": float(r.get("fpr", 0.0)),
                "target_sec": float(target_sec),
            })
        rate = data.get("fpr_mean")
    elif data.get("patients"):
        # Format written by sweep_repnet.py, e.g. repnet_threshold_0.10.json.
        mode = data.get("mode", "mmcd")
        root = path.parent
        for r in data.get("patients", []):
            patient = r.get("patient", "?")
            rows.append({
                "patient": patient,
                "heldout": "all",
                "n_folds": int(r.get("folds", 0)),
                "n_success": int(r.get("predicted", 0)),
                "false_alarms": int(r.get("false_alarms", 0)),
                "hours": _patient_hours(root, patient, mode),
                "far": float(r.get("fpr", 0.0)),
                "target_sec": float(target_sec),
            })
        rate = (data.get("overall") or {}).get("fpr_mean", data.get("fpr_mean"))
    else:
        rate = data.get("fpr_mean")
    if rate is None and rows:
        rate = sum(r["far"] * r["n_folds"] for r in rows) / max(
            1, sum(r["n_folds"] for r in rows))
    return rows, rate


def load_repnet_folds(root, mode, target_sec):
    rows = []
    for pf in sorted(glob.glob(str(Path(root) / "patient_chb*.json"))):
        meta = json.loads(Path(pf).read_text())
        patient = meta.get("patient", Path(pf).stem)
        for f in meta.get("folds", []):
            m = (f.get("modes") or {}).get(mode)
            if not m:
                continue
            rows.append({
                "patient": patient,
                "heldout": int(f.get("heldout", 0)),
                "n_folds": 1,
                "n_success": int(bool(m.get("success"))),
                "false_alarms": int(m.get("false_alarms", 0)),
                "hours": float(m.get("interictal_hours", 0.0)),
                "far": float(m.get("fpr", 0.0)),
                "target_sec": float(target_sec),
            })
    return rows


def load_pdnet_pred(root):
    rows = []
    for pf in sorted(glob.glob(str(Path(root) / "patient_chb*.json"))):
        meta = json.loads(Path(pf).read_text())
        patient = meta.get("patient", Path(pf).stem)
        for f in meta.get("folds", []):
            if "predicted" not in f:
                continue
            rows.append({
                "patient": patient,
                "heldout": int(f.get("heldout", 0)),
                "n_folds": 1,
                "n_success": int(bool(f.get("predicted"))),
                "false_alarms": int(f.get("false_alarms", 0)),
                "hours": float(f.get("inter_hours", 0.0)),
                "far": float(f.get("far", 0.0)),
                "target_sec": float(f.get("sop", 3600.0)),
            })
    return rows


def load_pdnet_det(pdnet_root, det_json):
    path = Path(det_json)
    if not path.exists():
        return []
    det = json.loads(path.read_text())
    folds = {}
    for pf in sorted(glob.glob(str(Path(pdnet_root) / "patient_chb*.json"))):
        meta = json.loads(Path(pf).read_text())
        name = meta.get("patient", Path(pf).stem)
        for f in meta.get("folds", []):
            folds[(name, int(f.get("heldout", 0)))] = f

    rows = []
    for p in det.get("patients", []):
        name = p.get("patient")
        for r in p.get("folds_detail", []):
            k = int(r.get("heldout", 0))
            f = folds.get((name, k))
            if f is None:
                continue
            onset = float(f.get("onset", 0.0))
            end = float(f.get("end", 0.0))
            rows.append({
                "patient": name,
                "heldout": k,
                "n_folds": 1,
                "n_success": int(bool(r.get("event_success"))),
                "false_alarms": int(r.get("false_events", 0)),
                "hours": float(r.get("nonictal_hours", 0.0)),
                "far": float(r.get("event_far", 0.0)),
                "target_sec": float(max(0.0, end - onset)),
            })
    return rows


def print_result(res):
    if not res.get("n_folds"):
        print(f"{res.get('name')}: skipped (no folds)")
        return
    print(f"\n=== {res['name']} ===")
    print(f"folds={res['n_folds']} observed={res['observed_success']}/"
          f"{res['n_folds']} ({res['observed_sensitivity']*100:.2f}%) "
          f"reported_rate={res['observed_reported_rate_per_hour']:.4f}/h "
          f"pooled_rate={res['observed_pooled_rate_per_hour']:.4f}/h")
    print(f"primary: random expected={res['random_expected_success']:.2f} "
          f"({res['random_sensitivity']*100:.2f}%) "
          f"p_upper={res['p_value_upper']:.3e} "
          f"z={res['z_score']:.2f} -> {res['verdict']}")
    print(f"pooled-rate sensitivity: expected="
          f"{res['pooled_rate_sensitivity']['random_expected_success']:.2f} "
          f"p_upper={res['pooled_rate_sensitivity']['p_value_upper']:.3e}")
    print(f"row-rate sensitivity: expected="
          f"{res['row_rate_sensitivity']['random_expected_success']:.2f} "
          f"p_upper={res['row_rate_sensitivity']['p_value_upper']:.3e}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repnet-root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "repnet_patient_runs")
    ap.add_argument("--repnet-json", type=Path, default=None,
                    help="RepNet threshold result JSON; default "
                         "repnet_final_threshold01.json under --repnet-root")
    ap.add_argument("--repnet-mode", default="mmcd",
                    help="fallback mode for per-fold patient JSON")
    ap.add_argument("--repnet-target-sec", type=float, default=1800.0,
                    help="RepNet preictal target window length in seconds")
    ap.add_argument("--pdnet-root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet_runs")
    ap.add_argument("--det-json", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet_detection_far.json")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--skip-detection", action="store_true",
                    help="skip PDNet event-level detection baseline")
    ap.add_argument("--out", type=Path,
                    default=Path("random_predictor_baseline.json"))
    args = ap.parse_args()

    methods = {}

    rep_json = args.repnet_json
    if rep_json is None:
        candidate = args.repnet_root / "repnet_final_threshold01.json"
        if candidate.exists():
            rep_json = candidate
    if rep_json is not None and Path(rep_json).exists():
        rows, rate = load_repnet_summary(rep_json, args.repnet_target_sec)
        methods["repnet_prediction"] = summarize(
            rows, f"RepNet-MMCD ({Path(rep_json).name}) prediction",
            args.alpha, primary_rate=rate, primary_basis="mean_patient_fpr")
    else:
        print("WARNING: repnet_final_threshold01.json not found; "
              "fallback to patient_*.json modes (may be non-main threshold)")
        rows = load_repnet_folds(args.repnet_root, args.repnet_mode,
                                 args.repnet_target_sec)
        methods["repnet_prediction"] = summarize(
            rows, f"RepNet-MMCD ({args.repnet_mode}) prediction", args.alpha,
            primary_basis="mean_fold_far")

    pd_rows = load_pdnet_pred(args.pdnet_root)
    methods["pdnet_prediction"] = summarize(
        pd_rows, "PDNet prediction", args.alpha,
        primary_basis="mean_fold_far")

    det_rows = [] if args.skip_detection else load_pdnet_det(args.pdnet_root, args.det_json)
    if det_rows:
        methods["pdnet_detection"] = summarize(
            det_rows, "PDNet detection (event level)", args.alpha,
            primary_basis="pooled")
    else:
        if not args.skip_detection:
            print("WARNING: pdnet_detection_far.json missing or empty; "
                  "skip PDNet detection baseline")
        methods["pdnet_detection"] = {"name": "PDNet detection", "n_folds": 0}

    out = {
        "method": {
            "name": "matched Poisson random predictor",
            "formula": "p = 1 - exp(-lambda * T / 3600)",
            "test": "exact one-sided Poisson-binomial upper tail",
            "rate_matching": "primary: reported mean FPR/FAR for prediction "
                             "(RepNet fpr_mean, PDNet mean per-fold FAR); "
                             "pooled event FAR for detection; pooled-rate and "
                             "row-rate variants are also reported.",
            "note": "Folds are not independent; p-values are an event-level "
                    "baseline comparison, not a replacement for patient-level validation.",
        },
        "alpha": float(args.alpha),
        "methods": methods,
    }
    args.out.write_text(json.dumps(out, indent=2, default=float))
    for res in methods.values():
        print_result(res)
    print("\nsaved:", args.out)


if __name__ == "__main__":
    main()
