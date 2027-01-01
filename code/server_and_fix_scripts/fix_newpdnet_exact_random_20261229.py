#!/usr/bin/env python
"""Exact circular time-shift random baseline for the formal new PDNet 98-fold run.

NEW standalone script; read-only on run outputs; imports (never modifies) locked modules.
Reuses verified monitoring-time circle scorer and per-fold official cross-checks from
fix_pdnet_exact_random_20261229.py. Ties out every task's hits/Sn/FA/false-hours to the
postprocess summary.json BEFORE computing B=5000 random replicates (fold & patient scopes).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from fix_common_20261229 import (
    PDNET_PATIENTS, merge_intervals, subtract_intervals, eval_prediction_events,
    eval_detection_events, group_detection_events, atomic_write_json, atomic_write_text,
    write_csv, make_zip, publish_review, isolated_review_env,
)
from fix_pdnet_paper_20261229 import _fold_stream_arrays, _ref_alert_times
from fix_pdnet_exact_random_20261229 import build_fold_circle, run_random_for_models


def compute_streams_and_sops(out_dir, cache_root):
    out_dir = Path(out_dir)
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    cal_data = json.loads((out_dir / "threshold_calibration_oof.json").read_text(encoding="utf-8"))
    folds = []
    for p in sorted(PDNET_PATIENTS):
        for fjson in sorted((out_dir / "folds").glob(f"{p}_k*.json")):
            d = json.loads(fjson.read_text(encoding="utf-8"))
            folds.append(d)
    # Group by patient in canonical PDNET_PATIENTS order, sorted by heldout index.
    by_pat = {}
    for d in folds:
        by_pat.setdefault(d["patient"], {})[int(d["heldout"])] = d

    streams, meta_by_pat = {}, {}
    for p in PDNET_PATIENTS:
        if p not in by_pat:
            continue
        metas = __import__("fix_common_20261229", fromlist=["load_clean_cache_meta"])
        meta = metas.load_clean_cache_meta(Path(cache_root) / p)
        meta_by_pat[p] = meta
        for k, fj in sorted(by_pat[p].items()):
            st = _fold_stream_arrays(fj["npz"])
            st["eff_event_gap"] = max(st["step_sec"], 2.0)
            st["refr_ref"] = 30.0
            st["det_decision"] = "argmax_ictal"
            st["det_prob_threshold"] = 0.5
            streams[(p, k)] = st

    # Exact OOF SOP from OTHER folds' reference alerts (identical to postprocess lines 623-641).
    k_of_n = summary["k_of_n"] if "k_of_n" in summary else [9, 15]
    k_pred, n_pred = int(k_of_n[0]), int(k_of_n[1])
    sop_ref_thr, sop_max, fallback_sop = 0.5, 3600.0, 1800.0
    ref_alerts = {}
    for key, st in streams.items():
        _, ts = _ref_alert_times(st, sop_ref_thr, k_pred, n_pred, 0.0)
        ref_alerts[key] = ts
    sops = {}
    for (p, k), st in streams.items():
        leads = []
        for (p2, k2), st2 in streams.items():
            if p2 != p or k2 == k:
                continue
            g0 = st2["onset"]
            cand = [t for t in ref_alerts[(p2, k2)] if g0 - sop_max <= t < g0]
            if cand:
                leads.append(g0 - min(cand))
        apt = float(np.mean(leads)) if leads else fallback_sop
        sops[(p, k)] = min(sop_max, max(0.0, apt))

    th_fixed = float(summary["evaluation_rules"]["fixed_threshold"])
    tasks_streams = {"pred_fixed": [], "pred_cal": [], "det": []}
    for (p, k), st in sorted(streams.items()):
        all_seiz = meta_by_pat[p]["all_global_seizures_abs"]
        # Domain intervals identical to postprocess _domain_and_ictal.
        from fix_common_20261229 import domain_intervals_from_mask
        dom = domain_intervals_from_mask(st["times"], np.ones(len(st["times"]), dtype=bool), st["step_sec"])
        target = [(st["onset"] - sops[(p, k)], st["onset"])]
        exc = merge_intervals(target + all_seiz)
        fa_iv_p = subtract_intervals(dom, exc)

        for key_name, thr in (("pred_fixed", th_fixed),
                              ("pred_cal", float(cal_data[f"{p}_k{k}_calibrate_oof"]["chosen"]))):
            ev, _ts = _ref_alert_times(st, thr, k_pred, n_pred, 0.0)
            r = eval_prediction_events(ev, dom, target, exc)
            fc = build_fold_circle(dom, target, fa_iv_p, [e["t"] for e in ev],
                                   {"kind": "pred", "dom": dom, "target": target, "exc": exc})
            tasks_streams[key_name].append((p, fc, bool(r["hits"][0]), int(r["false_events"])))

        dev = group_detection_events(st["times"], st["det"], seg_ids=st["seg"], expected_dt=st["step_sec"],
                                     event_gap=st["eff_event_gap"], refractory=st["refr_ref"],
                                     decision=st["det_decision"], prob_threshold=st["det_prob_threshold"])
        dr = eval_detection_events(dev, dom, [(st["onset"], st["end"])], all_seiz)
        fa_iv_d = subtract_intervals(dom, all_seiz)
        dev_ts = [e["t_alert"] if "t_alert" in e else e["t"] for e in dev]
        fc_d = build_fold_circle(dom, [(st["onset"], st["end"])], fa_iv_d, dev_ts,
                                 {"kind": "det", "dom": dom, "target": [(st["onset"], st["end"])], "all_ictal": all_seiz})
        tasks_streams["det"].append((p, fc_d, bool(dr["successes"][0]), int(dr["false_events"])))
    return summary, tasks_streams


def _agg_patients(models):
    by_p = {}
    for p, _fc, h, fa in models:
        by_p.setdefault(p, [0, 0, 0.0])
        by_p[p][0] += int(h)
        by_p[p][1] += 1
        # fa_hours from circle
    return by_p


def _self_test():
    rng = np.random.default_rng(123)
    models = []
    for p in ("chbT1", "chbT2"):
        for k in range(2):
            dom = [(0.0, 400.0), (420.0, 900.0)]
            target = [(210.0, 280.0)]
            exc = merge_intervals(target + [(80.0, 100.0)])
            fa = subtract_intervals(dom, exc)
            al = [float(x) for x in rng.uniform(0, 900, size=20)]
            ctx = {"kind": "pred", "dom": dom, "target": target, "exc": exc}
            fc = build_fold_circle(dom, target, fa, al, ctx)
            r = eval_prediction_events([{"t": x} for x in al], dom, target, exc)
            models.append((p, fc, bool(r["hits"][0]), int(r["false_events"])))
    res, chk = run_random_for_models(models, 50, 99, 4)
    assert "fold" in res and "patient" in res and 0 < res["fold"]["p_upper_better_than_random"] <= 1.0
    json.dumps(res)
    print("NEW PDNET EXACT RANDOM SELF-TEST PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p05_pdnet" / "main_classbal_eq9"))
    ap.add_argument("--cache-root", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "pdnet"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p06_random_newpdnet_exact"))
    ap.add_argument("--n-rep", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        with isolated_review_env():
            _self_test()
        return

    t0 = time.time()
    run_dir = Path(args.run_dir)
    summary, tstreams = compute_streams_and_sops(run_dir, args.cache_root)
    sys_fixed = summary["systems"]["fixed"]
    sys_cal = summary["systems"]["calibrate_oof"]

    # Hard tie-out to formal summary.json BEFORE randomization.
    for key, ref in (("pred_fixed", sys_fixed["prediction_preictal"]),
                     ("pred_cal", sys_cal["prediction_preictal"]),
                     ("det", sys_fixed["detector_alone"])):
        ms = tstreams[key]
        nh = sum(int(h) for _p, _fc, h, _fa in ms)
        nfa = sum(int(fa) for _p, _fc, _h, fa in ms)
        fh = sum(fc["fa_hours"] for _p, fc, _h, _fa in ms)
        assert abs(nh / len(ms) - ref["sn_fold_micro"]) < 1e-12, (key, nh / len(ms), ref["sn_fold_micro"])
        assert int(nfa) == int(ref["total_false_events"]), (key, nfa, ref["total_false_events"])
        ref_h = ref.get("total_false_hours", ref.get("total_false_monitoring_hours"))
        assert abs(fh - float(ref_h)) < 1e-6, (key, fh, ref_h)
        print(f"[tie-out OK] {key}: folds={len(ms)} hits={nh} FA={nfa} FH={fh:.4f} matches summary.json", flush=True)

    jobs = [
        ("newpdnet_pred_fixed0.5_oofSOP", tstreams["pred_fixed"], sys_fixed["prediction_preictal"]),
        ("newpdnet_pred_calibrate_oof", tstreams["pred_cal"], sys_cal["prediction_preictal"]),
        ("newpdnet_det_alone_clean_rule", tstreams["det"], sys_fixed["detector_alone"]),
    ]
    results = []
    for i, (tag, models, ref) in enumerate(jobs, 1):
        scopes, obs_chk = run_random_for_models(models, args.n_rep, args.seed + i * 37, len(models))
        results.append({"tag": tag, "ref_summary": ref, "scopes": scopes})
        f, p = scopes["fold"], scopes["patient"]
        print(f"[{tag}] obs={f['obs_hits']}/{f['n_targets']} null_h={f['null_expected_hits']:.2f}/{p['null_expected_hits']:.2f} "
              f"p_fold={f['p_upper_formatted']} p_pat={p['p_upper_formatted']} FAR_obs={f['obs_far_per_h']:.4f} FAR_null={f['null_mean_far_per_h']:.4f}", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "newpdnet_exact_random_summary.json", {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "run_dir": str(run_dir), "total_folds": summary["total_folds"],
        "n_rep": args.n_rep, "method": "Monitoring-time circular time-shift (fold & patient scopes); fixed FA hours; tie-out to summary.json and per-fold official cross-check passed.",
        "results": results})
    md = ["# 新 PDNet 正式 98 折结果：精确循环时间平移随机基线（B=5000）", ""]
    rows = []
    for r in results:
        for sc in ("fold", "patient"):
            s = r["scopes"][sc]
            md.append(f"- `{r['tag']}` [{sc}]: 观测 {s['obs_hits']}/{s['n_targets']} ({100*s['obs_sn_micro']:.2f}%)，"
                      f"随机期望 {s['null_expected_hits']:.2f} ({100*s['null_expected_sn_micro']:.2f}%)，单侧 p={s['p_upper_formatted']}；"
                      f"FAR={s['obs_far_per_h']:.4f}/h（随机均值 {s['null_mean_far_per_h']:.4f}/h）")
            rows.append({"tag": r["tag"], "shift_scope": sc, **s})
    atomic_write_text(out_dir / "newpdnet_exact_random_summary.md", "\n".join(md) + "\n")
    write_csv(out_dir / "newpdnet_exact_random_summary.csv", list(rows[0].keys()), rows)
    zp = out_dir / "newpdnet_exact_random_review.zip"
    make_zip(zp, [out_dir / "newpdnet_exact_random_summary.json", out_dir / "newpdnet_exact_random_summary.md",
                  out_dir / "newpdnet_exact_random_summary.csv"])
    publish_review(zp)
    print(f"NEW PDNET EXACT RANDOM DONE ({time.time()-t0:.1f}s) -> {zp}", flush=True)


if __name__ == "__main__":
    main()
