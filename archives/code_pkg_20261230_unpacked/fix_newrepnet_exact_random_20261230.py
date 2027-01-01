#!/usr/bin/env python
"""Exact circular time-shift random baseline for formal RepNet R1 100-fold run (main_v4).

NEW standalone script; read-only on run outputs; imports (never modifies) locked/verified modules.
Builds one monitoring-time concatenated circle PER FOLD containing ALL target pieces and ALL
clean-interictal FA pieces of that fold (not a single chosen circle like the earlier bundle export),
so n_targets == 100 folds and observed hits/FA/false-hours tie out EXACTLY to summary.json.
Every fold's circle scorer is cross-checked against official fix_common eval_prediction_events
at 7 generic shifts BEFORE randomization (inside run_random_for_models).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from fix_common_20261229 import (
    merge_intervals, subtract_intervals, intersect_intervals, eval_prediction_events,
    kofn_alert_events, apply_mmcd, atomic_write_json, atomic_write_text, write_csv,
    make_zip, publish_review, isolated_review_env, load_clean_cache_meta,
)
from fix_repnet_loso_v4_20261230 import _stream_from_npz, merge_touching
from fix_pdnet_exact_random_20261229 import build_fold_circle, run_random_for_models


def _build_mode_probs(st, mname, mmcd_d, mcd_t):
    if mname == "base_eval":
        return st["pred_eval"]
    if mname == f"mcd_t{mcd_t}":
        return st["pred_mcd"]
    if mname == "mmcd_causal_mc":
        return apply_mmcd(st["pred_mc1"], st["seg"], D=mmcd_d, causal=True)
    if mname == "mmcd_paper_mc":
        return apply_mmcd(st["pred_mc1"], st["seg"], D=mmcd_d, causal=False)
    if mname == "mmcd_causal_eval":
        return apply_mmcd(st["pred_eval"], st["seg"], D=mmcd_d, causal=True)
    if mname == "mmcd_paper_eval":
        return apply_mmcd(st["pred_eval"], st["seg"], D=mmcd_d, causal=False)
    raise ValueError(mname)


def compute_task_models(run_dir, cache_root, tmode, mname, summary, cal_data):
    out_dir = Path(run_dir)
    lc = summary["label_config"]
    sph_c = float(lc["sph_sec"])
    sih_c = float(lc["sih_sec"])
    k_pred, n_pred = int(summary["k_of_n"][0]), int(summary["k_of_n"][1])
    refractory = float(summary["refractory_sec"])
    mmcd_d = int(summary["mmcd_D"])
    mcd_key = next(k_name for k_name in summary["systems"][tmode] if k_name.startswith("mcd_t"))
    mcd_t = int(mcd_key.split("mcd_t")[1])

    if summary["sop_mode"] != "fixed":
        raise SystemExit(f"This exact random script expects fixed SOP mode, got {summary['sop_mode']}")

    # Build streams for all patients present in summary's primary system.
    ref_system = summary["systems"][tmode][mname]
    requested_p = list(ref_system["per_patient"].keys())
    streams, meta_by_pat = {}, {}
    for p in requested_p:
        meta_by_pat[p] = load_clean_cache_meta(Path(cache_root) / p)
    for p in requested_p:
        fjs = sorted((out_dir / "folds").glob(f"{p}_k*.json"))
        for fj_path in fjs:
            fj = json.loads(fj_path.read_text(encoding="utf-8"))
            k = int(fj["heldout"])
            streams[(p, k)] = _stream_from_npz(fj["npz"])

    # Domain and target intervals identical to run_postprocess fixed SOP branch.
    dom_by, tgt_by, fa_by = {}, {}, {}
    for (p, k), st in streams.items():
        s_k = st["onset"]
        t_iv = [(s_k - float(lc["sop_sec"]), s_k - sph_c)]
        stream_iv = merge_touching(list(zip(st["t_start"].tolist(), st["times"].tolist())))
        all_sih = merge_touching([(float(s) - sih_c, float(e) + sih_c) for s, e in meta_by_pat[p]["all_global_seizures_abs"]])
        fa_iv = subtract_intervals(stream_iv, all_sih)
        d_iv = merge_touching(intersect_intervals(stream_iv, t_iv) + fa_iv)
        dom_by[(p, k)], tgt_by[(p, k)], fa_by[(p, k)] = d_iv, t_iv, fa_iv

    # Threshold per fold: fixed from summary threshold (0.5 default verified by tie-out), OOF from saved JSON.
    models = []
    for (p, k), st in sorted(streams.items()):
        probs = _build_mode_probs(st, mname, mmcd_d, mcd_t)
        if tmode == "fixed":
            thr = 0.5
        else:
            thr = float(cal_data[f"{tmode}__{mname}"][f"{p}_k{k:03d}"]["chosen"])
        ev = kofn_alert_events(st["times"], probs, k_pred, n_pred, thr,
                               refractory=refractory, seg_ids=st["seg"],
                               expected_dt=st["step"], merge_inactive_windows=0)
        alert_ts = [e["t"] for e in ev]
        r = eval_prediction_events(ev, dom_by[(p, k)], tgt_by[(p, k)], false_excluded_intervals=tgt_by[(p, k)])
        fa_eval = subtract_intervals(dom_by[(p, k)], merge_intervals(tgt_by[(p, k)]))
        fc = build_fold_circle(dom_by[(p, k)], tgt_by[(p, k)], fa_eval, alert_ts,
                               {"kind": "pred", "dom": dom_by[(p, k)], "target": tgt_by[(p, k)], "exc": merge_intervals(tgt_by[(p, k)])})
        models.append((p, fc, bool(r["hits"][0]), int(r["false_events"])))
    return models, ref_system


def _self_test():
    assert int("mcd_t5".split("mcd_t")[1]) == 5
    assert _build_mode_probs({"pred_eval": np.array([0.1, 0.2]), "pred_mc1": np.array([0.3, 0.4]),
                              "pred_mcd": np.array([0.2, 0.3]), "seg": np.array([0, 0])}, "mcd_t5", 2, 5).shape == (2,)
    rng = np.random.default_rng(42)
    models = []
    for p in ("chbA", "chbB"):
        for k in range(2):
            dom = [(0.0, 300.0), (320.0, 800.0)]
            tgt = [(50.0, 120.0)]
            exc = merge_intervals(tgt)
            fa = subtract_intervals(dom, exc)
            al = [float(x) for x in rng.uniform(0, 800, size=18)]
            fc = build_fold_circle(dom, tgt, fa, al, {"kind": "pred", "dom": dom, "target": tgt, "exc": exc})
            r = eval_prediction_events([{"t": x} for x in al], dom, tgt, tgt)
            models.append((p, fc, bool(r["hits"][0]), int(r["false_events"])))
    res, _ = run_random_for_models(models, 50, 123, 4)
    assert res["fold"]["n_targets"] == 4 and res["fold"]["obs_hits"] == sum(int(m[2]) for m in models)
    print("NEW REPNET EXACT RANDOM SELF-TEST PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "main_v4"))
    ap.add_argument("--cache-root", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "repnet"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "exact_random_main"))
    ap.add_argument("--n-rep", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        with isolated_review_env():
            _self_test()
        return

    t0 = time.time()
    run_dir = Path(args.run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    cal_data = json.loads((run_dir / "threshold_calibration_oof.json").read_text(encoding="utf-8"))
    assert int(summary["total_folds"]) == 100 and not summary["allow_partial"], "expect complete 100-fold non-pilot summary"

    jobs = [
        ("fixed", "base_eval"),
        ("fixed", f"mcd_t5"),
        ("fixed", "mmcd_causal_mc"),
        ("fixed", "mmcd_paper_mc"),
        ("calibrate_oof", "mmcd_causal_mc"),
    ]
    results = []
    for i, (tmode, mname) in enumerate(jobs, 1):
        models, sm = compute_task_models(run_dir, args.cache_root, tmode, mname, summary, cal_data)
        # Hard tie-out BEFORE running random baseline
        nh = sum(int(m[2]) for m in models)
        nfa = sum(int(m[3]) for m in models)
        fh = sum(fc["fa_hours"] for _p, fc, _h, _fa in models)
        assert len(models) == int(sm["folds"]), (tmode, mname, len(models), sm["folds"])
        assert nh == int(sm["hits"]), (tmode, mname, "hits", nh, sm["hits"])
        assert int(nfa) == int(sm["false_events_clean_interictal"]), (tmode, mname, "FA", nfa, sm["false_events_clean_interictal"])
        assert abs(fh - float(sm["false_hours_clean_interictal"])) < 1e-6, (tmode, mname, "FH", fh, sm["false_hours_clean_interictal"])
        print(f"[tie-out OK] {tmode}/{mname}: folds={len(models)} hits={nh} FA={nfa} FH={fh:.4f} matches summary.json", flush=True)

        scopes, obs_chk = run_random_for_models(models, args.n_rep, args.seed + i * 53, len(models))
        results.append({"tag": f"repnet_newR1_{tmode}_{mname}", "tmode": tmode, "mmcd_mode": mname,
                        "main_summary_ref": {k: sm[k] for k in ("folds", "hits", "sn_fold_micro", "sn_patient_macro",
                                                               "fpr_pooled_per_h", "fpr_patient_macro_per_h",
                                                               "auc_window_oof_fold_macro", "false_events_clean_interictal",
                                                               "false_hours_clean_interictal")},
                        "scopes": scopes})
        f, p = scopes["fold"], scopes["patient"]
        print(f"[{tmode}/{mname}] obs={f['obs_hits']}/{f['n_targets']} ({100*f['obs_sn_micro']:.2f}%) "
              f"null_h={f['null_expected_hits']:.2f}/{p['null_expected_hits']:.2f} "
              f"p_fold={f['p_upper_formatted']} p_pat={p['p_upper_formatted']} "
              f"FAR_obs={f['obs_far_per_h']:.4f} FAR_null={f['null_mean_far_per_h']:.4f}", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "newrepnet_exact_random_summary.json", {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "run_dir": str(run_dir), "total_folds": summary["total_folds"],
        "n_rep": args.n_rep,
        "method": "Monitoring-time concatenated circle per fold containing ALL target and FA pieces of that fold; fixed FA hours; B random circular shifts. Tie-out to summary.json and per-fold official eval_prediction_events cross-check passed.",
        "results": results})
    md = ["# RepNet R1 新 100 折正式模型：精确循环时间平移随机检验（B=5000，已与主汇总逐项核验一致）", ""]
    rows = []
    for r in results:
        for sc in ("fold", "patient"):
            s = r["scopes"][sc]
            md.append(f"- `{r['tag']}` [{sc}]: 观测 {s['obs_hits']}/{s['n_targets']} (Sn={100*s['obs_sn_micro']:.2f}%)，"
                      f"随机期望 {s['null_expected_hits']:.2f} ({100*s['null_expected_sn_micro']:.2f}%)，单侧 p={s['p_upper_formatted']}；"
                      f"FAR={s['obs_far_per_h']:.4f}/h（随机均值 {s['null_mean_far_per_h']:.4f}/h）")
            rows.append({"tag": r["tag"], "shift_scope": sc, **s})
    atomic_write_text(out_dir / "newrepnet_exact_random_summary.md", "\n".join(md) + "\n")
    write_csv(out_dir / "newrepnet_exact_random_summary.csv", list(rows[0].keys()), rows)
    zp = out_dir / "newrepnet_exact_random_review.zip"
    make_zip(zp, [out_dir / "newrepnet_exact_random_summary.json", out_dir / "newrepnet_exact_random_summary.md",
                  out_dir / "newrepnet_exact_random_summary.csv"])
    publish_review(zp)
    print(f"NEW REPNET EXACT RANDOM DONE ({time.time()-t0:.1f}s) -> {zp}", flush=True)


if __name__ == "__main__":
    main()
