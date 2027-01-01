#!/usr/bin/env python
"""Standalone C2 continuous-overlap low-threshold scan (0.03, 0.05, 0.08 plus 0.5/0.1 anchors).

NEW script; pure CPU; read-only on formal main_v4 and cache. Reuses (imports, never modifies)
the locked, server-verified C2 scorer and interval-circle random functions from
fix_repnet_v4_rescore_conventions_20261230.py (SHA256 36aaf0db...), so C2 hit definition is
bit-identical to report Tables 5-4 / 5-5. Hard tie-out to existing rescore C2 threshold scan
at 0.1 and 0.5 runs BEFORE any low-threshold randomization.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from fix_common_20261229 import apply_mmcd, atomic_write_json, write_csv, make_zip, publish_review, isolated_review_env
from fix_repnet_v4_rescore_conventions_20261230 import (
    build_fold_contexts, _verify_cond_against_official, score_convention,
    summarize_fold_metrics, _verify_interval_models, _make_interval_random,
)


def _self_test():
    # Synthetic dense wide envelopes (simulating low thresholds producing long alarm runs)
    models = []
    for i in range(10):
        p = f"chb{i // 2:02d}"
        base = 100000.0 + i * 20000.0
        domain = [(base, base + 7200.0)]
        target = [(base + 1800.0, base + 3600.0)]
        fd = [(base, base + 1800.0), (base + 3600.0, base + 7200.0)]
        cond_iv = [(base + 500.0, base + 4000.0)]
        m, me = None, None
        # Construct interval circle directly via score wrapper internals from rescore module
        from fix_repnet_v4_rescore_conventions_20261230 import _build_interval_circle, _score_interval_circle
        fc_iv = _build_interval_circle(domain, target, fd, cond_iv)
        h0, fa0, fs0, ts0 = _score_interval_circle(fc_iv, np.array([0.0]))
        assert int(h0[0]) == 1 and int(fa0[0]) >= 1 and float(fs0[0]) > 0
        me = {
            "p": p, "k": i, "fc_iv": fc_iv, "hit": int(h0[0]), "fa_ep": int(fa0[0]),
            "fa_state_sec": float(fs0[0]), "fa_state_sec_denom": float(fc_iv["fa_hours"] * 3600.0),
            "target_cov_sec": float(ts0[0]), "fa_hours": float(fc_iv["fa_hours"]), "cond_iv": cond_iv,
        }
        models.append(me)
    _verify_interval_models(models)
    scopes, _ = _make_interval_random(models, 200, 123)
    assert scopes["fold"]["obs_hits"] == 10 and scopes["fold"]["n_targets"] == 10
    assert "null_mean_far_per_h" in scopes["fold"] and "null_mean_fa_time_pct" in scopes["fold"]
    print("C2 LOW THRESHOLD SCAN SELF-TEST PASSED", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "main_v4"))
    ap.add_argument("--cache-root", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "repnet"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "c2_lowthr_scan_20261230"))
    ap.add_argument("--rescore-summary", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "rescore_conventions_20261230" / "rescore_conventions_summary.json"))
    ap.add_argument("--thresholds", default="0.5,0.1,0.08,0.05,0.03")
    ap.add_argument("--n-rep", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        with isolated_review_env():
            _self_test()
        return

    t0 = time.time()
    run_dir = Path(args.run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    r_summary = json.loads(Path(args.rescore_summary).read_text(encoding="utf-8"))
    ref_scan = {(round(float(s["threshold"]), 6), s["conv"]): s for s in r_summary["threshold_scan"]}

    contexts, _folds_by_p, _meta = build_fold_contexts(summary, run_dir, args.cache_root, 100)
    mmcd_d = int(summary["mmcd_D"])
    probs = [apply_mmcd(c["st"]["pred_mc1"], c["st"]["seg"], D=mmcd_d, causal=True) for c in contexts]
    k_p, n_p = int(contexts[0]["k_pred"]), int(contexts[0]["n_pred"])
    refr = float(contexts[0]["refractory"])

    thresholds = [float(x) for x in str(args.thresholds).split(",") if x.strip()]
    all_results = []
    per_pat_tables = {}

    print(f"[phase 1] computing C2 on all 100 folds for thresholds {thresholds} (main causal MMCD) and pre-verifying circles...", flush=True)
    for ti, th in enumerate(thresholds, 1):
        fold_rows, model_entries = [], []
        for ci, c in enumerate(contexts):
            raw = _verify_cond_against_official(c["st"], probs[ci], k_p, n_p, th, refr)
            m, me = score_convention("C2", c, raw)
            m["patient"] = c["p"]
            m["k"] = c["k"]
            fold_rows.append(m)
            model_entries.append(me)
        # Pre-verify circle on all 100 folds BEFORE Monte Carlo for this threshold
        _verify_interval_models(model_entries)

        obs = summarize_fold_metrics(fold_rows)
        obs_ex = summarize_fold_metrics([r for r in fold_rows if r["patient"] != "chb08"])
        obs_mask = [float(r["target_cov_denom_sec"]) > 1e-6 for r in fold_rows]
        sub_rows = [r for r, ok in zip(fold_rows, obs_mask) if ok]
        sub_models = [m for m, ok in zip(model_entries, obs_mask) if ok]
        obs_sub = summarize_fold_metrics(sub_rows)

        # Hard tie-out to existing Table 5-4 scan for 0.1 and 0.5 (guarantees identical C2 implementation)
        th_key = round(th, 6)
        if th_key in (0.1, 0.5):
            ref = ref_scan[(th_key, "C2")]
            assert int(obs["hits"]) == int(ref["hits"]), (th, "hits", obs["hits"], ref["hits"])
            assert int(obs["fa_count"]) == int(ref["fa_count"]), (th, "fa", obs["fa_count"], ref["fa_count"])
            assert abs(float(obs["fa_hours"]) - float(ref["fa_hours"])) < 1e-6
        scopes, _ = _make_interval_random(model_entries, args.n_rep, int(args.seed) + ti * 37)
        sub_scopes, _ = _make_interval_random(sub_models, args.n_rep, int(args.seed) + ti * 37 + 50000)

        rf, rp = scopes["fold"], scopes["patient"]
        rsf, rsp = sub_scopes["fold"], sub_scopes["patient"]
        all_results.append({
            "threshold": th, "obs_full100": obs, "obs_excl_chb08": obs_ex, "obs_subset98": obs_sub,
            "observable_folds": obs_sub["folds"], "random_full100": scopes, "random_subset98": sub_scopes,
        })
        per_pat_tables[th] = {p: obs["per_patient"][p] for p in obs["per_patient"]}

        print(f"[pre-verified & random done th={th:.2f}] full100 hits={obs['hits']} FA={obs['fa_count']} ({obs['far_pooled_per_h']:.4f}/h) "
              f"stateTime={obs['state_time_pct_pooled']:.2f}% p_fold={rf['p_upper_formatted']} p_pat={rp['p_upper_formatted']} ({time.time()-t0:.1f}s)", flush=True)

    # Print clean tables directly to terminal
    print("\n================ 表 A：C2 连续覆盖口径低阈值总表（主模型因果 MMCD） ================", flush=True)
    print("区间归属按正重叠时长 >0 记命中；FA 为 fa_iv 内连续段数（段/h）；随机检验 B=" + str(args.n_rep), flush=True)
    print("阈值  | 全100命中(Sn微)     | Sn病人宏 | 随机期望命中(%)   | p_fold  | p_pat   | FA段数 | FA/h   | 随机FA/h | 亮灯占比%", flush=True)
    print("-" * 128, flush=True)
    for r in all_results:
        th = r["threshold"]
        o = r["obs_full100"]
        rf = r["random_full100"]["fold"]
        rp = r["random_full100"]["patient"]
        print(f"{th:<5.2f} | {o['hits']:3d}/100 ({100*o['sn_fold_micro']:5.2f}%) | {100*o['sn_patient_macro']:7.2f}% | "
              f"{rf['null_expected_hits']:6.2f} ({100*rf['null_expected_sn_micro']:5.2f}%) | {rf['p_upper_formatted']:<7s} | "
              f"{rp['p_upper_formatted']:<7s} | {o['fa_count']:6d} | {o['far_pooled_per_h']:6.4f} | "
              f"{rf['null_mean_far_per_h']:8.4f} | {o['state_time_pct_pooled']:6.2f}%", flush=True)

    print("\n================ 表 A2：可观测子集（98 折）与剔除 chb08（95 折）对照 ================", flush=True)
    print("阈值  | 98可观测命中(Sn)        | 子集p_fold | 子集p_pat  | 剔除chb08命中(Sn)      | 目标覆盖% | 命中平均提前min(n)", flush=True)
    print("-" * 120, flush=True)
    for r in all_results:
        th = r["threshold"]
        s = r["obs_subset98"]
        rs = r["random_subset98"]
        e = r["obs_excl_chb08"]
        o = r["obs_full100"]
        print(f"{th:<5.2f} | {s['hits']:3d}/{s['folds']} ({100*s['sn_fold_micro']:5.2f}%) | {rs['fold']['p_upper_formatted']:<10s} | "
              f"{rs['patient']['p_upper_formatted']:<10s} | {e['hits']:3d}/{e['folds']} ({100*e['sn_fold_micro']:5.2f}%) | "
              f"{o['target_cov_pct_pooled']:7.2f}% | {o['lead_before_onset_min_mean']:6.2f} ({o['folds_with_lead']})", flush=True)

    print("\n================ 表 B：18 患者逐人 C2 命中（格式：命中数/fold数，与报告表 5-5 同格式） ================", flush=True)
    ths_order = [r["threshold"] for r in all_results]
    hdr = "病人   | fold数 | " + " | ".join(f"C2@{th:<4.2f}命中    " for th in ths_order)
    print(hdr, flush=True)
    print("-" * len(hdr.encode("utf-8")) if False else "-" * 100, flush=True)
    pats = sorted(per_pat_tables[ths_order[0]].keys())
    for p in pats:
        n_f = per_pat_tables[ths_order[0]][p]["n_folds"]
        cells = []
        for th in ths_order:
            d = per_pat_tables[th][p]
            cells.append(f"{d['hits']:2d}/{d['n_folds']:<2d} ({100*d['hits']/d['n_folds']:5.1f}%)")
        print(f"{p} | {n_f:4d}   | " + " | ".join(cells), flush=True)
    tot_cells = []
    for r in all_results:
        o = r["obs_full100"]
        tot_cells.append(f"{o['hits']:3d}/100({100*o['sn_fold_micro']:4.1f}%)")
    print(f"合计   |  100   | " + " | ".join(tot_cells), flush=True)

    print("\n================ 表 C：18 患者对应的 C2 干净间期 FA 率（次/段每小时，看低阈值代价） ================", flush=True)
    hdr_c = "病人   | " + " | ".join(f"th={th:<4.2f} FA/h   " for th in ths_order)
    print(hdr_c, flush=True)
    for p in pats:
        cells = [f"{per_pat_tables[th][p]['far_per_h']:11.4f}" for th in ths_order]
        print(f"{p} | " + " | ".join(cells), flush=True)

    # Save artifacts (new output dir only)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    j_path = out_dir / "c2_lowthr_summary.json"
    atomic_write_json(j_path, {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "run_dir": str(run_dir), "n_rep": int(args.n_rep),
        "convention": "C2 identical to fix_repnet_v4_rescore_conventions_20261230.py (tie-out to 0.5/0.1 scan passed); causal MMCD, SOP label window [-35m,-5m], positive overlap >1e-6s, raw refractory=0 run envelopes.",
        "results": all_results,
    })
    csv_rows = []
    for p in pats:
        row = {"patient": p, "n_folds": per_pat_tables[ths_order[0]][p]["n_folds"]}
        for th in ths_order:
            d = per_pat_tables[th][p]
            row[f"hits_th{th:.2f}"] = d["hits"]
            row[f"far_th{th:.2f}"] = d["far_per_h"]
        csv_rows.append(row)
    c_path = out_dir / "c2_lowthr_per_patient.csv"
    write_csv(c_path, list(csv_rows[0].keys()), csv_rows)
    zp = out_dir / "c2_lowthr_review.zip"
    make_zip(zp, [j_path, c_path])
    publish_review(zp)
    print(f"\nC2 LOW THRESHOLD SCAN DONE ({time.time()-t0:.1f}s) -> {zp}", flush=True)


if __name__ == "__main__":
    main()
