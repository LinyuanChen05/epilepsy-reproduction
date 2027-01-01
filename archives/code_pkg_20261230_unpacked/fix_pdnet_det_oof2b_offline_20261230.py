#!/usr/bin/env python
"""PDNet Detector OOF2b 补充：OOF 候选剔除 sum_ictal_prob（只保留 argmax_ictal 与 max_ictal_prob）。

NEW standalone script; never modifies any previous script or output directory.
Read-only imports hash-pinned helpers from verified fix_pdnet_det_pathA_offline_20261230.py
(SHA256 pinned) so official-detection wrapper, aggregation, OOF selection and circle MC are
literally identical to the verified Path-A run.

Hard guards before publishing:
  1. Formal baseline tie-out to summary.json + per_patient_summary.csv (68 fields).
  2. Cross-run tie-out to previous Path-A outputs: 31 overlapping fixed configs and 6 original
     OOF2 rows must match previous JSON aggregates exactly AND all 588 per-fold chosen_ci must
     equal previous oof_chosen_per_fold.csv integers (when CSV present).
  3. Every circle of every MC job verified against official eval_detection_events at d=0 and
     8 displacements BEFORE any Monte Carlo replicate is drawn.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import csv
import hashlib
import json
import math
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

PREV_SCRIPT_NAME = "fix_pdnet_det_pathA_offline_20261230.py"
PREV_SCRIPT_SHA = "156d599e2f8c83e455f6614cb7e5e74a01523b7028d2bbd040e5085c3a001ca0"

_prev_path = HERE / PREV_SCRIPT_NAME
if not _prev_path.is_file():
    raise RuntimeError(f"Required verified predecessor script missing: {_prev_path}")
if hashlib.sha256(_prev_path.read_bytes()).hexdigest() != PREV_SCRIPT_SHA:
    raise RuntimeError(f"{PREV_SCRIPT_NAME} SHA256 mismatch (must be untouched original {PREV_SCRIPT_SHA})")

import fix_pdnet_det_pathA_offline_20261230 as prevA

assert Path(prevA.__file__).resolve() == _prev_path.resolve()
FIXED_CONFIGS = prevA.FIXED_CONFIGS
BASE_CI = prevA.BASE_CI

from fix_common_20261229 import (
    PDNET_PATIENTS, domain_intervals_from_mask, subtract_intervals, interval_hours,
    load_clean_cache_meta, atomic_write_json, atomic_write_text, write_csv, make_zip,
    publish_review, isolated_review_env,
)
from fix_pdnet_exact_random_20261229 import (
    build_fold_circle, verify_circle_against_official, score_fold_circle,
)

NEEDED_CI = sorted(c["ci"] for c in FIXED_CONFIGS
                   if c["decision"] != "sum_ictal_prob" or c["refractory"] == 30.0)
assert len(NEEDED_CI) == 31


def _ew(s):
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in str(s))


def _pad(s, w):
    s = str(s)
    return s + " " * max(0, w - _ew(s))


def print_table(title, headers, rows):
    print(f"\n=== {title} ===", flush=True)
    sr = [[str(x) for x in r] for r in rows]
    widths = [max([_ew(h)] + [_ew(r[j]) for r in sr]) for j, h in enumerate(headers)]
    print(" | ".join(_pad(h, widths[j]) for j, h in enumerate(headers)), flush=True)
    print("-+-".join("-" * w for w in widths), flush=True)
    for r in sr:
        print(" | ".join(_pad(r[j], widths[j]) for j in range(len(headers))), flush=True)


def short_scheme_tag(scheme):
    if scheme.startswith("OOF2_"):
        return "原OOF2(含sum)"
    if scheme.startswith("OOF2b"):
        return "OOF2b(剔sum,refr30)"
    if scheme.startswith("OOF3b"):
        return "OOF3b(剔sum,选refr)"
    return scheme[:12]


def build_oof_specs(target_fars):
    cand_ref_oof2 = [c["ci"] for c in FIXED_CONFIGS if c["refractory"] == 30.0]
    cand_oof2b = [c["ci"] for c in FIXED_CONFIGS
                  if c["refractory"] == 30.0 and c["decision"] in ("argmax_ictal", "max_ictal_prob")]
    cand_oof3b = [c["ci"] for c in FIXED_CONFIGS
                  if c["decision"] in ("argmax_ictal", "max_ictal_prob")]
    assert len(cand_ref_oof2) == 15 and len(cand_oof2b) == 8 and len(cand_oof3b) == 24
    assert set(cand_ref_oof2) <= set(NEEDED_CI)
    assert set(cand_oof2b) <= set(NEEDED_CI)
    assert set(cand_oof3b) <= set(NEEDED_CI)

    specs = []
    # Keep first 6 as exact original OOF2 (same loop order as prev run: target_far outer, fallback inner)
    # so prev_id = f"oof{6 + idx}" matches previous oof_row_id for OOF2 rows.
    for sname, cands in (("OOF2_选判据与θ(refr30固定)", cand_ref_oof2),
                         ("OOF2b_剔sum_仅argmax与maxθ(refr30固定)", cand_oof2b),
                         ("OOF3b_剔sum_联合选判据θ与refr", cand_oof3b)):
        for tf in target_fars:
            for fb in ("formal_max_sn", "conservative_min_far"):
                specs.append({"name": sname, "cands": cands, "target_far": float(tf), "fallback": fb})
    first_scheme = [s for s in specs if s["name"] == "OOF2_选判据与θ(refr30固定)"]
    for idx, s in enumerate(first_scheme):
        s["prev_id"] = f"oof{6 + idx}"
    for idx, s in enumerate(specs):
        s["id"] = f"b{idx:02d}"
    return specs


def run_oof_and_fixed_core(fold_keys, streams, dom_by_k, all_seiz_by_p, n_rep, seed, do_random, target_fars):
    t0 = time.time()
    nf = len(fold_keys)

    print(f"[pre 1/4] Computing {len(NEEDED_CI)} needed fixed configs x {nf} folds...", flush=True)
    grid_out = {}
    for k_i, ci in enumerate(NEEDED_CI):
        cfg = FIXED_CONFIGS[ci]
        rows_ci = []
        for fk in fold_keys:
            st = streams[fk]
            dom = dom_by_k[fk]
            all_seiz = all_seiz_by_p[fk[0]]
            eg = max(st["step_sec"], 2.0)
            ts, m = prevA.official_det_eval(st, dom, all_seiz, eg, cfg["refractory"], cfg["decision"], cfg["thr"])
            pos = prevA.detection_class_positive(st["det"], cfg["decision"], cfg["thr"])
            pos_frac = float(pos.mean()) if len(pos) else 0.0
            rows_ci.append({"p": fk[0], "k": fk[1], "ts": ts, "pos_win_frac": pos_frac, **m})
        grid_out[ci] = rows_ci
        if (k_i + 1) % 10 == 0 or k_i + 1 == len(NEEDED_CI):
            print(f"  ... fixed {k_i + 1}/{len(NEEDED_CI)} done ({time.time() - t0:.1f}s)", flush=True)

    base_agg = prevA.aggregate_det(grid_out[BASE_CI])

    cell_by_fold = {fk: {ci: grid_out[ci][fi] for ci in NEEDED_CI} for fi, fk in enumerate(fold_keys)}
    specs = build_oof_specs(target_fars)

    print(f"[pre 2/4] Computing {len(specs)} OOF selectors (incl. 6 original OOF2 for cross-run tie-out)...", flush=True)
    oof_jobs = []
    for spec in specs:
        chosen_ci_by_fk = {}
        target_met_by_fk = {}
        logs = []
        for fk in fold_keys:
            ci, tmet, fb_no, _rows_c = prevA.select_oof_config(
                fk, spec["cands"], cell_by_fold, spec["target_far"], spec["fallback"])
            chosen_ci_by_fk[fk] = ci
            target_met_by_fk[fk] = bool(tmet) and not fb_no
            logs.append({"job_id": spec["id"], "patient": fk[0], "fold_k": fk[1], "chosen_ci": ci})
        recs = []
        for fi, fk in enumerate(fold_keys):
            ci = chosen_ci_by_fk[fk]
            g = grid_out[ci][fi]
            recs.append({"p": fk[0], "k": fk[1], "ci": ci, "hit": g["hit"], "latency": g["latency"],
                         "fa": g["fa"], "fh": g["fh"], "target_met": target_met_by_fk[fk]})
        agg_all = prevA.aggregate_det(recs)
        tm_recs = [r for r in recs if r["target_met"]]
        agg_tm = prevA.aggregate_det(tm_recs) if tm_recs else None

        # Per-selected-config quality breakdown on test folds
        by_ci_sel = {}
        for r in recs:
            by_ci_sel.setdefault(r["ci"], []).append(r)
        sel_quality = []
        for ci_s, rs in sorted(by_ci_sel.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            h_cnt = sum(1 for x in rs if x["hit"])
            sel_quality.append({
                "ci": ci_s, "label": prevA.cfg_label(FIXED_CONFIGS[ci_s]),
                "n_chosen": len(rs), "n_hit_in_chosen": h_cnt,
                "sn_in_chosen": h_cnt / float(len(rs)),
            })

        # Circle models for OOF chosen streams
        models = []
        for fi, fk in enumerate(fold_keys):
            st = streams[fk]
            dom = dom_by_k[fk]
            all_seiz = all_seiz_by_p[fk[0]]
            ci = chosen_ci_by_fk[fk]
            ts = grid_out[ci][fi]["ts"]
            fa_iv_d = subtract_intervals(dom, all_seiz)
            fc = build_fold_circle(dom, [(st["onset"], st["end"])], fa_iv_d, list(ts),
                                   {"kind": "det", "dom": dom, "target": [(st["onset"], st["end"])], "all_ictal": all_seiz})
            g = grid_out[ci][fi]
            models.append((fk[0], fc, bool(g["hit"]), int(g["fa"])))

        cfg_counts = Counter(r["ci"] for r in recs)
        top_str = "; ".join(f"{prevA.cfg_label(FIXED_CONFIGS[ci])}×{cnt}"
                            for ci, cnt in sorted(cfg_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:4])
        oof_jobs.append({
            "spec": spec, "agg": agg_all, "agg_tm": agg_tm, "recs": recs,
            "n_target_met": int(sum(1 for v in target_met_by_fk.values() if v)),
            "top_chosen": top_str, "sel_quality": sel_quality, "models": models, "logs": logs,
        })

    # Build fixed MC models for NEEDED_CI
    print("[pre 3/4] Building all circles and pre-verifying BEFORE Monte Carlo...", flush=True)
    fixed_models = {}
    for ci in NEEDED_CI:
        ms = []
        for fi, fk in enumerate(fold_keys):
            st = streams[fk]
            dom = dom_by_k[fk]
            all_seiz = all_seiz_by_p[fk[0]]
            ts = grid_out[ci][fi]["ts"]
            fa_iv_d = subtract_intervals(dom, all_seiz)
            fc = build_fold_circle(dom, [(st["onset"], st["end"])], fa_iv_d, list(ts),
                                   {"kind": "det", "dom": dom, "target": [(st["onset"], st["end"])], "all_ictal": all_seiz})
            g = grid_out[ci][fi]
            ms.append((fk[0], fc, bool(g["hit"]), int(g["fa"])))
        fixed_models[ci] = ms

    all_mc_jobs = ([("fixed", ci, fixed_models[ci]) for ci in NEEDED_CI]
                   + [("oof", j["spec"]["id"], j["models"]) for j in oof_jobs])
    rng_ver = np.random.default_rng(2026123002)
    n_circles = 0
    t_ver = time.time()
    for jidx, (jkind, jid, models) in enumerate(all_mc_jobs):
        for mi, (p, fc, mh, mfa) in enumerate(models):
            test_d = [0.0, 0.123456789012 * fc["L"]] + list(rng_ver.uniform(0.0, fc["L"], size=6))
            verify_circle_against_official(fc, test_d)
            h0, f0 = score_fold_circle(fc, np.array([0.0]))
            assert int(h0[0]) == int(mh) and int(f0[0]) == int(mfa), (jkind, jid, mi, h0[0], mh, f0[0], mfa)
            n_circles += 1
        if (jidx + 1) % 10 == 0 or jidx + 1 == len(all_mc_jobs):
            print(f"  ... pre-MC verified {jidx + 1}/{len(all_mc_jobs)} jobs ({time.time() - t_ver:.1f}s)", flush=True)
    print(f"[pre-MC verify OK] {n_circles} circles across {len(all_mc_jobs)} jobs verified BEFORE Monte Carlo", flush=True)

    fixed_rand = {}
    oof_rand = {}
    if do_random:
        print(f"[MC] Running B={n_rep} circular shifts on {len(all_mc_jobs)} jobs...", flush=True)
        t_mc = time.time()
        for jidx, (jkind, jid, models) in enumerate(all_mc_jobs):
            sc = prevA.mc_from_verified_models(models, n_rep, seed + jidx * 1009, nf)
            if jkind == "fixed":
                fixed_rand[jid] = sc
            else:
                oof_rand[jid] = sc
            if (jidx + 1) % 5 == 0 or jidx + 1 == len(all_mc_jobs):
                print(f"  ... MC jobs {jidx + 1}/{len(all_mc_jobs)} done ({time.time() - t_mc:.1f}s)", flush=True)

    return {"base_agg": base_agg, "grid_out": grid_out, "oof_jobs": oof_jobs,
            "fixed_rand": fixed_rand, "oof_rand": oof_rand, "n_circles_verified": n_circles}


def cross_run_tieout(res, prev_json_path, prev_csv_path, prev_script_sha):
    assert prev_json_path.is_file(), f"previous Path-A summary JSON missing: {prev_json_path}"
    prev_s = json.loads(prev_json_path.read_text(encoding="utf-8"))
    prev_fixed = {(r["decision"], round(float(r["theta"]), 2), float(r["refractory_s"])): r
                  for r in prev_s["fixed_grid_all"]}
    n_fixed_cmp = 0
    for ci in NEEDED_CI:
        cfg = FIXED_CONFIGS[ci]
        key = (cfg["decision"], round(float(cfg["thr"]), 2), float(cfg["refractory"]))
        assert key in prev_fixed, f"missing config {key} in prev summary"
        pr = prev_fixed[key]
        agg = prevA.aggregate_det(res["grid_out"][ci])
        assert agg["hits"] == int(pr["hits"]), ("fixed hits mismatch", key, agg["hits"], pr["hits"])
        assert agg["total_false_events"] == int(pr["total_false_events"]), ("fixed FA mismatch", key)
        assert abs(agg["sn_fold_micro"] - float(pr["sn_fold_micro"])) < 1e-12
        assert abs(agg["sn_patient_macro"] - float(pr["sn_patient_macro"])) < 1e-12
        assert abs(agg["far_pooled"] - float(pr["far_pooled"])) < 1e-9
        n_fixed_cmp += 5

    prev_oof_rows = {r["oof_row_id"]: r for r in prev_s["oof_summary_all"]}
    ref_jobs = [j for j in res["oof_jobs"] if "prev_id" in j["spec"]]
    assert len(ref_jobs) > 0 and len({j["spec"]["prev_id"] for j in ref_jobs}) == len(ref_jobs)
    for j in ref_jobs:
        pid = j["spec"]["prev_id"]
        assert pid in prev_oof_rows, f"missing prev OOF2 row {pid}"
        pr = prev_oof_rows[pid]
        assert pr["scheme"] == j["spec"]["name"] and float(pr["target_far_other_folds"]) == j["spec"]["target_far"]
        assert pr["fallback"] == j["spec"]["fallback"]
        a = j["agg"]
        assert a["hits"] == int(pr["hits"]), ("OOF2 ref hits mismatch", pid, a["hits"], pr["hits"])
        assert a["total_false_events"] == int(pr["total_false_events"])
        assert abs(a["sn_fold_micro"] - float(pr["sn_fold_micro"])) < 1e-12
        assert abs(a["far_pooled"] - float(pr["far_pooled"])) < 1e-9

    csv_checked_choices = 0
    if prev_csv_path.is_file():
        prev_choice = {}
        for r in csv.DictReader(open(prev_csv_path, encoding="utf-8-sig")):
            prev_choice[(r["oof_row_id"], r["patient"], int(r["fold_k"]))] = int(r["chosen_ci"])
        for j in ref_jobs:
            pid = j["spec"]["prev_id"]
            for lg in j["logs"]:
                pk = (pid, lg["patient"], int(lg["fold_k"]))
                assert pk in prev_choice, f"missing {pk} in prev chosen CSV"
                assert lg["chosen_ci"] == prev_choice[pk], ("per-fold chosen_ci differs from prev run", pk)
                csv_checked_choices += 1
        assert csv_checked_choices == len(ref_jobs) * len(ref_jobs[0]["logs"]), csv_checked_choices

    print(f"[cross-run tie-out OK] {n_fixed_cmp} fixed fields (31 configs) + 6 original OOF2 rows matched prev summary; "
          f"{csv_checked_choices} per-fold chosen_ci integers matched prev CSV (prev script SHA {prev_script_sha[:12]}...).", flush=True)


def write_csv_strict(path, rows):
    fields = list(rows[0].keys())
    fset = set(fields)
    for idx, r in enumerate(rows):
        assert set(r.keys()) == fset, ("inconsistent row keys", path.name, idx)
    write_csv(path, fields, rows)
    return path


def build_tables_and_write(out_dir, res, n_rep, do_random, run_meta):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b = res["base_agg"]

    fixed_sum_rows = []
    for ci in NEEDED_CI:
        cfg = FIXED_CONFIGS[ci]
        rows_ci = res["grid_out"][ci]
        agg = prevA.aggregate_det(rows_ci)
        rf = res["fixed_rand"][ci]["fold"] if (do_random and res["fixed_rand"].get(ci)) else None
        rp = res["fixed_rand"][ci]["patient"] if (do_random and res["fixed_rand"][ci]) else None
        fixed_sum_rows.append({
            "ci": ci, "config_label": prevA.cfg_label(cfg), "decision": cfg["decision"], "theta": cfg["thr"],
            "refractory_s": cfg["refractory"], "is_baseline_formal": int(ci == BASE_CI),
            "in_oof2b_candidates": int(cfg["refractory"] == 30.0 and cfg["decision"] in ("argmax_ictal", "max_ictal_prob")),
            "hits": agg["hits"], "n_folds": agg["n_folds"],
            "sn_fold_micro": agg["sn_fold_micro"], "sn_patient_macro": agg["sn_patient_macro"],
            "far_pooled": agg["far_pooled"], "far_patient_macro": agg["far_patient_macro"],
            "total_false_events": agg["total_false_events"], "false_hours": agg["total_false_hours"],
            "latency_patient_macro_s": agg["latency_patient_macro"],
            "latency_fold_median_s": agg["latency_fold_median"],
            "pos_window_frac_pct": 100.0 * float(np.mean([r["pos_win_frac"] for r in rows_ci])),
            "p_up_fold_fmt": rf["p_upper_formatted"] if rf else None,
            "p_up_pat_fmt": rp["p_upper_formatted"] if rp else None,
            "null_exp_hits_fold": rf["null_expected_hits"] if rf else None,
        })

    oof_sum_rows = []
    for j in res["oof_jobs"]:
        s = j["spec"]
        a = j["agg"]
        tm = j["agg_tm"]
        rf = res["oof_rand"][j["spec"]["id"]]["fold"] if (do_random and res["oof_rand"].get(j["spec"]["id"])) else None
        rp = res["oof_rand"][j["spec"]["id"]]["patient"] if (do_random and res["oof_rand"].get(j["spec"]["id"])) else None
        oof_sum_rows.append({
            "job_id": s["id"], "prev_id_for_ref": s.get("prev_id"), "scheme": s["name"],
            "tag": short_scheme_tag(s["name"]), "target_far": s["target_far"], "fallback": s["fallback"],
            "n_candidates": len(s["cands"]), "n_target_met_folds": j["n_target_met"], "n_folds": a["n_folds"],
            "hits": a["hits"], "sn_fold_micro": a["sn_fold_micro"], "sn_patient_macro": a["sn_patient_macro"],
            "far_pooled": a["far_pooled"], "far_patient_macro": a["far_patient_macro"],
            "total_false_events": a["total_false_events"], "false_hours": a["total_false_hours"],
            "latency_patient_macro_s": a["latency_patient_macro"], "latency_fold_median_s": a["latency_fold_median"],
            "tm_subset_n": tm["n_folds"] if tm else 0,
            "tm_subset_sn_micro": tm["sn_fold_micro"] if tm else None,
            "tm_subset_far_pooled": tm["far_pooled"] if tm else None,
            "p_up_fold_fmt": rf["p_upper_formatted"] if rf else None,
            "p_up_pat_fmt": rp["p_upper_formatted"] if rp else None,
            "null_exp_hits_fold": rf["null_expected_hits"] if rf else None,
            "top4_chosen": j["top_chosen"],
        })

    # Per-fold detailed tables (enables exact post-hoc local diagnosis)
    fixed_pf = []
    for ci in NEEDED_CI:
        for r in res["grid_out"][ci]:
            fixed_pf.append({"ci": ci, "config_label": prevA.cfg_label(FIXED_CONFIGS[ci]),
                             "patient": r["p"], "fold_k": r["k"], "hit": r["hit"],
                             "latency_s": r["latency"], "fa": r["fa"], "fh": r["fh"],
                             "pos_win_frac": r["pos_win_frac"]})
    oof_pf = []
    for j in res["oof_jobs"]:
        s = j["spec"]
        for r in j["recs"]:
            oof_pf.append({"job_id": s["id"], "scheme": s["name"], "target_far": s["target_far"],
                           "fallback": s["fallback"], "patient": r["p"], "fold_k": r["k"],
                           "chosen_ci": r["ci"], "chosen_label": prevA.cfg_label(FIXED_CONFIGS[r["ci"]]),
                           "hit": r["hit"], "latency_s": r["latency"], "fa": r["fa"], "fh": r["fh"],
                           "target_met_on_other_folds": r["target_met"]})

    sel_q_rows = []
    for j in res["oof_jobs"]:
        s = j["spec"]
        for q in j["sel_quality"]:
            sel_q_rows.append({"job_id": s["id"], "scheme": s["name"], "target_far": s["target_far"],
                               "fallback": s["fallback"], **q})

    files = [
        write_csv_strict(out_dir / "oof2b_summary.csv", oof_sum_rows),
        write_csv_strict(out_dir / "fixed_subset_summary.csv", fixed_sum_rows),
        write_csv_strict(out_dir / "oof_per_fold_results.csv", oof_pf),
        write_csv_strict(out_dir / "fixed_per_fold_results.csv", fixed_pf),
        write_csv_strict(out_dir / "oof_selected_quality.csv", sel_q_rows),
    ]
    summary_json = {
        "created_by": Path(__file__).name, "run_meta": run_meta, "n_rep": n_rep, "do_random": do_random,
        "baseline_formal": {k: v for k, v in b.items() if k != "per_patient"},
        "n_circles_pre_mc_verified": res["n_circles_verified"],
        "oof2b_summary_all": oof_sum_rows, "fixed_subset_summary_all": fixed_sum_rows,
    }
    pj = out_dir / "oof2b_summary.json"
    atomic_write_json(pj, summary_json); files.append(pj)
    readme = (
        "PDNet OOF2b 补充说明：OOF 候选剔除 sum_ictal_prob，只保留 argmax_ictal 与 max_ictal_prob。\n"
        "- 命中/FA/随机检验规则与上一轮 fix_pdnet_det_pathA_offline_20261230.py 逐字相同（直接 hash-pin 导入其函数）。\n"
        "- oof2b_summary.csv：18 行 = 前 6 行原 OOF2（含 sum，已与上一轮跨运行硬对账一致）+ 中间 6 行 OOF2b（refr30 固定，8 候选）+ 后 6 行 OOF3b（剔 sum 且开放 refr 0/10/30，24 候选）。\n"
        "- OOF 选择严格物理隔离目标 fold 记录，仅用同病人其他 fold 的 OOF 流；无偏 OOF 每行附带延迟宏均值与命中折延迟中位数。\n"
        "- oof_per_fold_results.csv 与 fixed_per_fold_results.csv 给出逐 fold 命中与延迟，可复核任意病人或选中配置组的表现。\n"
    )
    pr = out_dir / "README_OOF2B.txt"
    atomic_write_text(pr, readme); files.append(pr)

    zip_path = out_dir / "pdnet_det_oof2b_review.zip"
    make_zip(zip_path, files)
    dst = publish_review(zip_path)
    print(f"[zip OK] {zip_path}", flush=True)
    print(f"[review published] {dst}", flush=True)
    return oof_sum_rows


def print_summaries(res, oof_sum_rows, do_random):
    b = res["base_agg"]
    nf = b["n_folds"]
    print("\n================ 1) 基线（正式 68 项硬对账通过） ================", flush=True)
    print(f"Detector alone 基线：{b['hits']}/{nf}（微 {100*b['sn_fold_micro']:.2f}% / 宏 {100*b['sn_patient_macro']:.2f}%），"
          f"FAR pooled {b['far_pooled']:.4f}/h（宏 {b['far_patient_macro']:.4f}/h），延迟宏 {b['latency_patient_macro']:.2f}s / 命中折中位 {b['latency_fold_median']:.2f}s。", flush=True)

    print("\n================ 2) 原 OOF2（含 sum）vs OOF2b（剔除 sum）vs OOF3b（剔 sum 且开放 refr） ================", flush=True)
    rows = []
    for r in oof_sum_rows:
        rows.append([
            r["tag"], f"{r['target_far']:g}", "formal" if r["fallback"] == "formal_max_sn" else "minFAR",
            f"{r['hits']}/{nf} ({100*r['sn_fold_micro']:.2f}%)", f"{100*r['sn_patient_macro']:.2f}%",
            f"{r['far_pooled']:.3f}", f"{r['latency_patient_macro_s']:.1f}", f"{r['latency_fold_median_s']:.1f}",
            f"{r['n_target_met_folds']}", r["p_up_fold_fmt"] or "-",
        ])
    print_table("18 行 OOF 对照（无偏选择，B=5000 圆环随机）",
                ["方案", "tFAR", "回退", "Sn微(命中)", "Sn宏", "FARpool/h", "延迟宏s", "延迟中位s", "达标折数", "随机p(fold)"], rows)

    # Per-patient comparison for key schemes: baseline, ref OOF2 tFAR=4 formal, OOF2b tFAR=4 formal, OOF2b tFAR=2 formal, OOF2b tFAR=4 minFAR
    def find_job(scheme_prefix, tf, fb):
        for j in res["oof_jobs"]:
            if (j["spec"]["name"].startswith(scheme_prefix) and abs(j["spec"]["target_far"] - tf) < 1e-9
                    and j["spec"]["fallback"] == fb):
                return j
        raise KeyError((scheme_prefix, tf, fb))

    jobs_show = [
        ("原OOF2 tFAR4", find_job("OOF2_", 4.0, "formal_max_sn")),
        ("OOF2b tFAR4", find_job("OOF2b", 4.0, "formal_max_sn")),
        ("OOF2b tFAR2", find_job("OOF2b", 2.0, "formal_max_sn")),
        ("OOF3b tFAR4", find_job("OOF3b", 4.0, "formal_max_sn")),
    ]
    seen = []
    for r in res["grid_out"][BASE_CI]:
        if r["p"] not in seen:
            seen.append(r["p"])
    pats = seen
    base_pf = {(r["p"], r["k"]): r for r in res["grid_out"][BASE_CI]}
    jmaps = [{ (r["p"], r["k"]): r for r in j["recs"] } for _lbl, j in jobs_show]

    prows = []
    for p in pats:
        p_ks = [k for (pp, k) in base_pf if pp == p]
        n_p = len(p_ks)
        b_h = sum(1 for k in p_ks if base_pf[(p, k)]["hit"])
        row = [p, n_p, f"{b_h}/{n_p}"]
        for jm in jmaps:
            hh = sum(1 for k in p_ks if jm[(p, k)]["hit"])
            row.append(f"{hh}/{n_p}")
        prows.append(row)
    # Add total row
    tot_row = ["合计(微)", nf, f"{b['hits']}/{nf}"] + [f"{j['agg']['hits']}/{nf}" for _lbl, j in jobs_show]
    prows.append(tot_row)
    print_table("逐病人命中数对照（基线 vs 关键 OOF 方案）",
                ["病人", "折数", "基线"] + [lbl for lbl, _j in jobs_show], prows)

    # What do chb16, chb20, chb23 choose in OOF2b tFAR=4 (formal) now that sum is gone?
    j_ob4 = find_job("OOF2b", 4.0, "formal_max_sn")
    print("\n在 OOF2b tFAR=4（formal）下 chb16 / chb20 / chb23 实际选中的配置与测试折命中情况：", flush=True)
    for p in ("chb16", "chb20", "chb23"):
        rs = [r for r in j_ob4["recs"] if r["p"] == p]
        cnt = Counter(r["ci"] for r in rs)
        parts = []
        for ci, n_c in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0])):
            h_sub = sum(1 for r in rs if r["ci"] == ci and r["hit"])
            parts.append(f"{prevA.cfg_label(FIXED_CONFIGS[ci])} 选{n_c}折(中{h_sub})")
        hh = sum(1 for r in rs if r["hit"])
        print(f"  {p}：总命中 {hh}/{len(rs)} | " + "；".join(parts), flush=True)

    print("\nOOF2b 最常选配置 top4（tFAR=4 与 tFAR=2 的 formal 行）：", flush=True)
    for j in (find_job("OOF2b", 4.0, "formal_max_sn"), find_job("OOF2b", 2.0, "formal_max_sn")):
        print(f"  [{j['spec']['name']} tFAR={j['spec']['target_far']:g}] {j['top_chosen']}", flush=True)
    if not do_random:
        print("[note] 本次使用了 --skip-random，随机 p 列未计算。", flush=True)


def run_formal(args):
    out_dir = Path(args.out).expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"输出目录已存在且非空，拒绝覆盖：{out_dir}。请换全新 --out 路径。")
    run_dir = Path(args.run_dir).expanduser().resolve()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    per_csv = run_dir / "per_patient_summary.csv"

    cfg_files = sorted(run_dir.glob("run_config_shard*.json"))
    cache_root = Path(args.cache_root).expanduser()
    if cfg_files:
        cfgs = [json.loads(p.read_text(encoding="utf-8")) for p in cfg_files]
        base_tc = cfgs[0]["train_config"]
        for c in cfgs[1:]:
            if c["train_config"] != base_tc:
                raise SystemExit("run_config_shard*.json train_config 不一致；拒绝混跑。")
        if "cache_root" in cfgs[0]:
            cache_root = Path(cfgs[0]["cache_root"])
    if not cache_root.is_dir():
        raise SystemExit(f"cache_root not found: {cache_root}")

    folds = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run_dir / "folds").glob("*.json"))]
    by_pat = {}
    for d in folds:
        by_pat.setdefault(d["patient"], {})[int(d["heldout"])] = d
    assert set(by_pat.keys()) == set(PDNET_PATIENTS)

    streams, dom_by_k, all_seiz_by_p, fold_keys = {}, {}, {}, []
    for p in PDNET_PATIENTS:
        meta = load_clean_cache_meta(Path(cache_root) / p)
        all_seiz_by_p[p] = meta["all_global_seizures_abs"]
        ks = sorted(by_pat[p].keys())
        assert ks == list(range(len(meta["evaluable_seizures_abs"]))), (p, ks)
        for k in ks:
            fj = by_pat[p][k]
            npz_path = Path(fj["npz"])
            if not npz_path.is_file():
                npz_path = run_dir / "folds" / f"{p}_k{k:03d}_probs.npz"
            npz_path = npz_path.resolve()
            assert run_dir in npz_path.parents and npz_path.is_file(), f"npz outside run_dir: {npz_path}"
            st = prevA.load_fold_stream_local(npz_path)
            streams[(p, k)] = st
            dom_by_k[(p, k)] = domain_intervals_from_mask(st["times"], np.ones(len(st["times"]), dtype=bool), st["step_sec"])
            fold_keys.append((p, k))

    t_all = time.time()
    res = run_oof_and_fixed_core(
        fold_keys, streams, dom_by_k, all_seiz_by_p, n_rep=args.n_rep, seed=args.seed,
        do_random=not args.skip_random,
        target_fars=[float(x) for x in args.oof_target_fars.split(",") if x.strip()])

    prevA.verify_formal_tieout(res["base_agg"], summary, per_csv)
    prev_dir = Path(args.prev_out_dir).expanduser()
    cross_run_tieout(res, prev_dir / "det_pathA_summary.json", prev_dir / "oof_chosen_per_fold.csv", PREV_SCRIPT_SHA)

    oof_sum_rows = build_tables_and_write(out_dir, res, args.n_rep, not args.skip_random, {
        "run_dir": str(run_dir), "prev_out_dir": str(prev_dir), "prev_script_sha256": PREV_SCRIPT_SHA,
        "module_sha256": prevA.PINNED_MODULES, "total_elapsed_sec": time.time() - t_all,
        "baseline_hit_rule": "t_alert in dom and onset <= t_alert <= end; FA = event starts in dom - all_ictal",
    })
    print_summaries(res, oof_sum_rows, not args.skip_random)
    print(f"DET OOF2B OFFLINE DONE ({time.time() - t_all:.1f}s)", flush=True)


def _self_test():
    # Synthetic multi-patient streams so original OOF2 (15 candidates) and OOF2b (8) both run
    rng = np.random.default_rng(321)
    fold_keys = []
    streams, dom_by_k, all_seiz_by_p = {}, {}, {}
    for pi, p in enumerate(("chbA", "chbB", "chbC")):
        all_seiz_by_p[p] = []
        for k in range(3):
            fk = (p, k)
            fold_keys.append(fk)
            n = 180
            step = 2.0
            times = -180.0 + (np.arange(n) + 1) * step  # -178 .. 180
            det = rng.uniform(0.01, 0.2, size=(n, 11))
            det[:, 0] = rng.uniform(0.5, 0.95, size=n)
            onset = 0.0
            end = 40.0 + 10 * k
            # Put argmax-ictal positive windows both slightly before and inside seizure
            det[(times > -14) & (times <= 8), :] = 0.02
            det[(times > -14) & (times <= 8), 5] = 0.85
            det[(times > 12) & (times <= 30), :] = 0.02
            det[(times > 12) & (times <= 30), 5] = 0.75
            # Some diffuse sum-only signal outside target on a few windows
            det[(times > 100) & (times <= 130), 4:7] = 0.18
            det[(times > 100) & (times <= 130), 0] = 0.3
            seg = np.zeros(n, dtype=np.int64)
            from fix_common_20261229 import contiguous_segment_ids
            seg = contiguous_segment_ids(times, seg, expected_dt=step)
            streams[fk] = {"times": times, "seg": seg, "seg_raw": seg, "det": det,
                           "onset": onset, "end": end, "step_sec": step}
            dom_by_k[fk] = domain_intervals_from_mask(times, np.ones(n, dtype=bool), step)

    # Run only OOF specs' candidate configs to build a mini fake prev output? To exercise full cross_run_tieout,
    # compute needed fixed grid once via real function on synthetic data with n_rep=60.
    res = run_oof_and_fixed_core(
        fold_keys, streams, dom_by_k, all_seiz_by_p, n_rep=60, seed=999, do_random=True,
        target_fars=[1.0, 4.0])

    with isolated_review_env(), __import__("tempfile").TemporaryDirectory() as td:
        td = Path(td)
        # First produce a fake "previous Path-A" full summary/csv from a direct full-45 run using prevA logic
        # For tie-out check we only need fixed_grid_all (all 45 entries so subset lookup works) and OOF2 6 rows + CSV.
        grid_full = {}
        for ci in range(len(FIXED_CONFIGS)):
            rows_ci = []
            cfg = FIXED_CONFIGS[ci]
            for fi, fk in enumerate(fold_keys):
                if ci in res["grid_out"]:
                    rows_ci.append(res["grid_out"][ci][fi])
                else:
                    st, dom, all_s = streams[fk], dom_by_k[fk], all_seiz_by_p[fk[0]]
                    ts, m = prevA.official_det_eval(st, dom, all_s, 2.0, cfg["refractory"], cfg["decision"], cfg["thr"])
                    rows_ci.append({"p": fk[0], "k": fk[1], "ts": ts, **m})
            grid_full[ci] = rows_ci
        fixed_grid_all = []
        for ci in range(len(FIXED_CONFIGS)):
            rows_ci = grid_full[ci]
            a = prevA.aggregate_det(rows_ci)
            fixed_grid_all.append({"ci": ci, "decision": FIXED_CONFIGS[ci]["decision"],
                                   "theta": FIXED_CONFIGS[ci]["thr"], "refractory_s": FIXED_CONFIGS[ci]["refractory"],
                                   "hits": a["hits"], "sn_fold_micro": a["sn_fold_micro"],
                                   "sn_patient_macro": a["sn_patient_macro"],
                                   "total_false_events": a["total_false_events"], "far_pooled": a["far_pooled"]})
        # Simulate previous OOF2 6 rows directly from select_oof_config on all folds
        cell_full = {fk: {ci: grid_full[ci][fi] for ci in range(len(FIXED_CONFIGS))} for fi, fk in enumerate(fold_keys)}
        cand15 = [c["ci"] for c in FIXED_CONFIGS if c["refractory"] == 30.0]
        prev_oof_summary = []
        prev_csv_rows = []
        first_specs = [s for s in build_oof_specs([1.0, 4.0]) if "prev_id" in s]
        for s in first_specs:
            tf, fb, pid = s["target_far"], s["fallback"], s["prev_id"]
            recs = []
            for fi, fk in enumerate(fold_keys):
                ci, tmet, fb_no, _ = prevA.select_oof_config(fk, cand15, cell_full, tf, fb)
                g = grid_full[ci][fi]
                recs.append({"p": fk[0], "k": fk[1], "hit": g["hit"], "latency": g["latency"], "fa": g["fa"], "fh": g["fh"]})
                prev_csv_rows.append({"oof_row_id": pid, "patient": fk[0], "fold_k": fk[1], "chosen_ci": ci})
            a = prevA.aggregate_det(recs)
            prev_oof_summary.append({"oof_row_id": pid, "scheme": "OOF2_选判据与θ(refr30固定)",
                                     "target_far_other_folds": tf, "fallback": fb,
                                     "hits": a["hits"], "sn_fold_micro": a["sn_fold_micro"],
                                     "total_false_events": a["total_false_events"], "far_pooled": a["far_pooled"]})
        prev_json_p = td / "det_pathA_summary.json"
        atomic_write_json(prev_json_p, {"fixed_grid_all": fixed_grid_all, "oof_summary_all": prev_oof_summary})
        prev_csv_p = td / "oof_chosen_per_fold.csv"
        write_csv(prev_csv_p, ["oof_row_id", "patient", "fold_k", "chosen_ci"], prev_csv_rows)
        cross_run_tieout(res, prev_json_p, prev_csv_p, PREV_SCRIPT_SHA)
        # Negative test: perturb a chosen_ci in CSV -> cross_run_tieout must raise
        prev_csv_bad = td / "oof_chosen_bad.csv"
        bad_rows = [dict(r) for r in prev_csv_rows]
        bad_rows[0]["chosen_ci"] = (int(bad_rows[0]["chosen_ci"]) + 1) % len(FIXED_CONFIGS)
        write_csv(prev_csv_bad, ["oof_row_id", "patient", "fold_k", "chosen_ci"], bad_rows)
        raised = False
        try:
            cross_run_tieout(res, prev_json_p, prev_csv_bad, PREV_SCRIPT_SHA)
        except AssertionError:
            raised = True
        assert raised, "cross-run tie-out failed to detect altered chosen_ci"

        # Test output writer + zip contents
        oof_sum_rows = build_tables_and_write(td / "out_new", res, 60, True, {"self_test": True})
        assert len(oof_sum_rows) == len(res["oof_jobs"]) == 12  # 3 schemes x 2 tFAR x 2 fallback
        import zipfile as _zf
        with _zf.ZipFile(td / "out_new" / "pdnet_det_oof2b_review.zip") as z:
            assert z.testzip() is None and len(z.namelist()) == 7, z.namelist()
        print("SELF-TEST OOF2B cross-run tie-out (+/-), OOF, circles, CSV/ZIP PASSED", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p05_pdnet" / "main_classbal_eq9"))
    ap.add_argument("--cache-root", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "pdnet"))
    ap.add_argument("--prev-out-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p05_pdnet" / "det_pathA_offline_20261230"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p05_pdnet" / "det_oof2b_offline_20261230"))
    ap.add_argument("--n-rep", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--oof-target-fars", default="0.5,2.0,4.0")
    ap.add_argument("--skip-random", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
        return
    run_formal(args)


if __name__ == "__main__":
    main()
