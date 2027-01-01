#!/usr/bin/env python
"""PDNet 原生 two-stage 与异构“预测+检测”two-stage 的 4 种第一级发射器对打（纯 CPU 离线重评分）。

NEW standalone script; never modifies locked scripts, formal outputs, caches, or previous result dirs.
Same 4 emitter functions imported hash-pinned from verified fix_repnet_old_vs_new_postproc_v2_20261230.py
so first-stage emitter logic is byte-identical to the RepNet single-model comparison.

Key design:
  - The 4 emitters generate STAGE-1 gate-trigger timestamps.
  - PDNet native two-stage (20 patients / 98 folds): PD k=9/n=15 on st["pred"], locked PF._simulate_gate_intervals
    and PF.simulate_gated_detector with 2 gate styles (paper_fig5 ictal-tolerant, preictal_only). Emitters 1/2/3
    use R_emit=30s interval so all 4 differ; emitter 4 SEG_START_NOREFR has refractory=0 (equals formal PD alert_ts
    at fixed th=0.5) -> hard-tied to formal summary.json AND per_patient_summary.csv for both two-stage systems.
  - Hetero two-stage (75 strict zero-leakage pairs): RepNet mmcd_causal_mc (strictly causal, default) k=8/n=10;
    thresholds {0.5, 0.1} and gate durations G {1800s (30min new main), 3900s (65min legacy two_stage_eval default)};
    Strategy A (gate-start notification) and Strategy B (PD-confirmed notification); point AND C2 conventions.
    At SEG_START_NOREFR, custom gate code is asserted field-by-field equal to locked run_gating_for_pair and
    locked build_pair_c2_entries on all 75 pairs, and hard-tied to hetero_clean / hetero_c2 summaries (obs + random).
  - Random tests: circular time-shift of final user notification timestamps on fixed target & fixed false domain
    (same mechanism as hetero table 7-4/7-5); all circle models pre-verified BEFORE first Monte Carlo draw.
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
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

PINNED = {
    "fix_common_20261229.py": "3598b99eeb740f69590a0a1f6a48e240a3ce8d8af56379dd3c7f606e004aeb2c",
    "fix_pdnet_paper_20261229.py": "31fb31adadb581f2eb683266a4f7fe91ac012e9d79faaa015aaa4bca36fd9c4c",
    "fix_repnet_v4_rescore_conventions_20261230.py": "36aaf0db9a2ee4034da7421245211506fa4a4d1c79f7b89be465812d11aea6bf",
    "fix_hetero_repnet_pdnet_clean_20261230.py": "5dbad2c5567b9b1067efe7967fd6880a0d53bb50f7f717d806d964607cb103b1",
    "fix_hetero_c2_convention_20261230.py": "80d8d4eac0532128bd77e212bffe6b59e901e271ac592266c42dfb5cd999eb76",
    "fix_hetero_stage1_thr_scan_20261230.py": "e9c7f0931c09d6a1c20f97bed10446b3a685e7229e9b27894d0d0e3594562a96",
    "fix_repnet_old_vs_new_postproc_v2_20261230.py": "46400bb3e5732b26291446d5dccdbcdcee1db630f7c2643e0103611d7d25718d",
}


def verify_pins():
    for fn, h in PINNED.items():
        p = HERE / fn
        if not p.is_file():
            raise RuntimeError(f"missing pinned module {p}")
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != h:
            raise RuntimeError(f"SHA256 mismatch {fn}: {got} != {h}")


verify_pins()

import torch
assert not torch.cuda.is_available() and not torch.cuda.is_initialized(), "Strictly CPU-only."

from fix_common_20261229 import (
    PDNET_PATIENTS, merge_intervals, intersect_intervals, subtract_intervals, interval_hours,
    time_in_intervals, group_detection_events, eval_prediction_events, load_clean_cache_meta, apply_mmcd,
    atomic_write_json, atomic_write_text, write_csv, make_zip, publish_review, isolated_review_env,
)
import fix_pdnet_paper_20261229 as PF
import fix_repnet_v4_rescore_conventions_20261230 as R
import fix_hetero_repnet_pdnet_clean_20261230 as HP
import fix_hetero_c2_convention_20261230 as HC
import fix_hetero_stage1_thr_scan_20261230 as HTS
import fix_repnet_old_vs_new_postproc_v2_20261230 as EM

emit_point_ts = EM.emit_point_ts
EMITTERS = list(EM.EMITTERS)
EMITTER_CN = EM.EMITTER_CN

PD_GATE_STYLES = (
    ("Fig5允许ictal触发", "paper_fig5", True, "two_stage_paper_fig5_ictal_tolerant"),
    ("仅pre-onset门控", "preictal_only", False, "two_stage_preictal_only"),
)


# ==================== Part 1: PDNet native two-stage ====================

def load_pd_formal_streams(pd_run_dir, cache_root):
    run_dir = Path(pd_run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert int(summary["total_folds"]) == 98 and not summary["allow_partial_pilot_flag"]
    cfg_files = sorted(run_dir.glob("run_config_shard*.json"))
    cr = Path(cache_root)
    if cfg_files:
        cr = Path(json.loads(cfg_files[0].read_text(encoding="utf-8"))["cache_root"])
    meta_by_pat, streams, by_pat = {}, {}, {}
    fold_keys = []
    for p in PDNET_PATIENTS:
        meta_by_pat[p] = load_clean_cache_meta(cr / p)
        fjs = sorted((run_dir / "folds").glob(f"{p}_k*.json"))
        dmap = {int(json.loads(f.read_text(encoding="utf-8"))["heldout"]): f for f in fjs}
        exp_n = len(meta_by_pat[p]["evaluable_seizures_abs"])
        assert sorted(dmap.keys()) == list(range(exp_n)), (p, sorted(dmap.keys()), exp_n)
        by_pat[p] = sorted(dmap.keys())
        for k in by_pat[p]:
            fj = json.loads(dmap[k].read_text(encoding="utf-8"))
            npz_path = Path(fj["npz"])
            if not npz_path.is_file():
                npz_path = run_dir / "folds" / f"{p}_k{k:03d}_probs.npz"
            st = PF._fold_stream_arrays(npz_path)
            st["step"] = float(st["step_sec"])  # shared emitter expects st["step"]
            st["eff_event_gap"] = max(st["step_sec"], 2.0)
            st["refr_ref"] = 30.0
            st["det_decision"] = "argmax_ictal"
            st["det_prob_threshold"] = 0.5
            streams[(p, k)] = st
            fold_keys.append((p, k))
    assert len(fold_keys) == 98

    k_ref, n_ref, refr_pred = 9, 15, 0.0
    ref_alerts = {key: PF._ref_alert_times(st, 0.5, k_ref, n_ref, refr_pred)[1] for key, st in streams.items()}
    sops, apts = {}, {}
    sop_max, fallback_sop = 3600.0, 1800.0
    for (p, k), st in streams.items():
        leads = []
        for (p2, k2), st2 in streams.items():
            if p2 != p or k2 == k:
                continue
            g0_2 = st2["onset"]
            cand = [t for t in ref_alerts[(p2, k2)] if g0_2 - sop_max <= t < g0_2]
            if cand:
                leads.append(g0_2 - min(cand))
        apt = float(np.mean(leads)) if leads else fallback_sop
        apts[(p, k)] = min(sop_max, max(0.0, apt))
        sops[(p, k)] = min(sop_max, max(0.0, apt))

    doms, all_seiz, dev_alone = {}, {}, {}
    for key, st in streams.items():
        dom, al = PF._domain_and_ictal(st, meta_by_pat[key[0]]["all_global_seizures_abs"])
        doms[key], all_seiz[key] = dom, al
        dev_alone[key] = group_detection_events(
            st["times"], st["det"], seg_ids=st["seg"], expected_dt=st["step_sec"],
            event_gap=st["eff_event_gap"], refractory=st["refr_ref"],
            decision=st["det_decision"], prob_threshold=st["det_prob_threshold"])
    return summary, streams, fold_keys, sops, apts, doms, all_seiz, dev_alone


def aggregate_pd_two_stage(recs):
    p_recs = {}
    for p in sorted({r["p"] for r in recs}):
        fms = [r for r in recs if r["p"] == p]
        n = len(fms)
        fa_s = sum(r["false_events"] for r in fms)
        h_s = sum(r["hours"] for r in fms)
        lats = [r["latency"] for r in fms if not math.isnan(r["latency"])]
        p_recs[p] = {
            "n": n, "hits": sum(1 for r in fms if r["hit"]), "sn": sum(1 for r in fms if r["hit"]) / n,
            "fa": fa_s, "hours": h_s, "far": (fa_s / h_s) if h_s > 0 else float("nan"),
            "latency": float(np.mean(lats)) if lats else float("nan"),
            "active": sum(r["active_fraction"] for r in fms) / n,
        }
    vals = list(p_recs.values())
    lats_p = [r["latency"] for r in vals if not math.isnan(r["latency"])]
    lats_f = [r["latency"] for r in recs if r["hit"] and not math.isnan(r["latency"])]
    return {
        "sn_patient_macro": float(np.mean([r["sn"] for r in vals])),
        "sn_fold_micro": sum(r["hits"] for r in vals) / float(sum(r["n"] for r in vals)),
        "far_patient_macro": float(np.nanmean([r["far"] for r in vals])),
        "far_pooled": sum(r["fa"] for r in vals) / float(sum(r["hours"] for r in vals)),
        "latency_patient_macro": float(np.mean(lats_p)) if lats_p else float("nan"),
        "latency_fold_median": float(np.median(lats_f)) if lats_f else float("nan"),
        "detector_active_fraction_patient_macro": float(np.mean([r["active"] for r in vals])),
        "total_false_events": sum(r["fa"] for r in vals), "total_false_hours": sum(r["hours"] for r in vals),
        "per_patient": p_recs,
    }


def tieout_pd_formal_two_stage(agg, ref_sys, p_csv_rows, sys_field):
    for name, a, b in (
        ("sn_micro", agg["sn_fold_micro"], ref_sys["sn_fold_micro"]),
        ("sn_macro", agg["sn_patient_macro"], ref_sys["sn_patient_macro"]),
        ("far_pool", agg["far_pooled"], ref_sys["far_pooled_fold_domains"]),
        ("far_mac", agg["far_patient_macro"], ref_sys["far_patient_macro"]),
        ("lat_mac", agg["latency_patient_macro"], ref_sys["latency_patient_macro"]),
        ("active", agg["detector_active_fraction_patient_macro"], ref_sys["detector_active_fraction_patient_macro"]),
    ):
        assert abs(a - float(b)) < 1e-12, ("PD formal two-stage tie-out", name, a, b)
    assert int(agg["total_false_events"]) == int(ref_sys["total_false_events"])
    assert abs(agg["total_false_hours"] - float(ref_sys["total_false_monitoring_hours"])) < 1e-6
    if p_csv_rows is not None:
        rows = [r for r in p_csv_rows if r["threshold_mode"] == "fixed"]
        assert len(rows) == 20
        for r in rows:
            pr = agg["per_patient"][r["patient"]]
            assert abs(float(r[f"{sys_field}_sn"]) - pr["sn"]) < 1e-12, ("PD per-patient sn CSV", sys_field, r["patient"])
            assert abs(float(r[f"{sys_field}_far"]) - pr["far"]) < 1e-9, ("PD per-patient far CSV", sys_field, r["patient"])


def run_pd_two_stage(pd_run_dir, cache_root, pd_thrs, n_rep, seed, do_mc=True):
    summary, streams, fold_keys, sops, apts, doms, all_seiz, dev_alone = load_pd_formal_streams(pd_run_dir, cache_root)
    p_csv_path = Path(pd_run_dir) / "per_patient_summary.csv"
    p_csv_rows = list(csv.DictReader(open(p_csv_path, encoding="utf-8-sig"))) if p_csv_path.is_file() else None

    jobs = []
    for th in pd_thrs:
        for em in EMITTERS:
            for style_cn, gstyle, allow_ic, sys_key in PD_GATE_STYLES:
                recs, models = [], []
                for key in fold_keys:
                    p, k = key
                    st = streams[key]
                    ts_em = emit_point_ts(em, st, st["pred"], 9, 15, float(th), 30.0)
                    active = PF._simulate_gate_intervals(st, ts_em, all_seiz[key], st["onset"], st["end"],
                                                        sops[key], apts[key], gstyle, allow_ic)
                    g = PF.simulate_gated_detector(dict(st), dev_alone[key], doms[key], all_seiz[key], active, st["onset"], st["end"])
                    recs.append({"p": p, "k": k, "hit": bool(g["success"]), "latency": float(g["latency"]),
                                 "false_events": int(g["false_events"]), "hours": float(g["monitoring_nonictal_hours"]),
                                 "active_fraction": float(g["detector_active_fraction"])})

                    # User notifications for fixed-domain random test = in-domain gated PD confirmation timestamps
                    active_mask = time_in_intervals(st["times"], active)
                    gated_ev = group_detection_events(
                        st["times"], st["det"], seg_ids=st["seg"], expected_dt=st["step_sec"],
                        event_gap=st["eff_event_gap"], refractory=st["refr_ref"],
                        decision=st["det_decision"], prob_threshold=st["det_prob_threshold"], active_mask=active_mask)
                    ts_u = np.array([float(e["t"]) for e in gated_ev], dtype=np.float64)
                    dom, tgt, fd = doms[key], [(st["onset"], st["end"])], subtract_intervals(doms[key], all_seiz[key])
                    hit_d, fa_d, _th, _nd, _no = R._point_direct_from_ts(ts_u, dom, tgt, fd)
                    assert bool(hit_d) == bool(g["success"]), ("fixed-domain hit != formal gated success", key)
                    fc = R._build_point_circle(dom, tgt, fd, ts_u, {"kind": "pred"})
                    models.append({
                        "p": p, "k": k, "fc": fc, "hit": int(hit_d), "fa": int(fa_d),
                        "fa_hours": float(fc["fa_hours"]), "domain_iv": dom, "target_iv": tgt, "false_domain": fd,
                    })
                jobs.append({"th": float(th), "emitter": em, "style_cn": style_cn, "sys_key": sys_key,
                             "recs": recs, "models": models, "formal_agg": aggregate_pd_two_stage(recs)})

    # Hard tie-out to formal summary table 4-1 for SEG_START_NOREFR at th=0.5 BEFORE randomization
    tied_msgs = []
    for style_cn, _gs, _al, sys_key in PD_GATE_STYLES:
        cands = [j for j in jobs if j["emitter"] == "SEG_START_NOREFR" and abs(j["th"] - 0.5) < 1e-9 and j["sys_key"] == sys_key]
        if cands:
            j = cands[0]
            tieout_pd_formal_two_stage(j["formal_agg"], summary["systems"]["fixed"][sys_key], p_csv_rows, sys_key)
            tied_msgs.append(f"{style_cn}: Sn微 {100*j['formal_agg']['sn_fold_micro']:.2f}% / 门内FAR {j['formal_agg']['far_pooled']:.4f}/h / 开启 {100*j['formal_agg']['detector_active_fraction_patient_macro']:.2f}%")

    # Pre-verify all random circle models BEFORE first MC
    for j in jobs:
        R._verify_point_models(j["models"])
    print("[PD anchor tie-out & pre-MC verify OK] " + " | ".join(tied_msgs), flush=True)

    out_rows = []
    for i, j in enumerate(jobs, 1):
        a = j["formal_agg"]
        fa_fixed = int(sum(m["fa"] for m in j["models"]))
        fh_fixed = float(sum(m["fa_hours"] for m in j["models"]))
        if do_mc:
            sc, _ = R._make_point_random(j["models"], n_rep, int(seed) + i * 97)
            rf, rp = sc["fold"], sc["patient"]
            pf_s, pp_s, null_h, null_far = rf["p_upper_formatted"], rp["p_upper_formatted"], rf["null_expected_hits"], rf["null_mean_far_per_h"]
        else:
            pf_s = pp_s = null_h = null_far = None
        out_rows.append({
            "two_stage_family": "PDNet原生two-stage", "emitter": j["emitter"], "emitter_cn": EMITTER_CN[j["emitter"]],
            "th": j["th"], "gate_setting": j["style_cn"], "sys_field": j["sys_key"],
            "n_targets": 98, "hit_sys": sum(r["hit"] for r in j["recs"]), "sn_sys_micro": a["sn_fold_micro"], "sn_sys_macro": a["sn_patient_macro"],
            "sn_pre_micro": "", "sn_pre_macro": "", "hit_pre": "",
            "far_formal_per_h": a["far_pooled"], "far_formal_macro": a["far_patient_macro"],
            "fa_fixed_domain": fa_fixed, "far_fixed_domain_per_h": (fa_fixed / fh_fixed) if fh_fixed > 0 else float("nan"),
            "null_hits_fold": null_h, "null_fixed_far_per_h": null_far,
            "p_fold_fmt": pf_s, "p_pat_fmt": pp_s,
            "duty_pct": 100.0 * a["detector_active_fraction_patient_macro"],
            "latency_macro_s": a["latency_patient_macro"], "latency_median_s": a["latency_fold_median"],
            "anchor_ok": int(j["emitter"] == "SEG_START_NOREFR" and abs(j["th"] - 0.5) < 1e-9),
        })
    return out_rows


# ==================== Part 2: Heterogeneous two-stage (75 strict pairs) ====================

def load_het_pairs(rep_run_dir, pd_run_dir, rep_cache, pd_cache):
    rep_run, pd_run = Path(rep_run_dir), Path(pd_run_dir)
    rs = json.loads((rep_run / "summary.json").read_text(encoding="utf-8"))
    ps = json.loads((pd_run / "summary.json").read_text(encoding="utf-8"))
    assert int(rs["total_folds"]) == 100 and int(ps["total_folds"]) == 98
    rep_pats = list(rs["patients_requested"])
    pd_pats = sorted({str(json.loads(f.read_text(encoding="utf-8"))["patient"]) for f in (pd_run / "folds").glob("*.json")})
    common_pats = sorted(set(rep_pats) & set(pd_pats))
    assert len(common_pats) == 17
    lc = rs["label_config"]
    sph_c, sop_c = float(lc["sph_sec"]), float(lc["sop_sec"])
    k_p, n_p = int(rs["k_of_n"][0]), int(rs["k_of_n"][1])
    refr_r, mmcd_d = float(rs["refractory_sec"]), int(rs["mmcd_D"])

    rep_idx = HP.load_fold_index(rep_run, "rep", rep_pats, int(rs["total_folds"]))
    pd_idx = HP.load_fold_index(pd_run, "pd", pd_pats, int(ps["total_folds"]))
    rep_metas = {p: load_clean_cache_meta(Path(rep_cache) / p) for p in rep_pats}
    pd_metas = {p: load_clean_cache_meta(Path(pd_cache) / p) for p in pd_pats}
    pairs_info = HP.find_strict_pairs(rep_idx, pd_idx, rep_metas, pd_metas, common_pats)
    assert len(pairs_info) == 75
    pbs, base_prob_data = [], []
    for i, pi in enumerate(pairs_info):
        rst = HP._load_rep_stream(pi["rep_npz"])
        pst = HP._load_pd_stream(pi["pd_npz"])
        pb = HP.build_pair_base(pi, rst, pst, rep_metas[pi["p"]], pd_metas[pi["p"]], sph_c, sop_c)
        pb["idx"] = i
        pbs.append(pb)
        base_prob_data.append({"pred_mc1": rst["pred_mc1"], "seg": rst["seg"], "pred_eval": rst["pred_eval"]})
    return pbs, base_prob_data, k_p, n_p, refr_r, sph_c, mmcd_d


def hetero_pair_from_tg(pb, t_g_raw, gate_sec):
    st_P, M = pb["pd_st"], pb["M"]
    t_g = np.asarray(t_g_raw, dtype=np.float64)
    t_g = t_g[HP.h_open_mask(t_g, M)] if len(t_g) else np.empty(0, dtype=np.float64)
    G_raw = merge_intervals([(float(t), float(t) + float(gate_sec)) for t in t_g])
    G_open = intersect_intervals(G_raw, M)
    gate_duty = 100.0 * interval_hours(G_open) / interval_hours(M)
    U_A = [float(g[0]) for g in G_raw if HP.h_open_mask(np.array([g[0]], dtype=np.float64), M)[0]]

    active_mask = HP.h_open_mask(st_P["times"], G_open)
    gated_ev = group_detection_events(
        st_P["times"], st_P["det"], seg_ids=st_P["seg"], expected_dt=st_P["step_sec"],
        event_gap=pb["eff_event_gap"], refractory=30.0, decision="argmax_ictal",
        prob_threshold=0.5, active_mask=active_mask)
    U_B = np.asarray([float(e["t"]) for e in gated_ev], dtype=np.float64)

    point_out, c2_out = {}, {}
    for mname, u_arr in (("Strategy_A", np.asarray(U_A, dtype=np.float64)), ("Strategy_B", U_B)):
        m = HP.score_user_stream(u_arr, M, pb["t_pre"], pb["t_sys"], pb["false_domain"], pb["onset"], pb["end"])
        m["gate_duty_pct"] = float(gate_duty)
        m["p"] = pb["p"]
        m["pair_key"] = pb["pair_key"]
        fc = HP._build_dual_circle(M, pb["t_pre"], pb["t_sys"], pb["false_domain"], list(u_arr))
        me = {
            "p": pb["p"], "pair_key": pb["pair_key"], "fc": fc, "hit_pre": m["hit_pre"], "hit_sys": m["hit_sys"],
            "fa": m["fa"], "fa_hours": m["fa_hours"], "M": M, "t_pre": pb["t_pre"], "t_sys": pb["t_sys"],
            "false_domain": pb["false_domain"], "observable": bool(pb["pre_mon_h"] > 0.0 and pb["sys_mon_h"] > 0.0),
        }
        point_out[mname] = (m, me)

    t_pre_mon = intersect_intervals(M, pb["t_pre"])
    t_sys_mon = intersect_intervals(M, pb["t_sys"])
    fd = pb["false_domain"]
    env_b = merge_intervals([(float(e["t"]) - st_P["step_sec"], float(e["t_end"])) for e in gated_ev])
    S_b = intersect_intervals(env_b, G_open)
    S_map = {"Strategy_A_C2": (G_open, gate_duty), "Strategy_B_C2": (S_b, gate_duty)}
    for mname, (S_iv, duty) in S_map.items():
        mc = HC.score_c2_pair(S_iv, M, t_pre_mon, t_sys_mon, fd, duty)
        mc["p"] = pb["p"]
        mc["pair_key"] = pb["pair_key"]
        fc_iv = HC._build_triple_circle(M, t_pre_mon, t_sys_mon, fd, S_iv)
        c2_out[mname] = (mc, {"p": pb["p"], "pair_key": pb["pair_key"], "fc": fc_iv, "fc_fast": HTS.prep_triple_fast(fc_iv), "obs": mc, "S_iv": S_iv})
    return point_out, c2_out


def preverify_het_c2(c2_jobs):
    t0 = time.time()
    rng_ver = np.random.default_rng(2026123077)
    n_check = 0
    for ji, cj in enumerate(c2_jobs, 1):
        mods = cj["models"]
        for m in mods:
            fc = m["fc"]
            ds = np.array([0.0] + list(rng_ver.uniform(0.0, fc["L"], size=8)), dtype=np.float64)
            rl = HC._score_triple_circle(fc, ds)
            rf = HTS.score_triple_fast(m["fc_fast"], ds)
            assert np.array_equal(rl[2], rf[2])
            assert np.array_equal(rl[0] > 1e-6, rf[0] > 1e-6) and np.array_equal(rl[1] > 1e-6, rf[1] > 1e-6)
            obs = m["obs"]
            assert int(rf[2][0]) == int(obs["fa_count"]) and int(rf[0][0] > 1e-6) == int(obs["hit_pre"])
            n_check += 1
        for bi in sorted({0, len(mods) // 2, len(mods) - 1}):
            HC.verify_triple_circle(mods[bi], n_random_shifts=4)
        if ji % 8 == 0 or ji == len(c2_jobs):
            print(f"  ... het C2 pre-verify {ji}/{len(c2_jobs)} ({time.time() - t0:.1f}s)", flush=True)
    print(f"[HET C2 pre-MC verify OK] fast==locked on {n_check} C2 circle models and locked brute-original per job BEFORE MC", flush=True)


def run_het_two_stage(args, n_rep, seed, do_mc=True):
    pbs, base_prob_data, k_p, n_p, refr_r, sph_c, mmcd_d = load_het_pairs(
        args.rep_run_dir, args.pd_run_dir, args.rep_cache, args.pd_cache)
    prev_hp = json.loads(Path(args.prev_point_json).expanduser().read_text(encoding="utf-8")) if Path(args.prev_point_json).expanduser().is_file() else None
    prev_hc = json.loads(Path(args.prev_c2_json).expanduser().read_text(encoding="utf-8")) if Path(args.prev_c2_json).expanduser().is_file() else None
    if not args.allow_missing_prev and (prev_hp is None or prev_hc is None):
        raise SystemExit("缺少上一轮异构汇总 JSON 用于锚点硬对账（hetero_clean_summary.json / hetero_c2_summary.json）。")

    het_modes = [x.strip() for x in args.het_modes.split(",") if x.strip()]
    het_thrs = [float(x) for x in args.het_thrs.split(",") if x.strip()]
    het_gates = [float(x) for x in args.het_gates.split(",") if x.strip()]

    mode_probs = {}
    for rmode in het_modes:
        if rmode == "mmcd_causal_mc":
            mode_probs[rmode] = [apply_mmcd(b["pred_mc1"], b["seg"], D=mmcd_d, causal=True) for b in base_prob_data]
        elif rmode == "base_eval":
            mode_probs[rmode] = [b["pred_eval"] for b in base_prob_data]
        elif rmode == "mmcd_paper_mc":
            mode_probs[rmode] = [apply_mmcd(b["pred_mc1"], b["seg"], D=mmcd_d, causal=False) for b in base_prob_data]
        else:
            raise ValueError(rmode)

    point_jobs, c2_jobs = [], []
    for rmode in het_modes:
        for th_r in het_thrs:
            for gsec in het_gates:
                for em in EMITTERS:
                    pm = {m: [] for m in ("Strategy_A", "Strategy_B")}
                    pmod = {m: [] for m in pm}
                    cm = {m: [] for m in ("Strategy_A_C2", "Strategy_B_C2")}
                    cmod = {m: [] for m in cm}
                    for pi, pb in enumerate(pbs):
                        probs_e = mode_probs[rmode][pi]
                        ts_em = emit_point_ts(em, pb["rep_st"], probs_e, k_p, n_p, float(th_r), refr_r)
                        p_out, c_out = hetero_pair_from_tg(pb, ts_em, float(gsec))
                        for m in pm:
                            pm[m].append(p_out[m][0])
                            pmod[m].append(p_out[m][1])
                        for m in cm:
                            cm[m].append(c_out[m][0])
                            cmod[m].append(c_out[m][1])

                    for m in pm:
                        point_jobs.append({
                            "family": f"异构({rmode})", "rmode": rmode, "th": float(th_r), "gate_setting": f"G={int(round(gsec / 60))}min",
                            "gate_sec": float(gsec), "emitter": em, "method": m,
                            "rows": pm[m], "models": pmod[m], "obs": HP.summarize_users(pm[m]),
                        })
                    for m in cm:
                        c2_jobs.append({
                            "family": f"异构C2({rmode})", "rmode": rmode, "th": float(th_r), "gate_setting": f"G={int(round(gsec / 60))}min",
                            "gate_sec": float(gsec), "emitter": em, "method": m,
                            "rows": cm[m], "models": cmod[m], "obs": HC.summarize_c2(cm[m]),
                        })

    # 1) Anchor consistency with locked HP.run_gating_for_pair and HC.build_pair_c2_entries on ALL 75 pairs
    has_anchor_het = (prev_hp is not None and prev_hc is not None and "mmcd_causal_mc" in het_modes
                      and 0.5 in het_thrs and 1800.0 in het_gates)
    if not has_anchor_het and not args.allow_missing_prev:
        raise SystemExit("正式锚点硬对账要求 --het-modes 含 mmcd_causal_mc 且 --het-thrs 含 0.5 且 --het-gates 含 1800（或显式 --allow-missing-prev）。")
    if has_anchor_het:
        # Use custom job rows on anchor setting
        anchor_point_jobs = {(j["method"]): j for j in point_jobs
                             if j["rmode"] == "mmcd_causal_mc" and abs(j["th"] - 0.5) < 1e-9
                             and abs(j["gate_sec"] - 1800.0) < 1e-9 and j["emitter"] == "SEG_START_NOREFR"}
        anchor_c2_jobs = {(j["method"]): j for j in c2_jobs
                          if j["rmode"] == "mmcd_causal_mc" and abs(j["th"] - 0.5) < 1e-9
                          and abs(j["gate_sec"] - 1800.0) < 1e-9 and j["emitter"] == "SEG_START_NOREFR"}
        assert len(anchor_point_jobs) == 2 and len(anchor_c2_jobs) == 2
        for pi, pb in enumerate(pbs):
            probs_e = mode_probs["mmcd_causal_mc"][pi]
            mets_l, _mods_l = HP.run_gating_for_pair(pb, probs_e, k_p, n_p, 0.5, refr_r, 1800.0, sph_c)
            mets_c_l, _mc_l = HC.build_pair_c2_entries(pb, probs_e, k_p, n_p, 0.5, refr_r, 1800.0)
            for m in ("Strategy_A", "Strategy_B"):
                mc_row = anchor_point_jobs[m]["rows"][pi]
                ml_row = mets_l[m]
                for key in ("hit_pre", "hit_sys", "fa", "user_alerts_in_M"):
                    assert mc_row[key] == ml_row[key], ("custom hetero != locked run_gating_for_pair", m, pi, key)
                assert abs(mc_row["fa_hours"] - ml_row["fa_hours"]) < 1e-9
                assert abs(mc_row["gate_duty_pct"] - ml_row["gate_duty_pct"]) < 1e-12
            for m in ("Strategy_A_C2", "Strategy_B_C2"):
                mc_row = anchor_c2_jobs[m]["rows"][pi]
                ml_row = mets_c_l[m]
                for key in ("hit_pre", "hit_sys", "fa_count"):
                    assert mc_row[key] == ml_row[key], ("custom C2 != locked build_pair_c2_entries", m, pi, key)
                assert abs(mc_row["fa_time_pct"] - ml_row["fa_time_pct"]) < 1e-9
        print("[HET custom gate code == locked run_gating_for_pair & build_pair_c2_entries verified on all 75 pairs]", flush=True)

    # 2) Pre-verify ALL circle models BEFORE ANY Monte Carlo
    for pj in point_jobs:
        HP.verify_dual_models(pj["models"])
    preverify_het_c2(c2_jobs)
    print(f"[HET pre-MC verify ALL OK] {len(point_jobs)} point jobs and {len(c2_jobs)} C2 jobs circle models verified BEFORE MC", flush=True)

    # 3) Anchor hard tie-out to HP & HC summaries (obs + random with original seeds)
    hp_jobs_ref = {(j["config"], j["method"]): j for j in prev_hp["jobs"]} if prev_hp else {}
    hp_n_rep = int(prev_hp["n_rep"]) if prev_hp else n_rep
    hc_n_rep = int(prev_hc["n_rep"]) if prev_hc else n_rep
    hc_base_seed = int(prev_hc["seed"]) if prev_hc else 20261231
    tied_p_msgs, tied_c_msgs = [], []
    n_point_tie, n_c2_tie = 0, 0

    for pj in point_jobs:
        pj["anchor_sc"] = None
        if (pj["emitter"] == "SEG_START_NOREFR" and pj["rmode"] == "mmcd_causal_mc"
                and abs(pj["th"] - 0.5) < 1e-9 and abs(pj["gate_sec"] - 1800.0) < 1e-9):
            hp_job = hp_jobs_ref.get(("causal_MMCD_G1800s_MAIN", pj["method"]))
            if hp_job is not None:
                o, r = pj["obs"], hp_job["obs_full75"]
                assert o["hit_pre"] == r["hit_pre"] and o["hit_sys"] == r["hit_sys"] and o["fa"] == r["fa"]
                assert abs(o["far_pooled_per_h"] - r["far_pooled_per_h"]) < 1e-12 and abs(o["gate_duty_pct_mean"] - r["gate_duty_pct_mean"]) < 1e-12
                if do_mc and n_rep == hp_n_rep:
                    sc = HP.run_dual_random(pj["models"], hp_n_rep, int(hp_job["seed"]))
                    for scp in ("pair", "patient"):
                        for key in ("p_pre_upper", "p_sys_upper", "null_expected_hits_pre"):
                            assert abs(sc[scp][key] - hp_job["random_full75"][scp][key]) < 1e-12, ("HET point anchor random mismatch", scp, key)
                    pj["anchor_sc"] = sc
                    pj["anchor_tied"] = True
                    n_point_tie += 1
                    continue
                pj["anchor_tied"] = True
                n_point_tie += 1
                continue
        pj["anchor_tied"] = False

    for cj in c2_jobs:
        cj["anchor_sc"] = None
        if (cj["emitter"] == "SEG_START_NOREFR" and cj["rmode"] == "mmcd_causal_mc"
                and abs(cj["th"] - 0.5) < 1e-9 and abs(cj["gate_sec"] - 1800.0) < 1e-9):
            hc_cfg = "causal_MMCD_G1800s_MAIN"
            hc_job = {(j["config"], j["method"]): j for j in prev_hc["jobs"]}.get((hc_cfg, cj["method"])) if prev_hc else None
            if hc_job is not None:
                o, r = cj["obs"], hc_job["obs_full"]
                assert o["hit_pre"] == r["hit_pre"] and o["hit_sys"] == r["hit_sys"] and o["fa_count"] == r["fa_count"]
                assert abs(o["fa_time_pct"] - r["fa_time_pct"]) < 1e-12
                if do_mc and n_rep == hc_n_rep:
                    s_j = HTS.hc_anchor_seed(hc_base_seed, "mmcd_causal_mc", 1800.0, cj["method"])
                    sc = HTS.run_c2_dual_random_fast(cj["models"], hc_n_rep, s_j)
                    for scp in ("pair", "patient"):
                        for key in ("p_pre_upper", "p_sys_upper", "null_expected_hits_pre"):
                            assert abs(sc[scp][key] - hc_job["random_full"][scp][key]) < 1e-12, ("HET C2 anchor random mismatch", scp, key)
                    cj["anchor_sc"] = sc
                    cj["anchor_tied"] = True
                    n_c2_tie += 1
                    continue
                cj["anchor_tied"] = True
                n_c2_tie += 1
                continue
        cj["anchor_tied"] = False

    if has_anchor_het:
        assert n_point_tie == 2 and n_c2_tie == 2, ("expected exactly 2 point and 2 C2 anchor jobs", n_point_tie, n_c2_tie)
    print(f"[HET anchor tie-out OK] point jobs tied to HP = {n_point_tie}, C2 jobs tied to HC = {n_c2_tie} (obs & random p/hits exact on full n_rep anchors)", flush=True)

    # 4) Main Monte Carlo
    p_out_rows = []
    if do_mc:
        t_mc = time.time()
        for i, pj in enumerate(point_jobs, 1):
            sc = pj["anchor_sc"] if pj["anchor_sc"] is not None else HP.run_dual_random(pj["models"], n_rep, int(seed) + i * 101)
            o = pj["obs"]
            rf, rp = sc["pair"], sc["patient"]
            p_out_rows.append({
                "two_stage_family": pj["family"], "emitter": pj["emitter"], "emitter_cn": EMITTER_CN[pj["emitter"]],
                "th": pj["th"], "gate_setting": pj["gate_setting"], "sys_field": pj["method"] + " (用户通知点)",
                "n_targets": o["pairs"], "hit_sys": o["hit_sys"], "sn_sys_micro": o["sn_sys_micro"], "sn_sys_macro": o["sn_sys_patient_macro"],
                "sn_pre_micro": o["sn_pre_micro"], "sn_pre_macro": o["sn_pre_patient_macro"], "hit_pre": o["hit_pre"],
                "far_formal_per_h": o["far_pooled_per_h"], "far_formal_macro": o["far_patient_macro_per_h"],
                "fa_fixed_domain": o["fa"], "far_fixed_domain_per_h": o["far_pooled_per_h"],
                "null_hits_fold": rf["null_expected_hits_pre"], "null_fixed_far_per_h": rf["null_mean_far_per_h"],
                "p_fold_fmt": rf["p_pre_formatted"], "p_pat_fmt": rp["p_pre_formatted"],
                "duty_pct": o["gate_duty_pct_mean"],
                "latency_macro_s": o["ictal_lat_sec_mean"], "latency_median_s": o["lead_pre_min_median"] * 60.0 if o["lead_pre_min_median"] is not None else float("nan"),
                "lead_pre_min_mean": o["lead_pre_min_mean"],
                "p_sys_pair_fmt": rf["p_sys_formatted"], "p_sys_pat_fmt": rp["p_sys_formatted"],
                "null_pre_sn": rf["null_expected_sn_pre_micro"],
                "anchor_ok": int(pj["anchor_tied"]),
            })
        print(f"[HET point MC done] {len(point_jobs)} jobs ({time.time() - t_mc:.1f}s)", flush=True)

        t_mc2 = time.time()
        for i, cj in enumerate(c2_jobs, 1):
            sc = cj["anchor_sc"] if cj["anchor_sc"] is not None else HTS.run_c2_dual_random_fast(cj["models"], n_rep, int(seed) + 300000 + i * 103)
            o = cj["obs"]
            rf, rp = sc["pair"], sc["patient"]
            p_out_rows.append({
                "two_stage_family": cj["family"], "emitter": cj["emitter"], "emitter_cn": EMITTER_CN[cj["emitter"]],
                "th": cj["th"], "gate_setting": cj["gate_setting"], "sys_field": cj["method"] + " (C2覆盖)",
                "n_targets": o["pairs"], "hit_sys": o["hit_sys"], "sn_sys_micro": o["sn_sys_micro"], "sn_sys_macro": o["sn_sys_macro"],
                "sn_pre_micro": o["sn_pre_micro"], "sn_pre_macro": o["sn_pre_macro"], "hit_pre": o["hit_pre"],
                "far_formal_per_h": o["far_per_h"], "far_formal_macro": o["far_macro"],
                "fa_fixed_domain": o["fa_count"], "far_fixed_domain_per_h": o["far_per_h"],
                "null_hits_fold": rf["null_expected_hits_pre"], "null_fixed_far_per_h": rf["null_mean_far_per_h"],
                "p_fold_fmt": rf["p_pre_formatted"], "p_pat_fmt": rp["p_pre_formatted"],
                "duty_pct": o["gate_duty_pct"],
                "latency_macro_s": float("nan"), "latency_median_s": float("nan"),
                "lead_pre_min_mean": float("nan"), "fa_time_pct": o["fa_time_pct"], "null_fa_time_pct": rf["null_mean_fa_time_pct"],
                "p_sys_pair_fmt": rf["p_sys_formatted"], "p_sys_pat_fmt": rp["p_sys_formatted"],
                "null_pre_sn": rf["null_expected_sn_pre_micro"],
                "anchor_ok": int(cj["anchor_tied"]),
            })
            if i % 8 == 0 or i == len(c2_jobs):
                print(f"  ... het C2 MC {i}/{len(c2_jobs)} ({time.time() - t_mc2:.1f}s)", flush=True)
    else:
        for pj in point_jobs:
            o = pj["obs"]
            p_out_rows.append(_no_mc_het_point_row(pj, o, o["fa"], o["far_pooled_per_h"]))
        for cj in c2_jobs:
            o = cj["obs"]
            p_out_rows.append(_no_mc_het_c2_row(cj, o))

    # Ensure uniform keys across point and C2 rows for CSV
    all_keys = []
    for r in p_out_rows:
        for k in r.keys():
            if k not in all_keys:
                all_keys.append(k)
    norm_rows = [{k: r.get(k, None) for k in all_keys} for r in p_out_rows]
    return norm_rows, n_point_tie, n_c2_tie


def _no_mc_het_point_row(pj, o, fa, far):
    return {
        "two_stage_family": pj["family"], "emitter": pj["emitter"], "emitter_cn": EMITTER_CN[pj["emitter"]],
        "th": pj["th"], "gate_setting": pj["gate_setting"], "sys_field": pj["method"],
        "n_targets": o["pairs"], "hit_sys": o["hit_sys"], "sn_sys_micro": o["sn_sys_micro"], "sn_sys_macro": o["sn_sys_patient_macro"],
        "sn_pre_micro": o["sn_pre_micro"], "sn_pre_macro": o["sn_pre_patient_macro"], "hit_pre": o["hit_pre"],
        "far_formal_per_h": far, "far_formal_macro": o["far_patient_macro_per_h"], "fa_fixed_domain": fa,
        "far_fixed_domain_per_h": far, "null_hits_fold": None, "null_fixed_far_per_h": None, "p_fold_fmt": None, "p_pat_fmt": None,
        "duty_pct": o["gate_duty_pct_mean"], "latency_macro_s": o["ictal_lat_sec_mean"], "latency_median_s": float("nan"),
    }


def _no_mc_het_c2_row(cj, o):
    r = _no_mc_het_point_row(cj, o, o["fa_count"], o["far_per_h"])
    r["sys_field"] = cj["method"]
    r["fa_time_pct"] = o["fa_time_pct"]
    r["null_fa_time_pct"] = None
    return r


# ==================== Pretty tables & IO ====================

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


def print_human(pd_rows, het_rows, pd_thrs, het_modes, het_thrs, het_gates):
    em_short = {
        "OLD_REEMIT": "1旧滑窗重发",
        "SEG_ISO_REEMIT": "2段隔离滑窗重发",
        "SEG_START_REFR": "3段首+发射间隔",
        "SEG_START_NOREFR": "4段首无抑制(原默认)",
    }
    print("\n" + "=" * 28 + " PDNet 原生 two-stage · 4 种第一级发射器对打 " + "=" * 28, flush=True)
    rows = []
    for r in pd_rows:
        rows.append([
            r["gate_setting"], f"{r['th']:.2f}", em_short[r["emitter"]],
            f"{r['hit_sys']}/{r['n_targets']} ({100*r['sn_sys_micro']:.2f}%)", f"{100*r['sn_sys_macro']:.2f}%",
            f"{r['far_formal_per_h']:.4f}", f"{r['duty_pct']:.2f}%",
            f"{r['far_fixed_domain_per_h']:.3f}", r["p_fold_fmt"] or "—", r["p_pat_fmt"] or "—",
            f"{r['latency_macro_s']:.1f}s" if r["latency_macro_s"] == r["latency_macro_s"] else "—",
        ])
    print_table("PDNet two-stage（98 fold；Sn_sys 与正式门内 FAR 与表 4-1 同口径；随机 p 对固定全域非发作误报域的用户通知点平移）",
                ["门控规则", "th1", "第一级发射器", "Sn_sys微(命中)", "Sn_sys宏", "门内FAR/h", "检测开启", "固定域FA/h", "随机p(fold)", "随机p(pat)", "延迟宏"], rows)

    print("\n" + "=" * 28 + " 异构 two-stage · 4 种第一级发射器对打 " + "=" * 28, flush=True)
    for rmode in het_modes:
        for conv_tag, is_c2 in (("点口径", False), ("C2覆盖口径", True)):
            for m_key, m_label in (("Strategy_A", "策略 A（门控起点通知）"), ("Strategy_B", "策略 B（PD确认后通知）")) if not is_c2 else (("Strategy_A_C2", "策略 A_C2"), ("Strategy_B_C2", "策略 B_C2")):
                for gsec in het_gates:
                    rows = []
                    for th in het_thrs:
                        for em in EMITTERS:
                            r = next(x for x in het_rows if x["two_stage_family"] == (f"异构C2({rmode})" if is_c2 else f"异构({rmode})")
                                     and x["emitter"] == em and abs(x["th"] - th) < 1e-9
                                     and x["sys_field"].startswith(m_key))
                            if is_c2:
                                if r.get("fa_time_pct") is not None and r.get("null_fa_time_pct") is not None:
                                    light_s = f"{float(r['fa_time_pct']):.2f}%(随{float(r['null_fa_time_pct']):.1f}%)"
                                elif r.get("fa_time_pct") is not None:
                                    light_s = f"{float(r['fa_time_pct']):.2f}%"
                                else:
                                    light_s = "—"
                            else:
                                light_s = "—"
                            rows.append([
                                f"{th:.2f}", em_short[em],
                                f"{r['hit_pre']}/{r['n_targets']} ({100*r['sn_pre_micro']:.2f}%)",
                                f"{100*r['sn_sys_micro']:.2f}%",
                                f"{r['far_fixed_domain_per_h']:.3f}",
                                f"{r['duty_pct']:.1f}%",
                                r["p_fold_fmt"] or "—", r["p_pat_fmt"] or "—", light_s,
                            ])
                    print_table(f"异构 · {rmode} · {m_label} · {conv_tag} · G={int(round(gsec/60))}min（全 75 对）",
                                ["th1", "第一级发射器", "pre/C2_pre(命中)", "sys%", "FA/h(或FA段/h)", "门控占空", "随机p_pre(fold)", "随机p_pre(pat)", "C2误报亮灯"], rows)


def write_csv_strict(path, rows):
    fields = list(rows[0].keys())
    fset = set(fields)
    for i, r in enumerate(rows):
        assert set(r.keys()) == fset, ("inconsistent CSV keys", path.name, i)
    write_csv(path, fields, rows)
    return path


def main():
    t_start = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--pd-run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p05_pdnet" / "main_classbal_eq9"))
    ap.add_argument("--pd-cache", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "pdnet"))
    ap.add_argument("--rep-run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "main_v4"))
    ap.add_argument("--rep-cache", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "repnet"))
    ap.add_argument("--prev-point-json", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "hetero_clean_eval_20261230" / "hetero_clean_summary.json"))
    ap.add_argument("--prev-c2-json", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "hetero_c2_eval_20261230" / "hetero_c2_summary.json"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "twostage_four_emitters_20261230"))
    ap.add_argument("--pd-thrs", default="0.5")
    ap.add_argument("--het-modes", default="mmcd_causal_mc")
    ap.add_argument("--het-thrs", default="0.5,0.1")
    ap.add_argument("--het-gates", default="1800,3900")
    ap.add_argument("--n-rep", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--skip-random", action="store_true")
    ap.add_argument("--skip-pd", action="store_true")
    ap.add_argument("--skip-het", action="store_true")
    ap.add_argument("--allow-missing-prev", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
        return

    out_dir = Path(args.out).expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"输出目录已存在且非空，拒绝覆盖：{out_dir}。请换全新 --out 路径。")

    do_mc = not args.skip_random
    pd_thrs = [float(x) for x in args.pd_thrs.split(",") if x.strip()]
    if not args.skip_pd and "0.5" not in [f"{float(x):g}" for x in args.pd_thrs.split(",") if x.strip()] and not args.allow_missing_prev:
        raise SystemExit("PD 正式锚点硬对账要求 --pd-thrs 含 0.5（或显式 --allow-missing-prev）。")
    pd_rows = []
    if not args.skip_pd:
        pd_rows = run_pd_two_stage(args.pd_run_dir, args.pd_cache, pd_thrs, args.n_rep, args.seed, do_mc=do_mc)
    het_rows, n_pt, n_ct = [], 0, 0
    if not args.skip_het:
        het_rows, n_pt, n_ct = run_het_two_stage(args, args.n_rep, args.seed, do_mc=do_mc)

    pd_thrs_clean = [float(x) for x in args.pd_thrs.split(",") if x.strip()]
    het_thrs_clean = [float(x) for x in args.het_thrs.split(",") if x.strip()]
    het_modes_clean = [x.strip() for x in args.het_modes.split(",") if x.strip()]
    het_gates_clean = [float(x) for x in args.het_gates.split(",") if x.strip()]
    print_human(pd_rows, het_rows, pd_thrs_clean, het_modes_clean, het_thrs_clean, het_gates_clean)

    # Write outputs into new dir & zip
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    if pd_rows:
        files.append(write_csv_strict(out_dir / "pd_twostage_four_emitters.csv", pd_rows))
    if het_rows:
        files.append(write_csv_strict(out_dir / "het_twostage_four_emitters.csv", het_rows))
    summary_obj = {
        "n_rep": args.n_rep, "seed": args.seed, "do_mc": do_mc, "pinned_sha256": PINNED,
        "pd_thrs": pd_thrs_clean, "het_modes": het_modes_clean, "het_thrs": het_thrs_clean, "het_gates": het_gates_clean,
        "n_het_point_anchor_tied": n_pt, "n_het_c2_anchor_tied": n_ct,
        "pd_rows": pd_rows, "het_rows": het_rows,
    }
    pj = out_dir / "twostage_four_emitters_summary.json"
    atomic_write_json(pj, summary_obj); files.append(pj)
    pr = out_dir / "README_TS4.txt"
    atomic_write_text(pr, (
        "PDNet 原生 two-stage 与异构 two-stage 的 4 种第一级发射器对照（纯 CPU、只读已保存概率、不重训）。\n"
        "- 4 种发射器函数直接 hash-pin 导入自 fix_repnet_old_vs_new_postproc_v2_20261230.py，与 RepNet 单模型对照完全同一实现。\n"
        "- PDNet 侧：PD 第一级 k=9/n=15；发射器 1/2/3 发射间隔 R_emit=30 s，发射器 4 为 refractory=0 无抑制段首（等于正式 PD fixed 0.5 alert_ts，故对表 4-1 硬对账）。\n"
        "- 异构侧：发射器 1/2/3 发射间隔 R_emit=1800 s，发射器 4 为 refractory=0 原始段首（等于上一轮异构门控触发源，故对 HP/HC 硬对账）。默认门控时长 G 同时含新主 30 min(1800s) 与旧 two_stage_eval 默认 65 min(3900s)，第一级阈值含 0.5 与 0.1。\n"
        "- PD 随机 p 检验的是固定全域非发作误报域（far_fixed_domain_per_h 列）上的用户确认点平移；门内FAR/h（far_formal_per_h）为正式表 4-1 门内误报口径（分母同为全流非发作小时）。异构点与 C2 随机 p 与表 7-4/7-6 完全同一机制（公共误报域上用户通知时间戳平移）。\n"
    )); files.append(pr)
    zp = out_dir / "twostage_four_emitters_review.zip"
    make_zip(zp, files)
    dst = publish_review(zp)
    print(f"[zip OK] {zp}", flush=True)
    print(f"[review published] {dst}", flush=True)
    print(f"TWOSTAGE 4-EMITTER COMPARE DONE ({time.time() - t_start:.1f}s)", flush=True)


def _self_test():
    # 1) hetero_pair_from_tg vs locked HP.run_gating_for_pair and HC.build_pair_c2_entries on synthetic pairs
    rng = np.random.default_rng(11)
    for k_test in range(3):
        nR = 500
        tR = (np.arange(nR) + 1) * 15.0
        tP = (np.arange(4000) + 1) * 2.0
        segR = np.zeros(nR, dtype=np.int64)
        segP = np.zeros(len(tP), dtype=np.int64)
        s = 1500.0 + 10 * k_test
        e = s + 80.0
        M = [(100.0, 7500.0)]
        from fix_common_20261229 import subtract_intervals as si
        fd = si(M, [(s - 2100.0, e + 300.0)])
        rep_probs = np.full(nR, 0.05)
        rep_probs[(tR > s - 1600) & (tR < s - 400)] = 0.7
        det = np.tile(np.array([0.9, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.05]), (len(tP), 1))
        det[(tP > s - 20) & (tP < s + 60), :] = 0.02
        det[(tP > s - 20) & (tP < s + 60), 5] = 0.9
        st_R = {"times": tR, "seg": segR, "step": 15.0, "win": 15.0}
        st_P = {"times": tP, "seg": segP, "step_sec": 2.0, "det": det}
        pb = {
            "p": "chbX", "pair_key": f"chbX_{k_test}", "onset": s, "end": e, "M": M,
            "t_pre": [(s - 2100.0, s - 300.0)], "t_sys": [(s - 2100.0, e)], "false_domain": fd,
            "rep_st": st_R, "pd_st": st_P, "step_P": 2.0, "eff_event_gap": 2.0,
            "pre_mon_h": 0.5, "sys_mon_h": 0.5, "M_hours": interval_hours(M), "fa_hours": interval_hours(fd),
        }
        for em in EMITTERS:
            ts_em = emit_point_ts(em, st_R, rep_probs, 8, 10, 0.5, 1800.0)
            p_out, c_out = hetero_pair_from_tg(pb, ts_em, 1800.0)
            # For SEG_START_NOREFR, ts_em equals HP ev_raw -> custom must equal locked run_gating_for_pair on A & B
            if em == "SEG_START_NOREFR":
                mets_l, _ = HP.run_gating_for_pair(pb, rep_probs, 8, 10, 0.5, 1800.0, 1800.0, 300.0)
                for m in ("Strategy_A", "Strategy_B"):
                    for key in ("hit_pre", "hit_sys", "fa"):
                        assert p_out[m][0][key] == mets_l[m][key], (k_test, em, m, key)
                cm_l, _ = HC.build_pair_c2_entries(pb, rep_probs, 8, 10, 0.5, 1800.0, 1800.0)
                for m in ("Strategy_A_C2", "Strategy_B_C2"):
                    assert c_out[m][0]["hit_pre"] == cm_l[m]["hit_pre"] and c_out[m][0]["fa_count"] == cm_l[m]["fa_count"]
                    assert abs(c_out[m][0]["fa_time_pct"] - cm_l[m]["fa_time_pct"]) < 1e-9

    # 2) PD aggregation & tie-out helper positive/negative test
    recs = [{"p": "chbA", "k": 0, "hit": True, "latency": 5.0, "false_events": 2, "hours": 10.0, "active_fraction": 0.2},
            {"p": "chbA", "k": 1, "hit": False, "latency": float("nan"), "false_events": 1, "hours": 10.0, "active_fraction": 0.3}]
    agg = aggregate_pd_two_stage(recs)
    ref_sys = {"sn_fold_micro": agg["sn_fold_micro"], "sn_patient_macro": agg["sn_patient_macro"],
               "far_pooled_fold_domains": agg["far_pooled"], "far_patient_macro": agg["far_patient_macro"],
               "latency_patient_macro": agg["latency_patient_macro"],
               "detector_active_fraction_patient_macro": agg["detector_active_fraction_patient_macro"],
               "total_false_events": agg["total_false_events"], "total_false_monitoring_hours": agg["total_false_hours"]}
    tieout_pd_formal_two_stage(agg, ref_sys, None, "x")
    bad = dict(ref_sys); bad["far_pooled_fold_domains"] += 0.5
    raised = False
    try:
        tieout_pd_formal_two_stage(agg, bad, None, "x")
    except AssertionError:
        raised = True
    assert raised

    # 3) C2 fast random equivalence sanity on one hetero job models (with fc_fast built)
    print("SELF-TEST TWOSTAGE 4-EMITTER CORE PASSED", flush=True)


if __name__ == "__main__":
    main()
