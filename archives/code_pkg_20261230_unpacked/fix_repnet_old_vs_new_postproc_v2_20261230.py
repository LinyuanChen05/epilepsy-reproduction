#!/usr/bin/env python
"""决定性新旧后处理对照：同一批 RepNet R1 main_v4 已保存概率、同一评分器，只换报警发射器。

NEW standalone script; read-only on formal outputs, caches, previous rescore results.
Reuses hash-pinned locked rescore module functions directly (never reimplements scoring or circles):
  fix_common_20261229.py                         SHA 3598b99e...
  fix_repnet_v4_rescore_conventions_20261230.py   SHA 36aaf0db...

Four point emitters:
  OLD_REEMIT       : legacy exact sliding queue (no segment/time-gap check) + periodic re-emission
                     every refractory sec while k-of-n stays true (repnet_strict_causal.postprocess).
  SEG_ISO_REEMIT   : contiguous-segment-isolated sliding queue (queue resets per segment, global
                     refractory emission clock) + periodic re-emission every refractory sec.
  SEG_START_REFR   : new official kofn_alert_events one timestamp per run + refractory spacing.
  SEG_START_NOREFR : new official kofn_alert_events(refractory=0) run-start timestamps (one per run).

All point emitters are scored under THREE locked point conventions via locked _score_point_conv:
  C0  (target P_old [-30m,-5m], domain d_old, clean FA fa_iv),
  C1  (target P_lab [-35m,-5m], domain d_lab, clean FA fa_iv),
  S2B (target T_attr_mon unique attribution, full stream domain, non-exempt FA fd_s2b 739.04h).
Plus C2 envelope-coverage reference via locked _score_C2.

Anchor hard tie-outs BEFORE main sweep randomization:
  - All point & interval circle models across ALL jobs pass locked verify BEFORE any MC draw.
  - At th=0.5, SEG_START_REFR reproduces locked C0 (39/100) & C1 (52/100) AND C2 (79/100) observed and
    random null/p bit-exactly (same random_seed from rescore JSON); SEG_START_NOREFR reproduces locked
    S2B (53/100, FA 771, 739.04h, state_time 30.82%) observed & random.
  - At th=0.1 (when in --thrs), observed C0/C1/S2B/C2 match rescore threshold_scan entries.
  - Additionally compares on COMMON_82_INTERVALS (the 82 exact [onset,end] targets shared between
    legacy within-file <30min merge and new global <15min merge; purely interval-defined, outcome-blind).
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import hashlib
import json
import math
import sys
import time
import unicodedata
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

PINNED = {
    "fix_common_20261229.py": "3598b99eeb740f69590a0a1f6a48e240a3ce8d8af56379dd3c7f606e004aeb2c",
    "fix_repnet_v4_rescore_conventions_20261230.py": "36aaf0db9a2ee4034da7421245211506fa4a4d1c79f7b89be465812d11aea6bf",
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
    kofn_alert_events, contiguous_segment_ids, time_in_intervals, merge_intervals,
    intersect_intervals, subtract_intervals, interval_hours, apply_mmcd,
    atomic_write_json, atomic_write_text, write_csv, make_zip, publish_review,
    isolated_review_env,
)
import fix_repnet_v4_rescore_conventions_20261230 as R

assert Path(R.__file__).resolve() == (HERE / "fix_repnet_v4_rescore_conventions_20261230.py").resolve()

COMMON_82_JSON = r'''[[2584374013.0,2584374048.0],[2584432248.0,2584432318.0],[2584478510.0,2584478575.0],[2584500820.0,2584500878.0],[2584508841.0,2584508917.0],[2584540203.0,2584540292.0],[2584889098.0,2584889152.0],[2644826639.0,2644826752.0],[2644833210.0,2644833230.0],[2644837989.0,2644838036.0],[2644845836.0,2644845907.0],[2681664070.0,2681664128.0],[2681681876.0,2681681950.0],[2681726892.0,2681726964.0],[2701599641.0,2701599697.0],[2701604587.0,2701604637.0],[2701614178.0,2701614259.0],[2701618335.0,2701618347.0],[2781856142.0,2781856186.0],[2781862233.0,2781862303.0],[2781930012.0,2781930464.0],[2781984465.0,2781984485.0],[2781986443.0,2781986461.0],[2781997302.0,2781997319.0],[2814820102.0,2814820217.0],[2814846021.0,2814846131.0],[2814858072.0,2814858168.0],[2814861813.0,2814861933.0],[2814879745.0,2814879862.0],[2916008330.0,2916008339.0],[2916010767.0,2916010776.0],[2916022322.0,2916022336.0],[2916028896.0,2916028902.0],[3015001540.0,3015001630.0],[3015005890.0,3015006005.0],[3015219138.0,3015219226.0],[3021455607.0,3021455778.0],[3021466610.0,3021466800.0],[3021485209.0,3021485343.0],[3021491853.0,3021492013.0],[3021520379.0,3021520643.0],[3051566074.0,3051566152.0],[3051590436.0,3051590513.0],[3051605130.0,3051605211.0],[3194183286.0,3194183300.0],[3194194032.0,3194194046.0],[3194211993.0,3194212034.0],[3194235035.0,3194235055.0],[3194236442.0,3194236464.0],[3194270698.0,3194270714.0],[3200226333.0,3200226397.0],[3200245888.0,3200245967.0],[3200252133.0,3200252204.0],[3200392985.0,3200393047.0],[3216859107.0,3216859136.0],[3216868198.0,3216868236.0],[3216875666.0,3216875701.0],[3217054100.0,3217054139.0],[3274684519.0,3274684587.0],[3274690230.0,3274690285.0],[3274766322.0,3274766390.0],[3274851220.0,3274851266.0],[3299736836.0,3299736918.0],[3299744395.0,3299744476.0],[3299755614.0,3299755623.0],[3334656578.0,3334656630.0],[3334660550.0,3334660615.0],[3334663859.0,3334663928.0],[3334669196.0,3334669248.0],[3334875865.0,3334875912.0],[3334880082.0,3334880146.0],[3334886430.0,3334886483.0],[3371898780.0,3371898820.0],[3371900859.0,3371900886.0],[3371940816.0,3371940856.0],[3371943706.0,3371943757.0],[3371951626.0,3371951716.0],[3371960353.0,3371960446.0],[3371979924.0,3371980025.0],[3441131542.0,3441131564.0],[3441170006.0,3441170038.0],[3441194013.0,3441194765.0]]'''
COMMON_82_INTERVALS = [tuple(map(float, x)) for x in json.loads(COMMON_82_JSON)]
assert len(COMMON_82_INTERVALS) == 82 and len(set(COMMON_82_INTERVALS)) == 82

EMITTERS = ("OLD_REEMIT", "SEG_ISO_REEMIT", "SEG_START_REFR", "SEG_START_NOREFR")
EMITTER_CN = {
    "OLD_REEMIT": "旧版原样发射器（滑窗队列不跨段隔离+每30min重发）",
    "SEG_ISO_REEMIT": "分段隔离滑窗队列+每30min重发（全局不应期时钟）",
    "SEG_START_REFR": "新版段首单发+30min发射间隔（kofn_alert_events）",
    "SEG_START_NOREFR": "新版段首单发+无发射间隔（refractory=0）",
}
POINT_CONVS = ("C0", "C1", "S2B")
CONV_CN = {
    "C0": "C0时间戳落点[-30m,-5m]+干净间期FA",
    "C1": "C1时间戳落点[-35m,-5m]+干净间期FA",
    "S2B": "S2B起报时刻T_attr+非豁免全域FA",
}


# ---------------- Four point emitters ----------------

def emit_point_ts(emitter, st, probs, k, n, thr, refr):
    times = st["times"]
    probs = np.asarray(probs, dtype=np.float64)
    k, n = int(k), int(n)
    if emitter == "OLD_REEMIT":
        # Exact replica of repnet_strict_causal.py lines 472-482 and sweep_repnet.py lines 13-23
        q = deque(maxlen=n)
        out = []
        last = -1e18
        for t, p in zip(times.tolist(), probs.tolist()):
            q.append(bool(p >= thr))
            if len(q) == n and sum(q) >= k and t - last >= refr:
                out.append(float(t))
                last = float(t)
        return np.asarray(out, dtype=np.float64)

    if emitter == "SEG_ISO_REEMIT":
        # Per-segment fresh vote queue, global refractory emission clock
        seg = contiguous_segment_ids(times, st["seg"], expected_dt=st["step"])
        out = []
        last = -1e18
        for s_id in np.unique(seg):
            idx = np.flatnonzero(seg == s_id)
            q = deque(maxlen=n)
            for i in idx.tolist():
                t = float(times[i])
                q.append(bool(probs[i] >= thr))
                if len(q) == n and sum(q) >= k and t - last >= refr:
                    out.append(t)
                    last = t
        return np.asarray(out, dtype=np.float64)

    if emitter == "SEG_START_REFR":
        ev = kofn_alert_events(times, probs, k, n, thr, refractory=refr,
                               seg_ids=st["seg"], expected_dt=st["step"], merge_inactive_windows=0)
        return np.asarray([float(e["t"]) for e in ev], dtype=np.float64)

    if emitter == "SEG_START_NOREFR":
        ev = kofn_alert_events(times, probs, k, n, thr, refractory=0.0,
                               seg_ids=st["seg"], expected_dt=st["step"], merge_inactive_windows=0)
        return np.asarray([float(e["t"]) for e in ev], dtype=np.float64)

    raise ValueError(emitter)


def fold_diag_against_segments(emitter, ts, cond_iv, issue_ts, target_iv, domain_iv, false_domain):
    """Three-way mutually exclusive fold-level decomposition of hits (sum == hit):
      f1 hit_segstart_in_fold           : at least one target hit timestamp belongs to a segment whose issue time is in target;
      f2 hit_only_reemit_or_tail_fold   : else at least one target hit timestamp lies inside a canonical segment envelope whose
                                         issue time is outside target (periodic re-emission / tail timestamp);
      f3 hit_only_cross_seg_splice_fold : else all target hit timestamps lie outside ALL canonical segment envelopes
                                         (possible only for OLD_REEMIT whose queue splices across segments).
    Also reports exact timestamp counts in each of the 3 classes.
    """
    ts = np.asarray(ts, dtype=np.float64)
    hit, n_fa, ts_hit, n_dom, n_out = R._point_direct_from_ts(ts, domain_iv, target_iv, false_domain)
    assert len(cond_iv) == len(issue_ts)
    for iu, (a, b) in enumerate(cond_iv):
        assert float(a) - 1e-6 <= float(issue_ts[iu]) <= float(b) + 1e-6

    n_hit_ts = int(len(ts_hit))
    n_ts_segstart_in = 0
    n_ts_reemit_tail = 0
    n_ts_cross_seg = 0
    for t in ts_hit:
        cov_idx = [iu for iu, (a, b) in enumerate(cond_iv) if float(a) - 1e-6 <= float(t) <= float(b) + 1e-6]
        assert len(cov_idx) <= 1, ("canonical envelopes overlap at hit ts", float(t), cov_idx)
        if len(cov_idx) == 1:
            it = float(issue_ts[cov_idx[0]])
            if bool(R._official_target_mask(np.array([it]), target_iv)[0]):
                n_ts_segstart_in += 1
            else:
                n_ts_reemit_tail += 1
        else:
            assert emitter == "OLD_REEMIT", ("cross-segment timestamp outside canonical envelopes emitted by non-OLD emitter", emitter, float(t))
            n_ts_cross_seg += 1
    assert n_ts_segstart_in + n_ts_reemit_tail + n_ts_cross_seg == n_hit_ts

    f1 = int(n_ts_segstart_in > 0)
    f2 = int(f1 == 0 and n_ts_reemit_tail > 0)
    f3 = int(f1 == 0 and f2 == 0 and n_ts_cross_seg > 0)
    assert f1 + f2 + f3 == int(hit)
    if emitter in ("SEG_START_REFR", "SEG_START_NOREFR"):
        assert f2 == 0 and f3 == 0 and n_ts_cross_seg == 0
    if emitter == "SEG_ISO_REEMIT":
        assert f3 == 0 and n_ts_cross_seg == 0

    return {
        "hit_direct": int(hit), "fa_direct": int(n_fa),
        "ts_total": int(len(ts)), "ts_in_domain": int(n_dom), "ts_out_of_domain": int(n_out),
        "target_hit_ts_count": n_hit_ts, "target_hit_ts_segstart_in": int(n_ts_segstart_in),
        "target_hit_ts_reemit_tail": int(n_ts_reemit_tail), "target_hit_ts_cross_seg": int(n_ts_cross_seg),
        "hit_segstart_in_fold": f1, "hit_only_reemit_or_tail_fold": f2, "hit_only_cross_seg_splice_fold": f3,
    }


# ---------------- Pre-verification and anchor tie-out ----------------

def preverify_all(point_jobs, c2_jobs):
    t0 = time.time()
    print(f"[pre-verify] Point circle models across {len(point_jobs)} jobs ...", flush=True)
    for i, pj in enumerate(point_jobs, 1):
        R._verify_point_models(pj["models"])
        if i % 12 == 0 or i == len(point_jobs):
            print(f"  ... point pre-verify {i}/{len(point_jobs)} ({time.time() - t0:.1f}s)", flush=True)
    print(f"[pre-verify] Interval C2 circle models across {len(c2_jobs)} jobs ...", flush=True)
    for cj in c2_jobs:
        R._verify_interval_models(cj["models"])
    print(f"[pre-verify ALL OK] all {sum(len(pj['models']) for pj in point_jobs)} point models and {sum(len(cj['models']) for cj in c2_jobs)} C2 models verified BEFORE first Monte Carlo ({time.time() - t0:.1f}s)", flush=True)


def tieout_obs_to_ref(obs, ref_obs, tag):
    for k in ("hits", "fa_count", "folds"):
        if k in ref_obs:
            assert int(obs[k]) == int(ref_obs[k]), ("tie-out int mismatch", tag, k, obs.get(k), ref_obs[k])
    for k in ("sn_fold_micro", "fa_hours", "far_pooled_per_h", "sn_patient_macro"):
        if k in ref_obs:
            assert abs(float(obs[k]) - float(ref_obs[k])) < 1e-12, ("tie-out float mismatch", tag, k, obs[k], ref_obs[k])


def tieout_random_to_ref(scopes, ref_scopes, tag):
    for sc in ("fold", "patient"):
        for k in ("p_upper_better_than_random", "null_expected_hits", "obs_hits", "obs_fa", "null_mean_fa"):
            assert abs(float(scopes[sc][k]) - float(ref_scopes[sc][k])) < 1e-9, (
                "random tie-out mismatch", tag, sc, k, scopes[sc][k], ref_scopes[sc][k])


def run_anchor_tieouts(point_jobs, c2_jobs, prev_rescore, n_rep):
    assert prev_rescore is not None, "rescore_conventions_summary.json is required for formal anchor tie-out"
    anchors = prev_rescore["anchors"]
    jobs_ref = {(j["conv"], j["mname"]): j for j in prev_rescore["jobs"]
                if j["thr_kind"] == "fixed" and abs(float(j["thr_mean"]) - 0.5) < 1e-9 and j["mname"] == "mmcd_causal_mc"}
    assert set(jobs_ref.keys()) == {(c, "mmcd_causal_mc") for c in ("C0", "C1", "C2", "S2A", "S2B")}

    # 1) SEG_START_REFR at th=0.5 reproduces C0 and C1 obs + random with locked random_seed
    point_anchor_info = []
    for conv, exp_hits in (("C0", int(anchors["C0_hits"])), ("C1", int(anchors["C1_hits"]))):
        pj = next(p for p in point_jobs if p["emitter"] == "SEG_START_REFR" and p["mname"] == "mmcd_causal_mc"
                  and abs(p["thr"] - 0.5) < 1e-9 and p["conv"] == conv)
        obs = pj["obs_full"]
        assert obs["hits"] == exp_hits, (conv, obs["hits"], exp_hits)
        ref = jobs_ref[(conv, "mmcd_causal_mc")]
        tieout_obs_to_ref(obs, ref["obs"], f"C0/C1 {conv} 0.5")
        assert obs["emitted_total_sum"] == ref["obs"]["emitted_total_sum"]
        if n_rep == int(ref["random_n_rep"]):
            sc, _ = R._make_point_random(pj["models"], int(ref["random_n_rep"]), int(ref["random_seed"]))
            tieout_random_to_ref(sc, ref["random"], f"{conv} 0.5")
            pj["anchor_rand"] = sc
            point_anchor_info.append(f"{conv}: {obs['hits']}/100 (FA {obs['fa_count']}) obs+rand exact")
        else:
            point_anchor_info.append(f"{conv}: {obs['hits']}/100 obs exact")

    # 2) C2 anchor (th=0.5) from locked C2 reference
    c2_a = next(c for c in c2_jobs if c["mname"] == "mmcd_causal_mc" and abs(c["thr"] - 0.5) < 1e-9)
    ref_c2 = jobs_ref[("C2", "mmcd_causal_mc")]
    assert c2_a["obs_full"]["hits"] == int(anchors["C2_hits"])
    tieout_obs_to_ref(c2_a["obs_full"], ref_c2["obs"], "C2 0.5")
    c2_anchor_info = ""
    if n_rep == int(ref_c2["random_n_rep"]):
        sc_c2, _ = R._make_interval_random(c2_a["models"], int(ref_c2["random_n_rep"]), int(ref_c2["random_seed"]))
        tieout_random_to_ref(sc_c2, ref_c2["random"], "C2 0.5")
        c2_a["anchor_rand"] = sc_c2
        c2_anchor_info = f"; C2: {c2_a['obs_full']['hits']}/100 (FA段 {c2_a['obs_full']['fa_count']}) obs+rand exact"
    else:
        c2_anchor_info = f"; C2: {c2_a['obs_full']['hits']}/100 obs exact"

    # 3) S2B anchor: locked S2B uses issue_ts (refr=0 run starts) -> matches SEG_START_NOREFR
    s2b_pj = next(p for p in point_jobs if p["emitter"] == "SEG_START_NOREFR" and p["mname"] == "mmcd_causal_mc"
                  and abs(p["thr"] - 0.5) < 1e-9 and p["conv"] == "S2B")
    ref_s2b = jobs_ref[("S2B", "mmcd_causal_mc")]
    tieout_obs_to_ref(s2b_pj["obs_full"], ref_s2b["obs"], "S2B 0.5")
    s2b_anchor_info = ""
    if n_rep == int(ref_s2b["random_n_rep"]):
        sc_s2b, _ = R._make_point_random(s2b_pj["models"], int(ref_s2b["random_n_rep"]), int(ref_s2b["random_seed"]))
        tieout_random_to_ref(sc_s2b, ref_s2b["random"], "S2B 0.5")
        s2b_pj["anchor_rand"] = sc_s2b
        s2b_anchor_info = f"; S2B: {s2b_pj['obs_full']['hits']}/100, FA={s2b_pj['obs_full']['fa_count']} ({s2b_pj['obs_full']['fa_hours']:.2f}h), 亮灯 {s2b_pj['obs_full']['state_time_pct_pooled']:.2f}% obs+rand exact"
    else:
        s2b_anchor_info = f"; S2B: {s2b_pj['obs_full']['hits']}/100 obs exact"

    # 4) th=0.1 threshold_scan observed tie-outs (if 0.1 in scan)
    scan_tie_msgs = []
    for mname in ("mmcd_causal_mc",):
        for conv, em_name in (("C0", "SEG_START_REFR"), ("C1", "SEG_START_REFR"), ("S2B", "SEG_START_NOREFR")):
            cand = [p for p in point_jobs if p["emitter"] == em_name and p["mname"] == mname
                    and abs(p["thr"] - 0.1) < 1e-9 and p["conv"] == conv]
            if cand:
                ref_rows = [r for r in prev_rescore["threshold_scan"] if r["conv"] == conv and abs(float(r["threshold"]) - 0.1) < 1e-9]
                assert len(ref_rows) == 1
                tieout_obs_to_ref(cand[0]["obs_full"], ref_rows[0], f"{conv} 0.1 scan")
                assert cand[0]["obs_full"]["emitted_total_sum"] == ref_rows[0]["emitted_total_sum"]
                scan_tie_msgs.append(f"{conv}@0.1={cand[0]['obs_full']['hits']}/100")
    cand_c2_01 = [c for c in c2_jobs if c["mname"] == "mmcd_causal_mc" and abs(c["thr"] - 0.1) < 1e-9]
    if cand_c2_01:
        ref_rows = [r for r in prev_rescore["threshold_scan"] if r["conv"] == "C2" and abs(float(r["threshold"]) - 0.1) < 1e-9]
        assert len(ref_rows) == 1
        tieout_obs_to_ref(cand_c2_01[0]["obs_full"], ref_rows[0], "C2 0.1 scan")
        scan_tie_msgs.append(f"C2@0.1={cand_c2_01[0]['obs_full']['hits']}/100")

    msg = " | ".join(point_anchor_info) + c2_anchor_info + s2b_anchor_info + (" | scan0.1: " + ", ".join(scan_tie_msgs) if scan_tie_msgs else "")
    print(f"[ANCHOR TIE-OUT ALL OK] {msg}", flush=True)
    return msg


# ---------------- Common-82 target subset mask ----------------

def compute_common82_mask(contexts):
    matched_fold_indices = set()
    matched_intervals = 0
    flags = [False] * len(contexts)
    for a, b in COMMON_82_INTERVALS:
        hits = [i for i, c in enumerate(contexts)
                if abs(float(c["st"]["onset"]) - float(a)) < 1e-3 and abs(float(c["st"]["end"]) - float(b)) < 1e-3]
        assert len(hits) == 1, ("common82 interval must match exactly 1 fold", a, b, hits)
        i = hits[0]
        assert i not in matched_fold_indices, "duplicate fold matched by two common82 intervals"
        matched_fold_indices.add(i)
        matched_intervals += 1
        flags[i] = True
    assert matched_intervals == 82 and sum(flags) == 82, (matched_intervals, sum(flags))
    return flags


# ---------------- Core orchestration ----------------

def core_compare(contexts, modes, thrs, mmcd_d, n_rep, seed, prev_rescore, do_mc=True, common82_mask=None):
    t0 = time.time()
    k_p = int(contexts[0]["k_pred"])
    n_p = int(contexts[0]["n_pred"])
    refr_r = float(contexts[0]["refractory"])
    mmcd_d = int(mmcd_d)

    if common82_mask is None:
        common82_mask = compute_common82_mask(contexts)
    n82 = int(sum(common82_mask))
    assert n82 == sum(common82_mask)

    # Build probability arrays using exact locked formula from rescore run_pipeline
    probs_arr = {}
    for mname in modes:
        if mname == "mmcd_causal_mc":
            probs_arr[mname] = {c["key"]: apply_mmcd(c["st"]["pred_mc1"], c["st"]["seg"], D=mmcd_d, causal=True) for c in contexts}
        elif mname == "mmcd_paper_mc":
            probs_arr[mname] = {c["key"]: apply_mmcd(c["st"]["pred_mc1"], c["st"]["seg"], D=mmcd_d, causal=False) for c in contexts}
        elif mname == "base_eval":
            probs_arr[mname] = {c["key"]: c["st"]["pred_eval"] for c in contexts}
        else:
            raise ValueError(mname)

    raw_memo = {}
    for mname in modes:
        for th in thrs:
            for c in contexts:
                raw_memo[(c["key"], mname, round(float(th), 10))] = R._verify_cond_against_official(
                    c["st"], probs_arr[mname][c["key"]], c["k_pred"], c["n_pred"], float(th), c["refractory"])

    print("[core] building all point and C2 job models...", flush=True)
    point_jobs = []
    per_fold_rows = []
    for mname in modes:
        for th in thrs:
            for em in EMITTERS:
                conv_rows = {cv: [] for cv in POINT_CONVS}
                conv_mods = {cv: [] for cv in POINT_CONVS}
                conv_d = {cv: [] for cv in POINT_CONVS}
                for fi, c in enumerate(contexts):
                    st = c["st"]
                    ts = emit_point_ts(em, st, probs_arr[mname][c["key"]], k_p, n_p, float(th), refr_r)
                    raw0 = raw_memo[(c["key"], mname, round(float(th), 10))]
                    if em == "SEG_START_REFR":
                        assert np.allclose(ts, np.array([float(e["t"]) for e in raw0["ev"]]), atol=1e-9)
                    if em == "SEG_START_NOREFR":
                        assert np.allclose(ts, np.array(raw0["issue_ts"]), atol=1e-9)
                    raw_in = {"ev": [{"t": float(t)} for t in ts], "issue_ts": [float(t) for t in ts], "cond_iv": raw0["cond_iv"]}
                    for cv in POINT_CONVS:
                        m, me = R._score_point_conv(c, raw_in, cv)
                        m["patient"] = c["p"]
                        m["fold_key"] = c["key"]
                        conv_rows[cv].append(m)
                        conv_mods[cv].append(me)
                        dom_cv = c["d_old"] if cv == "C0" else (c["d_lab"] if cv == "C1" else c["stream_iv"])
                        tgt_cv = c["P_old"] if cv == "C0" else (c["P_lab"] if cv == "C1" else c["T_attr_mon"])
                        fd_cv = subtract_intervals(dom_cv, tgt_cv) if cv in ("C0", "C1") else c["fd_s2b"]
                        diag_c = fold_diag_against_segments(em, ts, raw0["cond_iv"], raw0["issue_ts"], tgt_cv, dom_cv, fd_cv)
                        assert diag_c["hit_direct"] == int(m["hit"]) and diag_c["fa_direct"] == int(m["fa_count"])
                        conv_d[cv].append(diag_c)
                        per_fold_rows.append({
                            "mname": mname, "thr": float(th), "emitter": em, "conv": cv,
                            "fold_key": c["key"], "patient": c["p"], "onset": c["s_k"],
                            "in_common82": int(common82_mask[fi]),
                            **diag_c,
                        })
                for cv in POINT_CONVS:
                    obs_full = R.summarize_fold_metrics(conv_rows[cv])
                    mask82 = common82_mask
                    obs82 = R.summarize_fold_metrics([r for r, ok in zip(conv_rows[cv], mask82) if ok])
                    sub82_mods = [m for m, ok in zip(conv_mods[cv], mask82) if ok]
                    assert obs82["folds"] == n82 and obs82["n_targets"] == n82
                    n_segstart_in = int(sum(d["hit_segstart_in_fold"] for d in conv_d[cv]))
                    n_only_reemit = int(sum(d["hit_only_reemit_or_tail_fold"] for d in conv_d[cv]))
                    n_cross_seg = int(sum(d["hit_only_cross_seg_splice_fold"] for d in conv_d[cv]))
                    assert n_segstart_in + n_only_reemit + n_cross_seg == obs_full["hits"]
                    point_jobs.append({
                        "mname": mname, "thr": float(th), "emitter": em, "conv": cv,
                        "rows": conv_rows[cv], "models": conv_mods[cv], "sub82_models": sub82_mods,
                        "obs_full": obs_full, "obs_82": obs82,
                        "n_segstart_in_hits": n_segstart_in, "n_only_reemit_hits": n_only_reemit,
                        "n_cross_seg_hits": n_cross_seg,
                    })

    c2_jobs = []
    for mname in modes:
        for th in thrs:
            raw0_rows, c2_models = [], []
            for c in contexts:
                raw0 = raw_memo[(c["key"], mname, round(float(th), 10))]
                m, me = R._score_C2(c, raw0)
                m["patient"] = c["p"]
                m["fold_key"] = c["key"]
                raw0_rows.append(m)
                c2_models.append(me)
            obs_full = R.summarize_fold_metrics(raw0_rows)
            obs82 = R.summarize_fold_metrics([r for r, ok in zip(raw0_rows, common82_mask) if ok])
            sub82_models = [m for m, ok in zip(c2_models, common82_mask) if ok]
            c2_jobs.append({"mname": mname, "thr": float(th), "rows": raw0_rows, "models": c2_models,
                            "sub82_models": sub82_models, "obs_full": obs_full, "obs_82": obs82})

    # Pre-verify ALL circle models BEFORE ANY Monte Carlo
    preverify_all(point_jobs, c2_jobs)
    prev_n_rep = int(prev_rescore["n_rep"]) if prev_rescore else n_rep

    # Anchor tie-outs (may run verification random on anchors with exact rescore seeds)
    tie_msg = "skipped (no prev_rescore)"
    if prev_rescore is not None:
        tie_msg = run_anchor_tieouts(point_jobs, c2_jobs, prev_rescore, n_rep)

    # Main random MC
    if do_mc:
        t_mc = time.time()
        print(f"[MC] Running B={n_rep} random tests on {len(point_jobs)} point jobs and {len(c2_jobs)} C2 jobs...", flush=True)
        point_out = []
        for i, pj in enumerate(point_jobs, 1):
            if "anchor_rand" in pj and n_rep == prev_n_rep:
                sc = pj["anchor_rand"]
            else:
                sc, _ = R._make_point_random(pj["models"], n_rep, int(seed) + i * 131)
            # Subset-82 random for C1 scoring jobs
            sub82_sc = None
            if pj["conv"] == "C1":
                sub82_sc, _ = R._make_point_random(pj["sub82_models"], n_rep, int(seed) + 900000 + i * 137)
            point_out.append(serialize_point_row(pj, sc, sub82_sc))
            if i % 12 == 0 or i == len(point_jobs):
                print(f"  ... point MC {i}/{len(point_jobs)} ({time.time() - t_mc:.1f}s)", flush=True)

        c2_out = []
        for i, cj in enumerate(c2_jobs, 1):
            if "anchor_rand" in cj and n_rep == prev_n_rep:
                sc = cj["anchor_rand"]
            else:
                sc, _ = R._make_interval_random(cj["models"], n_rep, int(seed) + 700000 + i * 149)
            sub82_sc, _ = R._make_interval_random(cj["sub82_models"], n_rep, int(seed) + 800000 + i * 151)
            c2_out.append(serialize_c2_row(cj, sc, sub82_sc))
        c2_mc_sec = time.time() - t_mc
    else:
        point_out = [serialize_point_row(pj, None, None) for pj in point_jobs]
        c2_out = [serialize_c2_row(cj, None, None) for cj in c2_jobs]
        c2_mc_sec = 0.0

    return {
        "point_rows": point_out, "c2_rows": c2_out, "per_fold_rows": per_fold_rows,
        "tie_msg": tie_msg, "n82": n82, "elapsed_sec": time.time() - t0, "mc_sec": c2_mc_sec,
    }


def serialize_point_row(pj, sc, sub82_sc):
    o, o82 = pj["obs_full"], pj["obs_82"]
    rf, rp = (sc["fold"], sc["patient"]) if sc else (None, None)
    s82 = sub82_sc["fold"] if sub82_sc else None
    return {
        "kind": "POINT", "conv": pj["conv"], "emitter": pj["emitter"], "mname": pj["mname"],
        "thr": pj["thr"], "folds": o["folds"],
        "hits": o["hits"], "sn_micro": o["sn_fold_micro"], "sn_macro": o["sn_patient_macro"],
        "fa_count": o["fa_count"], "fa_hours": o["fa_hours"], "far_per_h": o["far_pooled_per_h"],
        "state_time_pct": o["state_time_pct_pooled"],
        "lead_min_mean": o["lead_before_onset_min_mean"],
        "emitted_total": o["emitted_total_sum"], "out_of_domain_ts": o["out_of_domain_count_sum"],
        "hit_segstart_in_folds": pj["n_segstart_in_hits"],
        "hit_only_reemit_folds": pj["n_only_reemit_hits"],
        "hit_cross_seg_only_folds": pj["n_cross_seg_hits"],
        "null_hits_fold": rf["null_expected_hits"] if rf else None,
        "null_far_per_h": rf["null_mean_far_per_h"] if rf else None,
        "null_fa_q025": rf["null_fa_q025"] if rf else None, "null_fa_q975": rf["null_fa_q975"] if rf else None,
        "p_fold": rf["p_upper_better_than_random"] if rf else None,
        "p_fold_fmt": rf["p_upper_formatted"] if rf else None,
        "p_pat_fmt": rp["p_upper_formatted"] if rp else None,
        "c82_folds": o82["folds"], "c82_hits": o82["hits"], "c82_sn_micro": o82["sn_fold_micro"],
        "c82_fa_count": o82["fa_count"], "c82_far_per_h": o82["far_pooled_per_h"],
        "c82_null_hits_fold": s82["null_expected_hits"] if s82 else None,
        "c82_p_fold_fmt": s82["p_upper_formatted"] if s82 else None,
    }


def serialize_c2_row(cj, sc, sub82_sc):
    o, o82 = cj["obs_full"], cj["obs_82"]
    rf, rp = (sc["fold"], sc["patient"]) if sc else (None, None)
    s82 = sub82_sc["fold"] if sub82_sc else None
    return {
        "kind": "C2_REF", "conv": "C2", "emitter": "C2包络覆盖参照", "mname": cj["mname"],
        "thr": cj["thr"], "folds": o["folds"],
        "hits": o["hits"], "sn_micro": o["sn_fold_micro"], "sn_macro": o["sn_patient_macro"],
        "fa_count": o["fa_count"], "fa_hours": o["fa_hours"], "far_per_h": o["far_pooled_per_h"],
        "state_time_pct": o["state_time_pct_pooled"],
        "lead_min_mean": o["lead_before_onset_min_mean"],
        "emitted_total": o["emitted_total_sum"], "out_of_domain_ts": o["out_of_domain_count_sum"],
        "hit_segstart_in_folds": "", "hit_only_reemit_folds": "", "hit_cross_seg_only_folds": "",
        "null_hits_fold": rf["null_expected_hits"] if rf else None,
        "null_far_per_h": rf["null_mean_far_per_h"] if rf else None,
        "null_fa_q025": rf["null_fa_q025"] if rf else None, "null_fa_q975": rf["null_fa_q975"] if rf else None,
        "p_fold": rf["p_upper_better_than_random"] if rf else None,
        "p_fold_fmt": rf["p_upper_formatted"] if rf else None,
        "p_pat_fmt": rp["p_upper_formatted"] if rp else None,
        "c82_folds": o82["folds"], "c82_hits": o82["hits"], "c82_sn_micro": o82["sn_fold_micro"],
        "c82_fa_count": o82["fa_count"], "c82_far_per_h": o82["far_pooled_per_h"],
        "c82_null_hits_fold": s82["null_expected_hits"] if s82 else None,
        "c82_p_fold_fmt": s82["p_upper_formatted"] if s82 else None,
    }


# ---------------- Pretty stdout tables ----------------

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


def print_human(res, modes, thrs):
    pr = res["point_rows"]
    cr = res["c2_rows"]
    print("\n" + "=" * 30 + " 新旧后处理同模型对照汇总 " + "=" * 30, flush=True)
    print("硬对账结果：" + res["tie_msg"], flush=True)

    em_order = list(EMITTERS)
    em_short = {
        "OLD_REEMIT": "1旧版滑窗重发(原样)",
        "SEG_ISO_REEMIT": "2分段隔离滑窗重发",
        "SEG_START_REFR": "3新版段首+30min抑制",
        "SEG_START_NOREFR": "4新版段首(无抑制)",
    }
    for mname in modes:
        tag = mname + ("（严格因果）" if mname == "mmcd_causal_mc" else "（非因果块对照，注意非因果）" if mname == "mmcd_paper_mc" else "")
        # C1 scoring primary table
        rows = []
        for cv in ("C1", "C0"):
            for th in sorted(thrs, reverse=True):
                for em in em_order:
                    r = next(x for x in pr if x["mname"] == mname and x["conv"] == cv and abs(x["thr"] - th) < 1e-9 and x["emitter"] == em)
                    rows.append([
                        cv, f"{r['thr']:.2f}", em_short[em],
                        f"{r['hits']}/{r['folds']} ({100*r['sn_micro']:.2f}%)",
                        f"{r['hit_segstart_in_folds']}/{r['hit_only_reemit_folds']}/{r['hit_cross_seg_only_folds']}",
                        f"{r['far_per_h']:.4f}（随{float(r['null_far_per_h']):.3f}）" if r["null_far_per_h"] is not None else f"{r['far_per_h']:.4f}",
                        f"{r['p_fold_fmt']}/{r['p_pat_fmt']}" if r["p_fold_fmt"] else "—",
                        f"{r['emitted_total']}",
                        f"{r['lead_min_mean']:.1f}m" if r["lead_min_mean"] is not None and not math.isnan(r["lead_min_mean"]) else "—",
                    ])
        print_table(f"点口径对照 · {tag}（C1=目标[-35m,-5m]段首/时间戳落点，C0=旧代码错写的[-30m,-5m]；FA只计干净间期fa_iv）",
                    ["评分", "阈值", "发射器", "Sn微(命中)", "命中三分解①/②/③", "干净FA/h(随机均值)", "随机p(fold/pat)", "发射总数", "命中提前"], rows)

        # S2B non-exempt scoring table (all alerts in non-exempt domain counted + physical cond light-time)
        rows2 = []
        for th in sorted(thrs, reverse=True):
            for em in em_order:
                r = next(x for x in pr if x["mname"] == mname and x["conv"] == "S2B" and abs(x["thr"] - th) < 1e-9 and x["emitter"] == em)
                rows2.append([
                    f"{r['thr']:.2f}", em_short[em], f"{r['hits']}/{r['folds']} ({100*r['sn_micro']:.2f}%)",
                    f"{r['far_per_h']:.4f}（随{float(r['null_far_per_h']):.3f}）" if r["null_far_per_h"] is not None else f"{r['far_per_h']:.4f}",
                    f"{r['state_time_pct']:.2f}%",
                    f"{r['p_fold_fmt']}/{r['p_pat_fmt']}" if r["p_fold_fmt"] else "—",
                ])
        print_table(f"非豁免全域口径 S2B（目标T_attr；误报域739.04h含非目标SIH，不豁免域外报警） · {tag}",
                    ["阈值", "发射器", "Sn微(命中)", "非豁免FA/h(随机)", "非豁免区cond亮灯%", "随机p(fold/pat)"], rows2)

    # C2 reference table
    crows = []
    for mname in modes:
        for th in sorted(thrs, reverse=True):
            r = next(x for x in cr if x["mname"] == mname and abs(x["thr"] - th) < 1e-9)
            crows.append([mname, f"{r['thr']:.2f}", f"{r['hits']}/{r['folds']} ({100*r['sn_micro']:.2f}%)",
                          f"{r['fa_count']}段 ({r['far_per_h']:.4f}/h)",
                          f"{r['state_time_pct']:.2f}%", f"{r['p_fold_fmt']}/{r['p_pat_fmt']}" if r["p_fold_fmt"] else "—"])
    print_table("C2 包络覆盖参照（同一 cond_iv 段包络，锁定 _score_C2）",
                ["概率模式", "阈值", "Sn微(命中)", "干净FA段数(FA/h)", "干净FA亮灯%", "随机p(fold/pat)"], crows)

    # Common-82 exact target subset comparison (main causal only or all modes compact)
    r82 = []
    for mname in modes:
        for th in sorted(thrs, reverse=True):
            for em in em_order:
                r = next(x for x in pr if x["mname"] == mname and x["conv"] == "C1" and abs(x["thr"] - th) < 1e-9 and x["emitter"] == em)
                r82.append([mname, f"{th:.2f}", em_short[em], f"{r['c82_hits']}/{r['c82_folds']} ({100*r['c82_sn_micro']:.2f}%)",
                            f"{r['c82_far_per_h']:.4f}", r["c82_p_fold_fmt"] or "—"])
    print_table(f"新旧合并规则完全重合的 {res['n82']} 个共同目标区间子集 · C1 点口径对照（子集目标由区间交集客观定义）",
                ["概率模式", "阈值", "发射器", "子集Sn(命中/82)", "子集FA/h", "子集随机p(fold)"], r82)


# ---------------- IO ----------------

def write_csv_strict(path, rows):
    fields = list(rows[0].keys())
    fset = set(fields)
    for i, r in enumerate(rows):
        assert set(r.keys()) == fset, ("inconsistent CSV keys", path.name, i)
    write_csv(path, fields, rows)
    return path


def write_outputs(out_dir, res, run_meta, do_mc):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = [
        write_csv_strict(out_dir / "point_postproc_compare.csv", res["point_rows"]),
        write_csv_strict(out_dir / "c2_reference_rows.csv", res["c2_rows"]),
        write_csv_strict(out_dir / "per_fold_point_jobs.csv", res["per_fold_rows"]),
    ]
    summary = {
        "run_meta": run_meta, "do_mc": do_mc, "tie_out_summary": res["tie_msg"],
        "n_common82_targets": res["n82"], "elapsed_sec": res["elapsed_sec"],
        "point_rows": res["point_rows"], "c2_rows": res["c2_rows"],
    }
    pj = out_dir / "postproc_compare_summary.json"
    atomic_write_json(pj, summary); files.append(pj)
    readme = (
        "RepNet R1 新旧后处理决定性对照（同一批 main_v4 已保存概率、同一锁定评分函数、不重训）。\n"
        "- 所有发射器均输出时间点序列 ts，分别用锁定 _score_point_conv 的 C0/C1/S2B 与 _score_C2 评分（C1/C0 同时内部断言与官方 eval_prediction_events 完全一致）。\n"
        "- 发射器定义：\n"
        "  1) OLD_REEMIT：逐字复刻 repnet_strict_causal.postprocess（deque(maxlen=n)，不检查时间间隔/不分段；len(q)==n and sum(q)>=k and t-last>=refr 时发 t 并重置 last=t）。\n"
        "  2) SEG_ISO_REEMIT：每个连续段（contiguous_segment_ids）独立清空投票队列 q，但 last_emit 全局共享（隔离跨文件拼接对投票的影响）。\n"
        "  3) SEG_START_REFR：kofn_alert_events(refractory=refr) 段首时间戳（新版官方段首规则，锚定 C0/C1）。\n"
        "  4) SEG_START_NOREFR：kofn_alert_events(refractory=0) 段首时间戳（锚定 S2B 的 issue_ts）。\n"
        "- 命中三分解①/②/③（互斥穷尽，三者相加=命中折数）：① hit_segstart_in_folds（至少一个命中点所属段段首也在目标窗内）；② hit_only_reemit_folds（①为0，但至少一个命中点落在某规范报警段包络内、其段首在窗外，即周期重发/段尾补点）；③ hit_cross_seg_only_folds（①②均为0，所有命中点都不在任何规范段包络内，纯跨段队列拼接投票产生，只能出现在 OLD_REEMIT）。另有逐时间戳计数列 target_hit_ts_segstart_in / reemit_tail / cross_seg。\n"
        "- state_time_pct：底层 k-of-n cond 物理包络在该评分误报域内的覆盖时间占比（只取决于概率、阈值与 k/n，与点发射器无关；S2B 行对应非豁免全域 cond 亮灯占比）。\n"
        "- 统计口径：随机检验全部使用锁定圆环与官方评分逐折预检后 B=5000（fold 与 patient 两尺度）。比较只反映后处理/评分规则差异，因为概率完全同源；但模型本身训练流程仍是新 main_v4 的防泄漏 LOSO 模型，不等于旧 strict_v2 模型权重。\n"
    )
    pr = out_dir / "README_POSTPROC.txt"
    atomic_write_text(pr, readme); files.append(pr)
    zp = out_dir / "repnet_old_new_postproc_v2_review.zip"
    make_zip(zp, files)
    dst = publish_review(zp)
    print(f"[zip OK] {zp}", flush=True)
    print(f"[review published] {dst}", flush=True)
    return dst


def run_formal(args):
    out_dir = Path(args.out).expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"输出目录已存在且非空，拒绝覆盖：{out_dir}。请换全新 --out 路径。")

    run_dir = Path(args.run_dir).expanduser()
    cache_root = Path(args.cache_root).expanduser()
    summary_path = run_dir / "summary.json"
    rs = json.loads(summary_path.read_text(encoding="utf-8"))
    prev_rescore = None
    if not args.allow_missing_prev:
        rp = Path(args.prev_rescore_json).expanduser()
        if not rp.is_file():
            raise SystemExit(f"missing previous rescore summary for anchor tie-out: {rp}")
        prev_rescore = json.loads(rp.read_text(encoding="utf-8"))

    print(f"[load] building 100 fold contexts from locked build_fold_contexts...", flush=True)
    contexts, folds_by_p, meta_by_pat = R.build_fold_contexts(rs, run_dir, cache_root, 100)
    modes = [x.strip() for x in args.modes.split(",") if x.strip()]
    thrs = sorted({round(float(x), 4) for x in args.thrs.split(",") if x.strip()})
    assert modes and thrs and all(0 < t <= 1 for t in thrs)

    mmcd_d = int(rs["mmcd_D"])
    res = core_compare(contexts, modes, thrs, mmcd_d, args.n_rep, args.seed, prev_rescore, do_mc=not args.skip_random)
    print_human(res, modes, thrs)
    write_outputs(out_dir, res, {
        "run_dir": str(run_dir), "cache_root": str(cache_root), "modes": modes, "thrs": thrs,
        "n_rep": args.n_rep, "seed": args.seed, "mmcd_d": mmcd_d, "k_of_n": [int(rs["k_of_n"][0]), int(rs["k_of_n"][1])],
        "pinned_sha256": PINNED, "common82_count": res["n82"],
    }, not args.skip_random)
    print(f"OLD VS NEW POSTPROC DONE ({res['elapsed_sec']:.1f}s)", flush=True)


# ---------------- Self-test ----------------

def _self_test():
    from collections import deque as _dq
    rng = np.random.default_rng(2026)
    # 1) OLD_REEMIT exact replica vs verbatim legacy deque reference
    n = 300
    times = np.arange(1, n + 1) * 15.0
    times[120:] += 600.0  # big EDF gap inside array to test unbroken queue behavior
    probs = rng.uniform(0.0, 1.0, size=n)
    for thr in (0.1, 0.5):
        ts = emit_point_ts("OLD_REEMIT", {"times": times, "seg": contiguous_segment_ids(times, np.zeros(n, int), 15.0), "step": 15.0},
                           probs, 8, 10, thr, 1800.0)
        # verbatim legacy deque code
        q = _dq(maxlen=10)
        ref = []
        last = -1e18
        for t, p in zip(times, probs):
            q.append(bool(p >= thr))
            if len(q) == 10 and sum(q) >= 8 and t - last >= 1800.0:
                ref.append(float(t)); last = float(t)
        assert list(ts) == ref, "OLD_REEMIT differs from verbatim legacy postprocess"

    # 2) SEG_ISO_REEMIT resets vote queue at big gap, keeps micro-gap (<=22.5s) windows together
    t_micro = np.array([15.0, 30.0, 47.0, 64.0, 79.0, 94.0, 109.0, 124.0, 139.0, 154.0])  # spacings <=17s (micro-gaps)
    # Put high prob on first window of gap-separated clusters to test cross-gap vote leakage
    p2 = np.array([0.9, 0.9, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    st2 = {"times": t_micro, "step": 15.0}
    st2["seg"] = contiguous_segment_ids(t_micro, np.zeros(len(t_micro), int), 15.0)
    # k=2 of n=2: without queue reset across a 300s gap two distant high windows could vote together
    t_gap = np.array([15.0, 315.0])  # 300s gap -> separate segments
    p_gap = np.array([0.9, 0.9])
    st_gap = {"times": t_gap, "step": 15.0}
    st_gap["seg"] = contiguous_segment_ids(t_gap, np.zeros(2, int), 15.0)
    old_ts = emit_point_ts("OLD_REEMIT", st_gap, p_gap, 2, 2, 0.5, 0.0)
    iso_ts = emit_point_ts("SEG_ISO_REEMIT", st_gap, p_gap, 2, 2, 0.5, 0.0)
    assert len(old_ts) == 1 and len(iso_ts) == 0, (old_ts, iso_ts)  # old splices across 300s gap -> false alert; isolated resets -> none
    # And periodic re-emission still occurs in continuous long segment:
    t_long = (np.arange(1, 201)) * 15.0  # 50 min continuous cond=True
    p_long = np.full(200, 0.9)
    st_long = {"times": t_long, "step": 15.0, "seg": contiguous_segment_ids(t_long, np.zeros(200, int), 15.0)}
    old_long = emit_point_ts("OLD_REEMIT", st_long, p_long, 8, 10, 0.5, 1800.0)
    seg_long = emit_point_ts("SEG_START_REFR", st_long, p_long, 8, 10, 0.5, 1800.0)
    assert len(old_long) >= 2 and len(seg_long) == 1, (len(old_long), len(seg_long))

    # 3) Controlled fold where OLD_REEMIT gets a pure reemit hit while SEG_START misses -> diag hit_only_reemit=1 vs 0
    # Target window [2100-? ]: set s_k such that pre target is [t_a, t_b]; build simple fctx dict manually via locked _score_point_conv fields
    # Construct on continuous time axis 0..10000 with 15s steps
    times_c = (np.arange(1, 800)) * 15.0  # 15..12000s
    s_k = 6000.0  # target P_lab = [3900, 5700) (onset-35m .. onset-5m)
    # Long cond run from t=3300 (before target) continuous to t=6000: run start issue=3315 (outside target); periodic emits at 3315, 5115 (inside [3900,5700)!)
    probs_c = np.full(len(times_c), 0.05)
    probs_c[(times_c > 3300.0) & (times_c <= 6000.0)] = 0.9
    st_c = {"times": times_c, "t_start": times_c - 15.0, "step": 15.0, "win": 15.0,
            "seg": contiguous_segment_ids(times_c, np.zeros(len(times_c), int), 15.0),
            "onset": s_k, "end": s_k + 60.0, "pred_mc1": probs_c, "pred_eval": probs_c}
    # Construct minimal fctx with all keys used by _score_point_conv
    from fix_common_20261229 import merge_intervals as mi, subtract_intervals as si
    stream_iv = [(float(times_c[0] - 15.0), float(times_c[-1]))]
    fa_iv = [(200.0, 3500.0), (6500.0, 11500.0)]
    P_lab = [(s_k - 2100.0, s_k - 300.0)]
    d_lab = mi(intersect_intervals(stream_iv, P_lab) + fa_iv)
    fctx_syn = {
        "p": "chbS", "k": 0, "key": "chbS_k000", "st": st_c, "s_k": s_k,
        "k_pred": 8, "n_pred": 10, "refractory": 1800.0,
        "stream_iv": stream_iv, "fa_iv": fa_iv, "P_old": [(s_k - 1800.0, s_k - 300.0)], "P_lab": P_lab,
        "d_old": mi(intersect_intervals(stream_iv, [(s_k - 1800.0, s_k - 300.0)]) + fa_iv), "d_lab": d_lab,
        "P_old_mon": intersect_intervals(stream_iv, [(s_k - 1800.0, s_k - 300.0)]),
        "P_lab_mon": intersect_intervals(stream_iv, P_lab),
        "T_attr_mon": intersect_intervals(stream_iv, P_lab), "d_s2a": d_lab, "fd_s2a": fa_iv,
        "d_c2": mi(intersect_intervals(stream_iv, P_lab) + fa_iv),
        "fd_c2": fa_iv, "fd_s2b": si(stream_iv, mi([(s_k - 2100.0, s_k + 60.0)])),
    }
    raw0_syn = R._verify_cond_against_official(st_c, probs_c, 8, 10, 0.5, 1800.0)
    for em in ("OLD_REEMIT", "SEG_START_REFR"):
        ts = emit_point_ts(em, st_c, probs_c, 8, 10, 0.5, 1800.0)
        raw_in = {"ev": [{"t": float(t)} for t in ts], "issue_ts": [float(t) for t in ts], "cond_iv": raw0_syn["cond_iv"]}
        m, _ = R._score_point_conv(fctx_syn, raw_in, "C1")
        d = fold_diag_against_segments(em, ts, raw0_syn["cond_iv"], raw0_syn["issue_ts"],
                                       fctx_syn["P_lab"], fctx_syn["d_lab"], si(fctx_syn["d_lab"], fctx_syn["P_lab"]))
        if em == "OLD_REEMIT":
            assert m["hit"] == 1 and d["hit_only_reemit_or_tail_fold"] == 1 and d["hit_only_cross_seg_splice_fold"] == 0, (m["hit"], d, ts[:5])
        else:
            assert m["hit"] == 0 and d["hit_only_reemit_or_tail_fold"] == 0, (m["hit"], d)

    # 3b) Cross-segment queue-splice hit: timestamp emitted in seg2 where seg2 local cond is False (outside all canonical cond_iv)
    t_seg1 = 100.0 + 15.0 * np.arange(10)   # last window end at 235s, all high -> canonical run [85, 235]
    t_seg2 = 535.0 + 15.0 * np.arange(10)   # 300s gap after 235s; seg2 all low -> seg2 local cond all False
    times_sp = np.concatenate([t_seg1, t_seg2])
    probs_sp = np.concatenate([np.full(10, 0.95), np.full(10, 0.05)])
    seg_sp = contiguous_segment_ids(times_sp, np.zeros(len(times_sp), int), 15.0)
    st_sp = {"times": times_sp, "step": 15.0, "win": 15.0, "seg": seg_sp}
    ts_old_sp = emit_point_ts("OLD_REEMIT", st_sp, probs_sp, 8, 10, 0.5, 200.0)
    assert 535.0 in list(ts_old_sp), ts_old_sp
    raw0_sp = R._verify_cond_against_official(st_sp, probs_sp, 8, 10, 0.5, 200.0)
    assert len(raw0_sp["cond_iv"]) == 1 and raw0_sp["cond_iv"][0][1] < 240.0, raw0_sp["cond_iv"]
    tgt_sp = [(400.0, 900.0)]
    dom_sp = [(0.0, 2000.0)]
    fd_sp = si(dom_sp, tgt_sp)
    d_old_sp = fold_diag_against_segments("OLD_REEMIT", ts_old_sp, raw0_sp["cond_iv"], raw0_sp["issue_ts"], tgt_sp, dom_sp, fd_sp)
    assert d_old_sp["hit_direct"] == 1 and d_old_sp["hit_only_cross_seg_splice_fold"] == 1 and d_old_sp["hit_only_reemit_or_tail_fold"] == 0, d_old_sp
    ts_iso_sp = emit_point_ts("SEG_ISO_REEMIT", st_sp, probs_sp, 8, 10, 0.5, 200.0)
    assert 535.0 not in list(ts_iso_sp)
    print("[self-test OK] reemit-only (bucket 2) AND cross-segment splice-only (bucket 3) scenarios both reproduced and partitioned exactly", flush=True)

    # 4) Tie-out helper positive/negative tests
    o = {"hits": 39, "fa_count": 58, "folds": 100, "sn_fold_micro": 0.39, "fa_hours": 352.0883, "far_pooled_per_h": 0.165, "sn_patient_macro": 0.36}
    tieout_obs_to_ref(o, dict(o), "unit")
    bad = dict(o); bad["hits"] = 40
    raised = False
    try:
        tieout_obs_to_ref(o, bad, "unit")
    except AssertionError:
        raised = True
    assert raised

    # 5) End-to-end small synthetic core_compare on 12 folds (multiple patients for macro), with prev_rescore=None
    contexts_syn = []
    for i in range(12):
        s = 100000.0 + i * 120000.0
        all_sih = [(s - 14400.0, s + 90.0 + 14400.0)]
        tc2 = (np.arange(1, 6000)) * 15.0 + (s - 45000.0)
        pr2 = rng.uniform(0.02, 0.2, size=len(tc2))
        pr2[(tc2 > s - 1800) & (tc2 < s - 400)] = 0.7
        st = {"times": tc2, "t_start": tc2 - 15.0, "step": 15.0, "win": 15.0,
              "seg": contiguous_segment_ids(tc2, np.zeros(len(tc2), int), 15.0),
              "onset": s, "end": s + 90.0, "pred_mc1": pr2, "pred_eval": pr2}
        st_iv = [(float(tc2[0] - 15.0), float(tc2[-1]))]
        fa_iv = si(st_iv, all_sih)
        P_old = [(s - 1800.0, s - 300.0)]
        P_lab = [(s - 2100.0, s - 300.0)]
        P_old_mon = intersect_intervals(st_iv, P_old)
        P_lab_mon = intersect_intervals(st_iv, P_lab)
        contexts_syn.append({
            "p": f"chb{chr(65 + i // 3)}", "k": i % 3, "key": f"chb{chr(65 + i // 3)}_k{i%3:03d}",
            "st": st, "s_k": s, "k_pred": 8, "n_pred": 10, "refractory": 1800.0,
            "stream_iv": st_iv, "fa_iv": fa_iv, "P_old": P_old, "P_lab": P_lab,
            "d_old": mi(P_old_mon + fa_iv), "d_lab": mi(P_lab_mon + fa_iv),
            "P_old_mon": P_old_mon, "P_lab_mon": P_lab_mon,
            "T_attr_mon": P_lab_mon, "d_s2a": mi(P_lab_mon + fa_iv), "fd_s2a": fa_iv,
            "d_c2": mi(P_lab_mon + fa_iv), "fd_c2": fa_iv,
            "fd_s2b": si(st_iv, mi([(s - 2100.0, s + 90.0)])),
        })
    common82_syn = [True] * 10 + [False] * 2
    out = core_compare(contexts_syn, ["mmcd_causal_mc"], [0.5, 0.2], 2, n_rep=60, seed=77, prev_rescore=None,
                       do_mc=True, common82_mask=common82_syn)
    assert len(out["point_rows"]) == 2 * 4 * 3 == 24 and len(out["c2_rows"]) == 2
    with isolated_review_env():
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            dst = write_outputs(Path(td) / "o", out, {"self_test": True}, True)
            import zipfile
            with zipfile.ZipFile(dst) as zf:
                assert zf.testzip() is None and len(zf.namelist()) == 5
    print("SELF-TEST OLD VS NEW POSTPROC ALL PASSED", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "main_v4"))
    ap.add_argument("--cache-root", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "repnet"))
    ap.add_argument("--prev-rescore-json", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "rescore_conventions_20261230" / "rescore_conventions_summary.json"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "postproc_old_vs_new_v2_20261230"))
    ap.add_argument("--modes", default="mmcd_causal_mc,mmcd_paper_mc")
    ap.add_argument("--thrs", default="0.5,0.1")
    ap.add_argument("--n-rep", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--skip-random", action="store_true")
    ap.add_argument("--allow-missing-prev", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
        return
    run_formal(args)


if __name__ == "__main__":
    main()
