#!/usr/bin/env python
"""Standalone post-hoc re-scoring of formal RepNet R1 v4 (100-fold main_v4) under self-consistent
SOP/SPH prediction conventions, with exact circular time-shift random baselines (B default 5000).

NEW standalone script; READ-ONLY on run_dir (main_v4) and clean cache; NEVER modifies any locked script,
checkpoint, npz, summary.json or Word file. Depends ONLY on hash-locked fix_common_20261229.py (numpy math;
no torch model load, no GPU usage).

Five conventions (all computed from the SAME saved probabilities of the SAME 100 folds):
  C0  C0_old_point         : current v4 official rule (target [s-SOP, s-SPH] = [-30m,-5m]; official ev with
                             30min refractory, eval_prediction_events; FA in fa_iv = stream minus 4h SIH).
  C1  C1_fixedTarget_point : minimal bug fix (target [s-SPH-SOP, s-SPH] = [-35m,-5m] aligned to label_config
                             preictal_def, training positives and paper SPH=5/SOP=30; everything else identical
                             to C0, still official ev and same clean-interictal FA domain fa_iv).
  C2  C2_contState_overlap : target P_lab_mon (monitored [-35m,-5m]) covered by continuous k-of-n alarm state
                             cond physical overlap (>1e-6 s) WITHOUT event-run first-timestamp/refractory loss;
                             discrete FA = connected components of (cond_iv ∩ fa_iv) on clean-interictal
                             hours fa_iv (also reports alarm-state time % in fa_iv).
  S2A S2A_sopIssue_cleanFA : standard SOP/SPH issue-time semantics on raw cond episodes (physical start
                             t_issue = episode start; seizure predicted in [t_issue+SPH, t_issue+SPH+SOP]);
                             unique attribution of an issue time to the earliest upcoming seizure whose SOP
                             window contains it (T_attr_k); hit iff any attributed episode for heldout k;
                             FA = attributed-unmatched episode issue times in clean-interictal fa_iv
                             (S2A hit is identical to S2B hit; only FA domain differs).
  S2B S2B_sopIssue_streamFA: identical S2 hit rule as S2A (t_issue in T_attr_mon); FA = episode issue times in
                             stream_iv outside ALL seizures' SOP windows and outside ALL SPH+ictal intervals
                             (false_domain_S2B); FAR denominator is interval_hours(false_domain_S2B) so
                             numerator and denominator always share the exact same domain.

Random baselines:
  - Point conventions (C0, C1, S2A, S2B): monitoring-time concatenated point circles (proven build/score
    algorithm), verified at d=0 against observed per-fold hit/FA AND against direct original-coordinate
    interval membership at 8 shifts per fold on EVERY job BEFORE randomization.
  - Continuous convention (C2): pure-kind piece interval circles (seam-aware component counting; excised
    non-domain gaps never merge, contiguous internal target/FA splits merge exactly like merge_intervals).
    Verified on EVERY fold at d=0 against direct cond_iv interval algebra (without circle) AND at 8 shifts
    per fold by brute-force ungluing to original coordinates + fix_common interval algebra.
  - Observed tie-outs before randomization (hard asserts, all folds):
      * C0 on all 12 v4 summary systems (fixed x 6, calibrate_oof x 6) matches summary.json on folds, hits,
        FA count, FA hours, Sn patient-macro and FPR patient-macro.
      * Main fixed/mmcd_causal_mc anchors reproduce user's diagnostics: C0=39/100, C1=52/100, and diagnostic
        emitted-span overlap B = 74/100 (and C2 continuous overlap >= 74/100).
      * cond mask == official kofn_alert_events(refractory=0) physical runs on every evaluated (fold, mode, thr).
"""
import argparse
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from fix_common_20261229 import (
    merge_intervals, subtract_intervals, intersect_intervals, interval_hours,
    time_in_intervals, contiguous_segment_ids, eval_prediction_events, kofn_alert_events,
    apply_mmcd, load_clean_cache_meta, atomic_write_json, atomic_write_text,
    write_csv, make_zip, publish_review, isolated_review_env,
)


CONVENTIONS = ("C0", "C1", "C2", "S2A", "S2B")

CONV_INFO = {
    "C0": {
        "tag": "C0_old_point",
        "name_cn": "C0 现行官方基线（段首事件时间戳 ∈ [-30m,-5m]）",
        "target_rule": "[s-SOP, s-SPH] = [s-30min, s-5min]（v4 第985行口径）",
        "hit_rule": "官方 kofn_alert_events（含30min不应期）的事件时间戳 t（首窗末端时刻）落入目标区间且在评分域内",
        "alarm_source": "官方 ev（30min 事件发射不应期抑制后的段首时间戳）",
        "fa_rule": "域内事件时间戳落入干净间期 fa_iv（测试流中处于所有发作 ±4h SIH 之外的部分）",
        "fa_denom": "interval_hours(fa_iv)（与 summary.json false_hours_clean_interictal 完全一致）",
    },
    "C1": {
        "tag": "C1_fixedTarget_point",
        "name_cn": "C1 最小修复：仅把目标起点对齐到 [-35m,-5m]",
        "target_rule": "[s-SPH-SOP, s-SPH] = [s-35min, s-5min]（与 label 正样本及论文 SPH/SOP 定义一致）",
        "hit_rule": "与 C0 完全相同的官方 ev 和官方 eval_prediction_events，仅目标区间改为 [-35m,-5m]",
        "alarm_source": "官方 ev（30min 事件发射不应期抑制后的段首时间戳）",
        "fa_rule": "与 C0 相同的干净间期 fa_iv 误报域",
        "fa_denom": "interval_hours(fa_iv)（与 C0 同一分母）",
    },
    "C2": {
        "tag": "C2_contState_overlap",
        "name_cn": "C2 修起点 + 原始报警段连续覆盖判据（无发射抑制）",
        "target_rule": "[-35min, -5min] 中实际被测试流监控的部分 P_lab_mon",
        "hit_rule": "官方原始 k-of-n 报警段（refractory=0 的 ev0，包络区间 [t首-15s, t末]）与 P_lab_mon 重叠时长 > 1e-6 s（不受域外段首与发射不应期吞没）",
        "alarm_source": "官方原始报警段包络 cond_iv（ev0 各段的 [t-win, t_end]，不做 30min 事件发射抑制）",
        "fa_rule": "离散 FA = 原始报警段包络 cond_iv 与 fa_iv 交集的连通段数（即 FA 域内连续报警段数；包络互不接触故同一报警段在 fa_iv 内不拆段；另报报警状态时间占比 %）；分子分母同属 fa_iv",
        "fa_denom": "interval_hours(fa_iv)（与 C0/C1 同一干净间期分母）",
    },
    "S2A": {
        "tag": "S2A_sopIssue_cleanFA",
        "name_cn": "S2A 标准 SOP 发出时刻口径（干净间期误报分母）",
        "target_rule": "T_attr_k = [-35min, -5min] 扣除更早发作重叠 SOP 归因窗后、在测试流内的部分（唯一归因到最近未来发作）",
        "hit_rule": "原始报警段发出时刻 t_issue（段首窗末端时刻，因果可得时刻）预测 [t_issue+SPH, t_issue+SPH+SOP] 内有发作；存在归因到本次目标发作 k 的段即命中",
        "alarm_source": "官方原始报警段 ev0 的发出时刻集合 issue_ts = [e.t for e in ev0]（每原始段一个时刻，无 30min 发射抑制）",
        "fa_rule": "issue_ts 落入干净间期 fa_iv 的个数（中性 SIH 非目标非 fa_iv 区报警单独统计在 out_of_domain_count）",
        "fa_denom": "interval_hours(fa_iv)（与 C0/C1/C2 同一干净间期分母）",
    },
    "S2B": {
        "tag": "S2B_sopIssue_streamFA",
        "name_cn": "S2B 标准 SOP 发出时刻口径（测试流全域非豁免误报分母）",
        "target_rule": "与 S2A 完全相同（T_attr_mon）",
        "hit_rule": "与 S2A 完全相同（逐折命中布尔值与 S2A 恒等，脚本逐折硬断言）",
        "alarm_source": "与 S2A 完全相同的 issue_ts（官方 ev0 各原始段首窗末端时刻）",
        "fa_rule": "issue_ts 落入 false_domain_S2B = stream_iv − (所有发作 SOP 窗 ∪ 所有发作 SPH+发作期区间) 的个数（不丢弃 SIH 内过早报警；SOP/SPH/发作豁免区内的报警数单独列出）",
        "fa_denom": "interval_hours(false_domain_S2B)（分子与分母严格同一误报域，不做跨域错配率）",
    },
}


def _iv_sec(iv):
    return float(sum(float(b) - float(a) for a, b in merge_intervals(iv)))


def merge_touching(intervals, tol=1e-6):
    ivs = sorted((float(a), float(b)) for a, b in intervals if float(b) > float(a))
    out = []
    for a, b in ivs:
        if out and a <= out[-1][1] + tol:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(float(a), float(b)) for a, b in out]


def _finite_mean(vals):
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(sum(xs) / len(xs)) if xs else float("nan")


def _stream_from_npz(npz_path):
    with np.load(npz_path) as z:
        times = z["times"].astype(np.float64)
        t_start = z["t_start"].astype(np.float64)
        seg_raw = z["seg_id"].astype(np.int64)
        step = float(z["step_sec"])
        return {
            "times": times, "t_start": t_start, "step": step, "win": float(z["win_sec"]),
            "seg": contiguous_segment_ids(times, seg_raw, expected_dt=step),
            "pred_eval": z["pred_eval"].astype(np.float64),
            "pred_mc1": z["pred_mc1"].astype(np.float64),
            "pred_mcd": z["pred_mcd"].astype(np.float64),
            "pred_label": z["pred_label"].astype(np.int8),
            "onset": float(z["onset"]), "end": float(z["end"]),
        }


def _official_target_mask(x, target_iv):
    x = np.asarray(x, dtype=np.float64)
    m = np.zeros(x.shape, dtype=bool)
    for a, b in target_iv:
        m |= (x >= float(a) - 1e-6) & (x < float(b) - 1e-6)
    return m


def kofn_cond_mask(times, probs, k, n, threshold, seg_ids=None, expected_dt=15.0):
    """Exact per-window k-of-n boolean state; mirrors fix_common.kofn_alert_events lines 825-829."""
    times = np.asarray(times, dtype=np.float64)
    probs = np.asarray(probs, dtype=np.float64)
    seg = contiguous_segment_ids(times, seg_ids, expected_dt)
    cond_out = np.zeros(len(times), dtype=bool)
    k, n = int(k), int(n)
    if n <= 0:
        return cond_out
    for s in np.unique(seg):
        idx = np.flatnonzero(seg == s)
        ps = probs[idx]
        L = len(idx)
        if L >= n:
            b = (ps >= threshold).astype(np.int64)
            cs = np.concatenate(([0], np.cumsum(b)))
            cond_out[idx[n - 1:]] = (cs[n:] - cs[:-n]) >= k
    return cond_out


def window_mask_intervals(t_start, times, mask):
    iv = [(float(t_start[i]), float(times[i])) for i in np.flatnonzero(mask)]
    return merge_intervals(iv)


# ---------------- Point circle (proven concatenated-domain construction) ----------------

def _build_point_circle(domain_iv, target_iv, fa_iv, alert_times, ctx):
    dom = merge_intervals(domain_iv)
    fa_m = merge_intervals(fa_iv)
    cuts = set()
    for lst in (dom, target_iv, fa_m):
        for a, b in lst:
            fa, fb = float(a), float(b)
            cuts.update((fa - 1e-6, fa, fb - 1e-6, fb, fb + 1e-6))
    cuts = sorted(cuts)
    if len(cuts) < 2:
        raise ValueError("empty domain for point circle")
    segs = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] - cuts[i] > 1e-10]
    u_arr = np.array([s[0] for s in segs], dtype=np.float64)
    v_arr = np.array([s[1] for s in segs], dtype=np.float64)
    mids = 0.5 * (u_arr + v_arr)
    in_dom_mid = time_in_intervals(mids, dom)
    u_arr, v_arr, mids = u_arr[in_dom_mid], v_arr[in_dom_mid], mids[in_dom_mid]
    in_t_mid = _official_target_mask(mids, target_iv)
    in_f_mid = time_in_intervals(mids, fa_m)
    widths = v_arr - u_arr
    p_starts = np.concatenate([[0.0], np.cumsum(widths)[:-1]]) if len(widths) else np.empty(0)
    L = float(np.sum(widths))
    ar_all = np.asarray(sorted(float(x) for x in alert_times), dtype=np.float64)
    in_dom_al = time_in_intervals(ar_all, dom)
    ar_in = ar_all[in_dom_al]
    pidx = np.clip(np.searchsorted(u_arr, ar_in, side="right") - 1, 0, max(0, len(u_arr) - 1))
    rel = np.clip(ar_in - u_arr[pidx], 0.0, np.maximum(0.0, widths[pidx] - 1e-12)) if len(ar_in) else np.empty(0)
    a_arr = p_starts[pidx] + rel if len(ar_in) else np.empty(0, dtype=np.float64)
    assert len(a_arr) == len(ar_in)
    return {
        "L": L, "p_starts": p_starts, "p_is_target": in_t_mid, "p_is_fa": in_f_mid,
        "alerts": a_arr, "orig_u": u_arr, "fa_hours": interval_hours(fa_m), "ctx": ctx,
    }


def _score_point_circle(fc, d_vals):
    d = np.asarray(d_vals, dtype=np.float64)
    out_h = np.zeros(len(d), dtype=np.int64)
    out_fa = np.zeros(len(d), dtype=np.int64)
    L, ar, ps = fc["L"], fc["alerts"], fc["p_starts"]
    if L <= 0 or len(ar) == 0 or len(ps) == 0:
        return out_h, out_fa
    rot = np.mod(ar[None, :] + d[:, None], L)
    idx = np.clip(np.searchsorted(ps, rot, side="right") - 1, 0, len(ps) - 1)
    out_h = fc["p_is_target"][idx].any(axis=1).astype(np.int64)
    out_fa = fc["p_is_fa"][idx].sum(axis=1).astype(np.int64)
    return out_h, out_fa


def _point_direct_from_ts(ts, domain_iv, target_iv, false_domain):
    ts = np.asarray(ts, dtype=np.float64)
    in_dom = time_in_intervals(ts, domain_iv)
    ts_dom = ts[in_dom]
    tmask = _official_target_mask(ts_dom, target_iv) if len(ts_dom) else np.zeros(0, dtype=bool)
    hit = bool(tmask.any())
    n_fa = int(time_in_intervals(ts_dom, false_domain).sum()) if len(false_domain) and len(ts_dom) else 0
    ts_in_target = ts_dom[tmask]
    return hit, n_fa, ts_in_target, int(len(ts_dom)), int(len(ts) - len(ts_dom))


def verify_point_circle_direct(fc, d_vals, domain_iv, target_iv, false_domain):
    ar, ps, L = fc["alerts"], fc["p_starts"], fc["L"]
    h_c, fa_c = _score_point_circle(fc, d_vals)
    for si, d in enumerate(d_vals):
        rot = np.mod(ar + float(d), L)
        idx = np.clip(np.searchsorted(ps, rot, side="right") - 1, 0, len(ps) - 1)
        orig_x = fc["orig_u"][idx] + (rot - ps[idx])
        ref_h, ref_fa, _tt, _nd, _od = _point_direct_from_ts(orig_x, domain_iv, target_iv, false_domain)
        assert int(h_c[si]) == int(ref_h) and int(fa_c[si]) == int(ref_fa), (
            f"point circle vs direct mismatch at d={float(d):.9f}: {int(h_c[si])}/{int(fa_c[si])} vs {int(ref_h)}/{int(ref_fa)}")


# ---------------- Interval circle (pure pieces, seam-aware) ----------------

def _build_interval_circle(domain_iv, target_iv, false_domain, alarm_iv):
    dom = merge_intervals(domain_iv)
    t_dom = merge_intervals(intersect_intervals(dom, target_iv))
    f_dom = subtract_intervals(dom, t_dom)
    assert abs(_iv_sec(f_dom) - _iv_sec(false_domain)) < 1e-4, "false_domain mismatch vs domain minus target"
    pieces = sorted([(float(a), float(b), True) for a, b in t_dom] + [(float(a), float(b), False) for a, b in f_dom],
                    key=lambda x: (x[0], x[1]))
    pieces = [p for p in pieces if p[1] - p[0] > 1e-9]
    P = len(pieces)
    assert P >= 1, f"interval circle needs >=1 pure piece, got {P}"
    for i in range(P - 1):
        assert pieces[i][1] <= pieces[i + 1][0] + 1e-6, f"overlapping pieces at {i}: {pieces[i]} vs {pieces[i+1]}"
    u = np.array([p[0] for p in pieces], dtype=np.float64)
    w = np.array([p[1] - p[0] for p in pieces], dtype=np.float64)
    ps = np.concatenate([[0.0], np.cumsum(w)[:-1]]) if P > 0 else np.empty(0)
    L = float(w.sum())
    assert abs(L - _iv_sec(dom)) < 1e-4, f"piece partition width {L} != domain seconds {_iv_sec(dom)}"
    assert L > 0.0
    p_is_fa = np.array([not p[2] for p in pieces], dtype=bool)
    seam_join = np.zeros(P, dtype=bool)
    for i in range(P - 1):
        seam_join[i] = (pieces[i + 1][0] - pieces[i][1]) <= 1e-9
    seam_join[P - 1] = False

    al_dom = intersect_intervals(alarm_iv, dom)
    A = []
    for i in range(P):
        ui = float(u[i])
        p0 = float(ps[i])
        wi = float(w[i])
        for a, b in intersect_intervals(al_dom, [(pieces[i][0], pieces[i][1])]):
            x = p0 + (float(a) - ui)
            y = p0 + (float(b) - ui)
            x = max(p0, min(p0 + wi, x))
            y = max(p0, min(p0 + wi, y))
            if y - x > 1e-12:
                A.append((x, y))
    a_lo = np.array([x for x, _y in A], dtype=np.float64) if A else np.empty(0, dtype=np.float64)
    a_len = np.array([y - x for x, y in A], dtype=np.float64) if A else np.empty(0, dtype=np.float64)
    return {
        "L": L, "ps": ps, "pw": w, "u_arr": u, "p_is_fa": p_is_fa, "seam_join": seam_join,
        "A_lo": a_lo, "A_len": a_len, "A": A,
        "target_iv": t_dom, "false_domain": f_dom, "domain_iv": dom,
        "target_hours": interval_hours(t_dom), "fa_hours": interval_hours(f_dom),
    }


def _score_interval_circle(fc, d_vals):
    d = np.asarray(d_vals, dtype=np.float64)
    B = len(d)
    ps, pw, L = fc["ps"], fc["pw"], fc["L"]
    p_is_fa, seam_join = fc["p_is_fa"], fc["seam_join"]
    A_lo, A_len = fc["A_lo"], fc["A_len"]
    M = len(A_lo)
    if M == 0 or L <= 0 or B == 0:
        return (np.zeros(B, dtype=np.int64), np.zeros(B, dtype=np.int64),
                np.zeros(B, dtype=np.float64), np.zeros(B, dtype=np.float64))
    s1 = np.mod(A_lo[None, :] + d[:, None], L)
    e1u = s1 + A_len[None, :]
    lo = np.concatenate([s1, np.zeros_like(s1)], axis=1)
    hi = np.concatenate([np.minimum(e1u, L), np.maximum(e1u - L, 0.0)], axis=1)

    tgt_sec = np.zeros(B, dtype=np.float64)
    for i in np.flatnonzero(~p_is_fa):
        p0, p1 = float(ps[i]), float(ps[i] + pw[i])
        tgt_sec += np.maximum(0.0, np.minimum(hi, p1) - np.maximum(lo, p0)).sum(axis=1)

    fa_sec = np.zeros(B, dtype=np.float64)
    n_loc_list, tr_list, tl_list, fa_idx_list = [], [], [], []
    for i in np.flatnonzero(p_is_fa):
        p0, p1 = float(ps[i]), float(ps[i] + pw[i])
        c_lo = np.maximum(lo, p0)
        c_hi = np.minimum(hi, p1)
        valid = c_hi > c_lo + 1e-12
        fa_sec += np.where(valid, c_hi - c_lo, 0.0).sum(axis=1)
        lo_s = np.where(valid, c_lo, np.inf)
        order = np.argsort(lo_s, axis=1, kind="mergesort")
        lo_o = np.take_along_axis(lo_s, order, axis=1)
        hi_o = np.take_along_axis(np.where(valid, c_hi, -np.inf), order, axis=1)
        valid_o = np.take_along_axis(valid, order, axis=1)
        prev_max = np.concatenate([np.full((B, 1), -np.inf), np.maximum.accumulate(hi_o, axis=1)[:, :-1]], axis=1)
        n_loc_list.append((valid_o & (lo_o > prev_max + 1e-9)).sum(axis=1))
        tl_list.append(np.where(valid, c_lo, np.inf).min(axis=1) <= p0 + 1e-9)
        tr_list.append(np.where(valid, c_hi, -np.inf).max(axis=1) >= p1 - 1e-9)
        fa_idx_list.append(int(i))

    fa_ep = sum(n_loc_list, np.zeros(B, dtype=np.int64))
    for k in range(len(fa_idx_list) - 1):
        i0, i1 = fa_idx_list[k], fa_idx_list[k + 1]
        if i1 == i0 + 1 and seam_join[i0]:
            fa_ep = fa_ep - (tr_list[k] & tl_list[k + 1]).astype(np.int64)
    hit = (tgt_sec > 1e-6).astype(np.int64)
    return hit, fa_ep, fa_sec, tgt_sec


def _brute_interval_shift_orig(fc, d):
    ps, pw, u_arr, L = fc["ps"], fc["pw"], fc["u_arr"], fc["L"]
    s1 = np.mod(fc["A_lo"] + float(d), L) if len(fc["A_lo"]) else np.empty(0)
    e1u = s1 + fc["A_len"] if len(s1) else np.empty(0)
    lin = []
    for a, b in zip(s1.tolist(), np.minimum(e1u, L).tolist() if len(s1) else []):
        if b > a + 1e-12:
            lin.append((a, b))
    for a, b in zip(np.zeros(len(s1)).tolist(), np.maximum(e1u - L, 0.0).tolist() if len(s1) else []):
        if b > a + 1e-12:
            lin.append((a, b))
    orig = []
    for c, e in lin:
        for i in range(len(ps)):
            p0 = float(ps[i])
            lo = max(c, p0)
            hi = min(e, p0 + float(pw[i]))
            if hi > lo + 1e-12:
                orig.append((float(u_arr[i]) + (lo - p0), float(u_arr[i]) + (hi - p0)))
    return merge_intervals(orig)


def verify_interval_circle_against_direct(fc, cond_iv_full, d_vals):
    for si, d in enumerate(d_vals):
        d = float(d)
        h_c, fa_c, fsec_c, tsec_c = _score_interval_circle(fc, np.array([d], dtype=np.float64))
        orig_m = _brute_interval_shift_orig(fc, d)
        ref_fiv = merge_intervals(intersect_intervals(orig_m, fc["false_domain"]))
        ref_fe = len(ref_fiv)
        ref_fs = _iv_sec(ref_fiv)
        ref_ts = _iv_sec(intersect_intervals(orig_m, fc["target_iv"]))
        assert int(fa_c[0]) == ref_fe, f"interval circle fa_ep mismatch at d={d}: {int(fa_c[0])} vs {ref_fe}"
        assert abs(float(fsec_c[0]) - ref_fs) < 1e-4, f"interval circle fa_sec mismatch at d={d}: {fsec_c[0]} vs {ref_fs}"
        assert abs(float(tsec_c[0]) - ref_ts) < 1e-4, f"interval circle tgt_sec mismatch at d={d}: {tsec_c[0]} vs {ref_ts}"
        assert int(h_c[0]) == int(ref_ts > 1e-6), f"interval circle hit mismatch at d={d}"
        if d == 0.0:
            direct_ov = _iv_sec(intersect_intervals(cond_iv_full, fc["target_iv"]))
            direct_fiv = merge_intervals(intersect_intervals(cond_iv_full, fc["false_domain"]))
            assert abs(ref_ts - direct_ov) < 1e-4, f"d=0 unglue target sec != direct original: {ref_ts} vs {direct_ov}"
            assert ref_fe == len(direct_fiv), f"d=0 unglue fa_ep != direct original: {ref_fe} vs {len(direct_fiv)}"
            assert abs(ref_fs - _iv_sec(direct_fiv)) < 1e-4, "d=0 unglue fa_sec != direct original"


# ---------------- Random runners (B replicates, fold & patient phase-sharing scopes) ----------------

def _verify_point_models(models):
    rng_ver = np.random.default_rng(20261231)
    for mi, m in enumerate(models):
        fc = m["fc"]
        assert len(fc["p_starts"]) > 0 and fc["L"] > 0, f"empty point circle fold {mi}"
        assert abs(float(fc["fa_hours"]) - float(m["fa_hours"])) < 1e-6
        h0, f0 = _score_point_circle(fc, np.array([0.0]))
        assert int(h0[0]) == int(m["hit"]) and int(f0[0]) == int(m["fa"]), (
            f"point circle d=0 tie-out failed fold {mi}: ({h0[0]},{f0[0]}) vs ({m['hit']},{m['fa']})")
        test_d = list(rng_ver.uniform(0.0, fc["L"], size=7)) + [0.123456789012 * fc["L"]]
        verify_point_circle_direct(fc, test_d, m["domain_iv"], m["target_iv"], m["false_domain"])


def _verify_interval_models(models):
    rng_ver = np.random.default_rng(20261232)
    for mi, m in enumerate(models):
        fc = m["fc_iv"]
        assert fc["L"] > 0 and fc["target_hours"] >= 0 and fc["fa_hours"] > 0
        assert abs(float(fc["fa_hours"]) - float(m["fa_hours"])) < 1e-6
        h0, fa0, fs0, ts0 = _score_interval_circle(fc, np.array([0.0]))
        assert int(h0[0]) == int(m["hit"]) and int(fa0[0]) == int(m["fa_ep"]), (
            f"interval circle d=0 count mismatch fold {mi}: ({h0[0]},{fa0[0]}) vs ({m['hit']},{m['fa_ep']})")
        assert abs(float(fs0[0]) - float(m["fa_state_sec"])) < 1e-5
        assert abs(float(ts0[0]) - float(m["target_cov_sec"])) < 1e-5
        test_d = [0.0] + list(rng_ver.uniform(0.0, fc["L"], size=7)) + [0.123456789012 * fc["L"]]
        verify_interval_circle_against_direct(fc, m["cond_iv"], test_d)


def _macro_sn_from_hmatrix(H_all, pat_col_groups):
    # H_all: (B, n_folds) 0/1; pat_col_groups: list of column-index arrays per patient
    rates = np.stack([H_all[:, cols].mean(axis=1) for cols in pat_col_groups], axis=1)
    return rates.mean(axis=1)


def _make_point_random(models, n_rep, seed):
    obs_h = int(sum(int(m["hit"]) for m in models))
    obs_fa = int(sum(int(m["fa"]) for m in models))
    obs_fh = float(sum(float(m["fa_hours"]) for m in models))
    n_folds = len(models)
    pats = sorted({m["p"] for m in models})
    pat_col_groups = [np.array([mi for mi, m in enumerate(models) if m["p"] == p], dtype=np.int64) for p in pats]
    obs_macro = float(np.mean([float(sum(int(models[c]["hit"]) for c in cols) / len(cols)) for cols in pat_col_groups]))
    rng = np.random.default_rng(seed)
    scopes = {}
    for scope in ("fold", "patient"):
        B = int(n_rep)
        U = np.empty((B, n_folds), dtype=np.float64)
        if scope == "fold":
            U[:] = rng.random(size=(B, n_folds))
        else:
            pu = rng.random(size=(B, len(pats)))
            pmap = {p: i for i, p in enumerate(pats)}
            for mi, m in enumerate(models):
                U[:, mi] = pu[:, pmap[m["p"]]]
        H_all = np.empty((B, n_folds), dtype=np.int8)
        FA_all = np.empty((B, n_folds), dtype=np.int32)
        chunk = 200
        for b0 in range(0, B, chunk):
            b1 = min(B, b0 + chunk)
            hc = np.zeros((b1 - b0, n_folds), dtype=np.int8)
            fac = np.zeros((b1 - b0, n_folds), dtype=np.int32)
            for mi, m in enumerate(models):
                hh, ff = _score_point_circle(m["fc"], U[b0:b1, mi] * m["fc"]["L"])
                hc[:, mi] = hh
                fac[:, mi] = ff
            H_all[b0:b1] = hc
            FA_all[b0:b1] = fac
        nh = H_all.sum(axis=1).astype(np.int64)
        nfa = FA_all.sum(axis=1).astype(np.int64)
        macro_b = _macro_sn_from_hmatrix(H_all, pat_col_groups)
        n_ge = int(np.sum(nh >= obs_h))
        n_le = int(np.sum(nh <= obs_h))
        p_up = (1.0 + n_ge) / float(B + 1)
        scopes[scope] = {
            "obs_hits": obs_h, "n_targets": int(n_folds),
            "obs_sn_micro": obs_h / float(n_folds), "obs_sn_macro": obs_macro,
            "null_expected_hits": float(nh.mean()), "null_expected_sn_micro": float(nh.mean()) / float(n_folds),
            "null_expected_sn_macro": float(macro_b.mean()),
            "p_upper_better_than_random": p_up,
            "p_upper_formatted": (f"<={1.0/(B+1):.4g}" if n_ge == 0 else f"{p_up:.4g}"),
            "p_lower_worse_than_random": (1.0 + n_le) / float(B + 1),
            "obs_fa": obs_fa, "fixed_false_hours": obs_fh,
            "obs_far_per_h": (obs_fa / obs_fh) if obs_fh > 0 else float("nan"),
            "null_mean_fa": float(nfa.mean()),
            "null_mean_far_per_h": (float(nfa.mean()) / obs_fh) if obs_fh > 0 else float("nan"),
            "null_fa_q025": float(np.quantile(nfa, 0.025)),
            "null_fa_q975": float(np.quantile(nfa, 0.975)),
        }
    return scopes, {"obs_hits": obs_h, "obs_fa": obs_fa, "obs_false_hours": obs_fh}


def _make_interval_random(models, n_rep, seed):
    obs_h = int(sum(int(m["hit"]) for m in models))
    obs_fa = int(sum(int(m["fa_ep"]) for m in models))
    obs_fh = float(sum(float(m["fa_hours"]) for m in models))
    obs_tsec_denom = float(sum(float(m["fa_state_sec_denom"]) for m in models))
    obs_tsec = float(sum(float(m["fa_state_sec"]) for m in models))
    n_folds = len(models)
    pats = sorted({m["p"] for m in models})
    pat_col_groups = [np.array([mi for mi, m in enumerate(models) if m["p"] == p], dtype=np.int64) for p in pats]
    obs_macro = float(np.mean([float(sum(int(models[c]["hit"]) for c in cols) / len(cols)) for cols in pat_col_groups]))
    rng = np.random.default_rng(seed)
    scopes = {}
    for scope in ("fold", "patient"):
        B = int(n_rep)
        U = np.empty((B, n_folds), dtype=np.float64)
        if scope == "fold":
            U[:] = rng.random(size=(B, n_folds))
        else:
            pu = rng.random(size=(B, len(pats)))
            pmap = {p: i for i, p in enumerate(pats)}
            for mi, m in enumerate(models):
                U[:, mi] = pu[:, pmap[m["p"]]]
        H_all = np.empty((B, n_folds), dtype=np.int8)
        FA_all = np.empty((B, n_folds), dtype=np.int32)
        FSEC_all = np.empty((B, n_folds), dtype=np.float64)
        chunk = 200
        for b0 in range(0, B, chunk):
            b1 = min(B, b0 + chunk)
            hc = np.zeros((b1 - b0, n_folds), dtype=np.int8)
            fac = np.zeros((b1 - b0, n_folds), dtype=np.int32)
            fsc = np.zeros((b1 - b0, n_folds), dtype=np.float64)
            for mi, m in enumerate(models):
                h, fep, fs, _ts = _score_interval_circle(m["fc_iv"], U[b0:b1, mi] * m["fc_iv"]["L"])
                hc[:, mi] = h
                fac[:, mi] = fep
                fsc[:, mi] = fs
            H_all[b0:b1] = hc
            FA_all[b0:b1] = fac
            FSEC_all[b0:b1] = fsc
        nh = H_all.sum(axis=1).astype(np.int64)
        nfa = FA_all.sum(axis=1).astype(np.int64)
        tsec_b = FSEC_all.sum(axis=1)
        macro_b = _macro_sn_from_hmatrix(H_all, pat_col_groups)
        n_ge = int(np.sum(nh >= obs_h))
        n_le = int(np.sum(nh <= obs_h))
        p_up = (1.0 + n_ge) / float(B + 1)
        scopes[scope] = {
            "obs_hits": obs_h, "n_targets": int(n_folds),
            "obs_sn_micro": obs_h / float(n_folds), "obs_sn_macro": obs_macro,
            "null_expected_hits": float(nh.mean()), "null_expected_sn_micro": float(nh.mean()) / float(n_folds),
            "null_expected_sn_macro": float(macro_b.mean()),
            "p_upper_better_than_random": p_up,
            "p_upper_formatted": (f"<={1.0/(B+1):.4g}" if n_ge == 0 else f"{p_up:.4g}"),
            "p_lower_worse_than_random": (1.0 + n_le) / float(B + 1),
            "obs_fa": obs_fa, "fixed_false_hours": obs_fh,
            "obs_far_per_h": (obs_fa / obs_fh) if obs_fh > 0 else float("nan"),
            "null_mean_fa": float(nfa.mean()),
            "null_mean_far_per_h": (float(nfa.mean()) / obs_fh) if obs_fh > 0 else float("nan"),
            "null_fa_q025": float(np.quantile(nfa, 0.025)),
            "null_fa_q975": float(np.quantile(nfa, 0.975)),
            "obs_fa_time_pct": (100.0 * obs_tsec / obs_tsec_denom) if obs_tsec_denom > 0 else float("nan"),
            "null_mean_fa_time_pct": float((100.0 * tsec_b / obs_tsec_denom).mean()) if obs_tsec_denom > 0 else float("nan"),
        }
    return scopes, {"obs_hits": obs_h, "obs_fa": obs_fa, "obs_false_hours": obs_fh}


# ---------------- Convention scoring on one fold ----------------

def _score_point_conv(fctx, raw, conv):
    if conv == "C0":
        domain, target = fctx["d_old"], fctx["P_old"]
        false_domain = subtract_intervals(domain, target)
        ev = raw["ev"]
        r = eval_prediction_events(ev, domain, target, false_excluded_intervals=target)
        ts = np.array([float(e["t"]) for e in ev], dtype=np.float64)
        hit, n_fa, ts_hit, n_dom, n_out = _point_direct_from_ts(ts, domain, target, false_domain)
        assert hit == bool(r["hits"][0]) and n_fa == int(r["false_events"]), "direct point formula != official eval_prediction_events"
        fa_hours = float(r["false_hours"])
        assert abs(fa_hours - interval_hours(false_domain)) < 1e-9
        emitted_total = len(ts)
    elif conv == "C1":
        domain, target = fctx["d_lab"], fctx["P_lab"]
        false_domain = subtract_intervals(domain, target)
        ev = raw["ev"]
        r = eval_prediction_events(ev, domain, target, false_excluded_intervals=target)
        ts = np.array([float(e["t"]) for e in ev], dtype=np.float64)
        hit, n_fa, ts_hit, n_dom, n_out = _point_direct_from_ts(ts, domain, target, false_domain)
        assert hit == bool(r["hits"][0]) and n_fa == int(r["false_events"]), "C1 direct point formula != official eval_prediction_events"
        fa_hours = float(r["false_hours"])
        assert abs(fa_hours - interval_hours(false_domain)) < 1e-9
        emitted_total = len(ts)
    elif conv in ("S2A", "S2B"):
        ts = np.asarray(raw["issue_ts"], dtype=np.float64)
        target = fctx["T_attr_mon"]
        if conv == "S2A":
            domain = fctx["d_s2a"]
            false_domain = fctx["fd_s2a"]
        else:
            domain = fctx["stream_iv"]
            false_domain = fctx["fd_s2b"]
        hit, n_fa, ts_hit, n_dom, n_out = _point_direct_from_ts(ts, domain, target, false_domain)
        fa_hours = interval_hours(false_domain)
        emitted_total = len(ts)
    else:
        raise ValueError(conv)

    cond_iv = raw["cond_iv"]
    fa_state_sec = _iv_sec(intersect_intervals(cond_iv, false_domain))
    cov_target = fctx["P_old_mon"] if conv == "C0" else (fctx["P_lab_mon"] if conv == "C1" else fctx["T_attr_mon"])
    cov_sec = _iv_sec(intersect_intervals(cond_iv, cov_target))
    cov_denom = _iv_sec(cov_target)
    lead_min = float((fctx["s_k"] - float(np.min(ts_hit))) / 60.0) if hit and len(ts_hit) else float("nan")

    fc = _build_point_circle(domain, target, false_domain, ts, {"kind": "pred"})
    model_entry = {
        "p": fctx["p"], "k": fctx["k"], "fc": fc, "hit": int(hit), "fa": int(n_fa),
        "fa_hours": float(fa_hours), "domain_iv": domain, "target_iv": target, "false_domain": false_domain,
    }
    metrics = {
        "hit": int(hit), "n_targets": 1, "fa_count": int(n_fa), "fa_hours": float(fa_hours),
        "fa_state_sec": float(fa_state_sec), "target_cov_sec": float(cov_sec), "target_cov_denom_sec": float(cov_denom),
        "lead_before_onset_min": lead_min, "emitted_total": int(emitted_total),
        "out_of_domain_count": int(n_out),
    }
    return metrics, model_entry


def _score_C2(fctx, raw):
    cond_iv = raw["cond_iv"]
    target = fctx["P_lab_mon"]
    domain = fctx["d_c2"]
    false_domain = fctx["fd_c2"]
    ov = merge_intervals(intersect_intervals(cond_iv, target))
    ov_sec = _iv_sec(ov)
    hit = int(ov_sec > 1e-6)
    fa_segs = merge_intervals(intersect_intervals(cond_iv, false_domain))
    fa_ep = len(fa_segs)
    fa_sec = _iv_sec(fa_segs)
    fa_hours = interval_hours(false_domain)
    lead_min = float((fctx["s_k"] - float(ov[0][0])) / 60.0) if hit else float("nan")
    fc_iv = _build_interval_circle(domain, target, false_domain, cond_iv)
    model_entry = {
        "p": fctx["p"], "k": fctx["k"], "fc_iv": fc_iv, "hit": hit, "fa_ep": fa_ep,
        "fa_state_sec": fa_sec, "fa_state_sec_denom": float(fa_hours * 3600.0),
        "target_cov_sec": ov_sec, "fa_hours": float(fa_hours), "cond_iv": cond_iv,
    }
    metrics = {
        "hit": hit, "n_targets": 1, "fa_count": int(fa_ep), "fa_hours": float(fa_hours),
        "fa_state_sec": float(fa_sec), "target_cov_sec": float(ov_sec), "target_cov_denom_sec": float(_iv_sec(target)),
        "lead_before_onset_min": lead_min, "emitted_total": int(len(cond_iv)),
        "out_of_domain_count": None,
    }
    return metrics, model_entry


def score_convention(conv, fctx, raw):
    if conv in ("C0", "C1", "S2A", "S2B"):
        return _score_point_conv(fctx, raw, conv)
    if conv == "C2":
        return _score_C2(fctx, raw)
    raise ValueError(conv)


# ---------------- Aggregation over folds / patients ----------------

def summarize_fold_metrics(rows):
    n_folds = len(rows)
    assert n_folds > 0
    nt = int(sum(int(r["n_targets"]) for r in rows))
    hits = int(sum(int(r["hit"]) for r in rows))
    fa_cnt = int(sum(int(r["fa_count"]) for r in rows))
    fa_h = float(sum(float(r["fa_hours"]) for r in rows))
    fa_state_sec = float(sum(float(r["fa_state_sec"]) for r in rows))
    cov_sec = float(sum(float(r["target_cov_sec"]) for r in rows))
    cov_denom = float(sum(float(r["target_cov_denom_sec"]) for r in rows))
    pats = sorted({r["patient"] for r in rows})
    pat_out = {}
    p_sn_list, p_fpr_list = [], []
    for p in pats:
        pr = [r for r in rows if r["patient"] == p]
        p_nt = int(sum(int(r["n_targets"]) for r in pr))
        p_h = int(sum(int(r["hit"]) for r in pr))
        p_fa = int(sum(int(r["fa_count"]) for r in pr))
        p_fh = float(sum(float(r["fa_hours"]) for r in pr))
        p_fs = float(sum(float(r["fa_state_sec"]) for r in pr))
        sn_p = (p_h / p_nt) if p_nt else float("nan")
        fpr_p = (p_fa / p_fh) if p_fh > 0 else float("nan")
        p_sn_list.append(sn_p)
        if math.isfinite(fpr_p):
            p_fpr_list.append(fpr_p)
        pat_out[p] = {
            "patient": p, "n_folds": p_nt, "hits": p_h, "sn_pct": 100.0 * sn_p if math.isfinite(sn_p) else None,
            "fa_count": p_fa, "fa_hours": p_fh, "far_per_h": fpr_p,
            "state_time_pct": (100.0 * p_fs / (p_fh * 3600.0)) if p_fh > 0 else None,
        }
    ood_vals = [r["out_of_domain_count"] for r in rows if r["out_of_domain_count"] is not None]
    return {
        "folds": int(n_folds), "n_targets": nt, "hits": hits,
        "sn_fold_micro": (hits / nt) if nt else float("nan"),
        "sn_patient_macro": _finite_mean(p_sn_list),
        "fa_count": fa_cnt, "fa_hours": fa_h,
        "far_pooled_per_h": (fa_cnt / fa_h) if fa_h > 0 else float("nan"),
        "far_patient_macro_per_h": _finite_mean(p_fpr_list),
        "state_time_pct_pooled": (100.0 * fa_state_sec / (fa_h * 3600.0)) if fa_h > 0 else float("nan"),
        "target_cov_pct_pooled": (100.0 * cov_sec / cov_denom) if cov_denom > 0 else float("nan"),
        "target_cov_pct_macro": _finite_mean([100.0 * r["target_cov_sec"] / r["target_cov_denom_sec"] if r["target_cov_denom_sec"] > 0 else float("nan") for r in rows]),
        "lead_before_onset_min_mean": _finite_mean([r["lead_before_onset_min"] for r in rows]),
        "folds_with_lead": int(sum(1 for r in rows if math.isfinite(float(r["lead_before_onset_min"])))),
        "emitted_total_sum": int(sum(int(r["emitted_total"]) for r in rows)),
        "out_of_domain_count_sum": (int(sum(ood_vals)) if len(ood_vals) == n_folds else None),
        "per_patient": pat_out,
    }


# ---------------- OOF calibration (exact v4 LOO rule structure, per convention) ----------------

def select_oof_for_fold(other_metrics_list, grid, calib_target_far, default_thr=0.5):
    rows_c = []
    for th in grid:
        vals = other_metrics_list[th]
        h_s = sum(v[0] for v in vals)
        fa_s = sum(v[1] for v in vals)
        fh_s = sum(v[2] for v in vals)
        nt_s = sum(v[3] for v in vals)
        sn_o = h_s / nt_s if nt_s else 0.0
        far_o = fa_s / fh_s if fh_s > 0 else (0.0 if fa_s == 0 else float("inf"))
        rows_c.append({"threshold": float(th), "other_fold_sn": sn_o, "other_fold_far_pooled": far_o})
    ok_rows = [r for r in rows_c if r["other_fold_far_pooled"] <= float(calib_target_far)]
    pool_r = ok_rows if ok_rows else rows_c
    chosen = max(pool_r, key=lambda r: (r["other_fold_sn"], -r["other_fold_far_pooled"], -abs(r["threshold"] - float(default_thr))))
    return float(chosen["threshold"]), bool(ok_rows)


def compute_conv_oof(conv, folds_by_p, per_fold_at_grid, grid, calib_target_far):
    thr_map, info_map = {}, {}
    for p, keys in folds_by_p.items():
        for key in keys:
            other_keys = [k2 for k2 in keys if k2 != key]
            if not other_keys:
                thr_map[key] = 0.5
                info_map[key] = {"fallback_no_other_folds": True, "chosen": 0.5, "target_met": False}
                continue
            other_vals = {
                th: [per_fold_at_grid[th][k2][:4] for k2 in other_keys] for th in grid
            }
            chosen, target_met = select_oof_for_fold(other_vals, grid, calib_target_far, default_thr=0.5)
            thr_map[key] = chosen
            info_map[key] = {"fallback_no_other_folds": False, "chosen": chosen, "target_met": target_met}
    return thr_map, info_map


# ---------------- Self test ----------------

def _self_test():
    rng = np.random.default_rng(42)
    # 1. cond mask vs official ev0 runs on streams WITH 2s/7s micro-gaps (17s/22s window-end spacing <=22.5s)
    n_cond_checks = 0
    micro_gap_seen = 0
    for trial in range(30):
        n = int(rng.integers(5, 400))
        step = 15.0
        ts = np.arange(n, dtype=np.float64) * step
        for _ in range(int(rng.integers(2, 8))):
            pos = int(rng.integers(1, max(2, n)))
            ts[pos:] += float(rng.choice([2.0, 7.0, 30.0, 120.0, 600.0]))
        if np.any(np.isin(np.round(np.diff(ts), 3), [17.0, 22.0])):
            micro_gap_seen += 1
        t0 = ts - step
        seg_c = contiguous_segment_ids(ts, None, expected_dt=step)
        st_syn = {"times": ts, "t_start": t0, "win": step, "step": step, "seg": seg_c}
        for k, nn in ((1, 1), (2, 3), (8, 10), (3, 5)):
            probs = np.clip(rng.normal(0.5, 0.35, size=n), 0.0, 1.0)
            raw = _verify_cond_against_official(st_syn, probs, k, nn, 0.5, 1800.0)
            assert raw["ev0_count"] == len(raw["cond_iv"]) and raw["issue_ts"] == sorted(raw["issue_ts"])
            n_cond_checks += 1
    assert micro_gap_seen >= 20, f"self-test failed to generate micro-gap spacing cases ({micro_gap_seen})"

    # 2. OOF selector pure logic
    grid = [0.3, 0.5, 0.7]
    other_vals = {
        0.3: [(9, 9, 90.0, 10), (5, 10, 100.0, 10)],
        0.5: [(8, 10, 95.0, 10), (6, 10, 100.0, 10)],
        0.7: [(4, 10, 95.0, 10), (3, 10, 100.0, 10)],
    }
    # at 0.3 pooled FAR = 14/190 = 0.0737 <= 0.1, SN=14/20=0.7 (highest Sn & lowest FAR) -> pick 0.3
    ch, ok = select_oof_for_fold(other_vals, grid, 0.1)
    assert ch == 0.3 and ok
    # strict target 0.05 -> no ok rows -> fallback best SN among all = 0.3 (SN .7, FAR .0737)
    ch2, ok2 = select_oof_for_fold(other_vals, grid, 0.05)
    assert ch2 == 0.3 and (not ok2)

    # 3. Point circle random on synthetic multi-piece targets & S2B-like false domain
    p_models = []
    for p in ("chbA", "A2", "B1"):
        for k in range(3):
            dom = [(0.0, 900.0), (1200.0, 2400.0)]
            target = [(60.0, 210.0), (1300.0, 1420.0)]  # multi-piece target!
            fd = subtract_intervals(dom, merge_intervals([(0.0, 300.0), (1200.0, 1500.0), (50.0, 70.0)]))
            dom_use = merge_intervals(target + fd)
            fd = subtract_intervals(dom_use, target)
            ts = sorted(rng.uniform(0, 2400, size=12).tolist())
            ts = [x for x in ts if time_in_intervals(np.array([x]), dom_use)[0]]
            hit, fa_n, _tt, _nd, _od = _point_direct_from_ts(ts, dom_use, target, fd)
            fc = _build_point_circle(dom_use, target, fd, ts, {"kind": "pred"})
            p_models.append({"p": p, "k": k, "fc": fc, "hit": int(hit), "fa": int(fa_n), "fa_hours": interval_hours(fd),
                             "domain_iv": dom_use, "target_iv": target, "false_domain": fd})
    _verify_point_models(p_models)
    ps_sc, ps_obs = _make_point_random(p_models, 300, 123)
    assert ps_obs["obs_hits"] == sum(m["hit"] for m in p_models) and ps_sc["fold"]["n_targets"] == len(p_models)
    assert 0.0 < ps_sc["fold"]["p_upper_better_than_random"] <= 1.0

    # 3b. Unobservable-target unit cases: point target outside domain; interval target_iv == []
    unobs_dom = [(0.0, 500.0), (700.0, 1200.0)]
    unobs_tgt = [(3000.0, 4500.0)]
    unobs_fd = list(unobs_dom)
    uts = [50.0, 800.0, 900.0, 1100.0]
    uh, ufa, _tt, _nd, _od = _point_direct_from_ts(uts, unobs_dom, unobs_tgt, unobs_fd)
    assert (not uh) and ufa == 4
    ufc = _build_point_circle(unobs_dom, unobs_tgt, unobs_fd, uts, {"kind": "pred"})
    h0u, _f0u = _score_point_circle(ufc, np.array([0.0, 123.4, 999.9]))
    assert int(h0u.sum()) == 0 and int(ufc["p_is_target"].sum()) == 0
    verify_point_circle_direct(ufc, [0.0, 0.123, 55.5, 800.2], unobs_dom, unobs_tgt, unobs_fd)

    ufc_iv = _build_interval_circle(unobs_dom, [], unobs_dom, [(10.0, 200.0), (800.0, 950.0)])
    verify_interval_circle_against_direct(ufc_iv, [(10.0, 200.0), (800.0, 950.0)], [0.0, 13.7, 800.0])
    hu0, _fa_u, _fs_u, ts_u = _score_interval_circle(ufc_iv, np.array([0.0, 200.0]))
    assert int(hu0.sum()) == 0 and float(ts_u.sum()) == 0.0

    # 4. Interval circle fuzz vs brute unglue and vs direct original cond_iv at d=0 (incl empty cond, excised seams)
    iv_checks = 0
    for trial in range(25):
        t = 1000.0
        dom_raw = []
        for _ in range(int(rng.integers(2, 6))):
            ln = float(rng.uniform(300, 2500))
            dom_raw.append((t, t + ln))
            t += ln + float(rng.choice([0.0, 300.0, 1500.0]))
        dom = merge_intervals(dom_raw)
        target_sub = []
        for a, b in dom:
            x = a
            while x < b - 80:
                ln = min(float(rng.uniform(90, 700)), b - x)
                target_sub.append((x, x + ln))
                x += ln + float(rng.choice([0.0, 150.0, 400.0]))
        target_iv = intersect_intervals(dom, merge_intervals(target_sub))
        false_domain = subtract_intervals(dom, target_iv)
        domain_iv = merge_intervals(target_iv + false_domain)
        cond_iv = []
        if trial % 6 != 5:  # every 6th trial -> empty cond_iv (M=0 case)
            x = dom[0][0]
            while x < dom[-1][1]:
                st = x + float(rng.uniform(0, 400))
                ln = float(rng.uniform(20, 1800))
                cond_iv.append((st, st + ln))
                x = st + ln + float(rng.uniform(0, 250))
        cond_iv = intersect_intervals(cond_iv, domain_iv)
        fc_iv = _build_interval_circle(domain_iv, target_iv, false_domain, cond_iv)
        h0, fa0, fs0, ts0 = _score_interval_circle(fc_iv, np.array([0.0]))
        assert int(fa0[0]) == len(merge_intervals(intersect_intervals(cond_iv, fc_iv["false_domain"])))
        assert abs(float(fs0[0]) - _iv_sec(intersect_intervals(cond_iv, fc_iv["false_domain"]))) < 1e-5
        assert abs(float(ts0[0]) - _iv_sec(intersect_intervals(cond_iv, fc_iv["target_iv"]))) < 1e-5
        ds = [0.0] + rng.uniform(0, fc_iv["L"], size=10).tolist()
        verify_interval_circle_against_direct(fc_iv, cond_iv, ds)
        iv_checks += len(ds)
    # targeted excised seam case
    fc_seam = _build_interval_circle(
        [(0.0, 600.0), (800.0, 1200.0), (1400.0, 1700.0)], [(1400.0, 1700.0)], [(0.0, 600.0), (800.0, 1200.0)],
        [(500.0, 600.0), (800.0, 900.0), (1300.0, 1350.0)])
    verify_interval_circle_against_direct(fc_seam, [(500.0, 600.0), (800.0, 900.0), (1300.0, 1350.0)], [0.0, 17.3, 499.1, 1499.2])
    assert int(_score_interval_circle(fc_seam, np.array([0.0]))[1][0]) == 2

    # 5. Interval random end-to-end on tiny models
    i_models = []
    for j in range(6):
        cond_iv = [(float(j) * 2000.0 + 10.0, float(j) * 2000.0 + 500.0), (float(j) * 2000.0 + 900.0, float(j) * 2000.0 + 1100.0)]
        base = float(j) * 2000.0
        fc_iv = _build_interval_circle([(base, base + 1600.0)], [(base + 100.0, base + 400.0)],
                                       [(base, base + 100.0), (base + 400.0, base + 1600.0)], cond_iv)
        h, fa, fs, ts = _score_interval_circle(fc_iv, np.array([0.0]))
        i_models.append({"p": f"p{j//2}", "k": j % 2, "fc_iv": fc_iv, "hit": int(h[0]), "fa_ep": int(fa[0]),
                         "fa_state_sec": float(fs[0]), "fa_state_sec_denom": float(fc_iv["fa_hours"] * 3600.0),
                         "target_cov_sec": float(ts[0]), "fa_hours": float(fc_iv["fa_hours"]), "cond_iv": cond_iv})
    _verify_interval_models(i_models)
    is_sc, is_obs = _make_interval_random(i_models, 200, 99)
    assert is_sc["fold"]["n_targets"] == 6 and "null_mean_fa_time_pct" in is_sc["patient"]

    # 6. Aggregation smoke + FULL end-to-end synthetic run_pipeline dry-run (npz/meta/summary -> zip & review copy)
    fake_rows = [
        {"patient": p, "hit": i % 2, "n_targets": 1, "fa_count": i, "fa_hours": 10.0, "fa_state_sec": 60.0,
         "target_cov_sec": 300.0, "target_cov_denom_sec": 1800.0, "lead_before_onset_min": 15.0,
         "emitted_total": 5, "out_of_domain_count": (2 if i % 3 else None)}
        for i, p in enumerate(["chb01", "chb01", "chb02", "chb02"])
    ]
    sm = summarize_fold_metrics(fake_rows)
    assert sm["folds"] == 4 and sm["n_targets"] == 4 and sm["out_of_domain_count_sum"] is None

    with tempfile.TemporaryDirectory(prefix="rescore_e2e_") as td:
        root = Path(td)
        run_dir, cache_root, out_dir = root / "run", root / "cache", root / "out"
        (run_dir / "folds").mkdir(parents=True)
        rng2 = np.random.default_rng(777)
        pats = ["chb01", "chb02"]
        offsets = [6.0 * 3600.0, 6.0 * 3600.0 + 1200.0, 11.0 * 3600.0, 16.0 * 3600.0]
        all_paths = {}
        for pi, p in enumerate(pats):
            b_rec = 1700000000.0 + pi * 10000000.0
            seiz = [[b_rec + off, b_rec + off + 120.0] for off in offsets]
            cdir = cache_root / p
            cdir.mkdir(parents=True)
            (cdir / "meta.json").write_text(json.dumps({
                "patient": p, "unit": "uV", "storage_dtype": "float16",
                "files": [{"file": "synth.edf", "abs_start": b_rec, "n_samples": int(20 * 3600 * 256)}],
                "all_global_seizures_abs": seiz,
            }), encoding="utf-8")
            t_start = b_rec + np.arange(4800, dtype=np.float64) * 15.0
            times = t_start + 15.0
            pos_mask = np.zeros(len(times), dtype=bool)
            for s, _e in seiz:
                pos_mask |= (t_start >= s - 2100.0) & (t_start < s - 300.0)
            fa_spike = (~pos_mask) & (rng2.random(len(times)) < 0.015)
            p_mc = np.where(pos_mask, 0.85, np.where(fa_spike, 0.93, np.clip(rng2.normal(0.08, 0.03, len(times)), 0.01, 0.99))).astype(np.float64)
            p_ev = np.where(pos_mask, 0.80, np.where(fa_spike, 0.91, np.clip(rng2.normal(0.10, 0.04, len(times)), 0.01, 0.99))).astype(np.float64)
            p_md = np.where(pos_mask, 0.78, np.where(fa_spike, 0.90, np.clip(rng2.normal(0.12, 0.04, len(times)), 0.01, 0.99))).astype(np.float64)
            seg_id = np.zeros(len(times), dtype=np.int64)
            for k in range(3):
                s_k, e_k = seiz[k]
                npz_p = run_dir / "folds" / f"{p}_k{k:03d}.npz"
                if p == "chb02" and k == 2:
                    # Simulate LOSO train-candidate purge removing ALL windows of target window (unobservable target)
                    keep = (t_start < s_k - 2400.0) | (t_start >= s_k + 300.0)
                    np.savez(npz_p, times=times[keep], t_start=t_start[keep], seg_id=seg_id[keep], step_sec=15.0, win_sec=15.0,
                             pred_mc1=p_mc[keep], pred_eval=p_ev[keep], pred_mcd=p_md[keep], pred_label=np.zeros(int(keep.sum()), dtype=np.int8),
                             onset=float(s_k), end=float(e_k), heldout=k)
                else:
                    np.savez(npz_p, times=times, t_start=t_start, seg_id=seg_id, step_sec=15.0, win_sec=15.0,
                             pred_mc1=p_mc, pred_eval=p_ev, pred_mcd=p_md, pred_label=np.zeros(len(times), dtype=np.int8),
                             onset=float(s_k), end=float(e_k), heldout=k)
                (run_dir / "folds" / f"{p}_k{k:03d}.json").write_text(json.dumps({"heldout": k, "npz": str(npz_p)}), encoding="utf-8")
                all_paths[(p, k)] = npz_p

        mnames = ["base_eval", "mcd_t5", "mmcd_causal_mc", "mmcd_paper_mc", "mmcd_causal_eval", "mmcd_paper_eval"]
        cal_json = {}
        systems = {"fixed": {}, "calibrate_oof": {}}
        for tmode in ("fixed", "calibrate_oof"):
            for mname in mnames:
                per_p = {}
                tot_h = tot_nt = tot_fa = 0
                tot_fh = 0.0
                for p in pats:
                    s_dat = json.loads((cache_root / p / "meta.json").read_text(encoding="utf-8"))
                    sih_all = merge_touching([(float(s) - 14400.0, float(e) + 14400.0) for s, e in s_dat["all_global_seizures_abs"]])
                    p_h = p_fa = 0
                    p_fh = 0.0
                    n_f = 0
                    for k in range(3):
                        with np.load(all_paths[(p, k)]) as z:
                            st = _stream_from_npz(all_paths[(p, k)])
                            s_k = float(z["onset"])
                        if mname == "base_eval":
                            pr = st["pred_eval"]
                        elif mname == "mcd_t5":
                            pr = st["pred_mcd"]
                        elif mname == "mmcd_causal_mc":
                            pr = apply_mmcd(st["pred_mc1"], st["seg"], D=2, causal=True)
                        elif mname == "mmcd_paper_mc":
                            pr = apply_mmcd(st["pred_mc1"], st["seg"], D=2, causal=False)
                        elif mname == "mmcd_causal_eval":
                            pr = apply_mmcd(st["pred_eval"], st["seg"], D=2, causal=True)
                        else:
                            pr = apply_mmcd(st["pred_eval"], st["seg"], D=2, causal=False)
                        thr = 0.5 if tmode == "fixed" else 0.6
                        if tmode == "calibrate_oof":
                            cal_json.setdefault(f"calibrate_oof__{mname}", {})[f"{p}_k{k:03d}"] = {"chosen": 0.6}
                        ev = kofn_alert_events(st["times"], pr, 2, 3, thr, refractory=1800.0, seg_ids=st["seg"], expected_dt=15.0)
                        st_iv = merge_touching(list(zip(st["t_start"].tolist(), st["times"].tolist())))
                        fa_iv = subtract_intervals(st_iv, sih_all)
                        t_old = [(s_k - 1800.0, s_k - 300.0)]
                        d_old = merge_touching(intersect_intervals(st_iv, t_old) + fa_iv)
                        r = eval_prediction_events(ev, d_old, t_old, false_excluded_intervals=t_old)
                        p_h += int(r["n_hits"])
                        p_fa += int(r["false_events"])
                        p_fh += float(r["false_hours"])
                        tot_h += int(r["n_hits"])
                        tot_nt += int(r["n_targets"])
                        tot_fa += int(r["false_events"])
                        tot_fh += float(r["false_hours"])
                        n_f += 1
                    per_p[p] = {"patient": p, "n_folds": n_f, "hits": p_h, "sn_patient": p_h / float(n_f),
                                "fpr_patient_pooled_per_h": (p_fa / p_fh if p_fh > 0 else float("nan"))}
                systems[tmode][mname] = {
                    "folds": tot_nt, "hits": tot_h, "false_events_clean_interictal": tot_fa,
                    "false_hours_clean_interictal": tot_fh, "sn_fold_micro": tot_h / float(tot_nt),
                    "sn_patient_macro": sum(per_p[p]["sn_patient"] for p in pats) / len(pats),
                    "fpr_pooled_per_h": tot_fa / tot_fh,
                    "fpr_patient_macro_per_h": sum(per_p[p]["fpr_patient_pooled_per_h"] for p in pats) / len(pats),
                    "per_patient": per_p,
                }
        summary_syn = {
            "sop_mode": "fixed", "total_folds": 6, "allow_partial": False,
            "label_config": {"sop_sec": 1800.0, "sph_sec": 300.0, "sih_sec": 14400.0, "preictal_def": "[onset-SPH-SOP, onset-SPH]"},
            "k_of_n": [2, 3], "refractory_sec": 1800.0, "step_sec": 15.0, "win_sec": 15.0, "mmcd_D": 2,
            "patients_requested": pats, "systems": systems,
        }
        (run_dir / "summary.json").write_text(json.dumps(summary_syn), encoding="utf-8")
        (run_dir / "threshold_calibration_oof.json").write_text(json.dumps(cal_json), encoding="utf-8")
        ns = argparse.Namespace(run_dir=str(run_dir), cache_root=str(cache_root), out=str(out_dir),
                                n_rep=80, seed=123, expect_folds=6, threshold_grid="0.2,0.5,0.8",
                                calib_target_far=100.0, anchor_c0=None, anchor_c1=None, anchor_diagb=None)
        run_pipeline(ns)
        zp = out_dir / "repnet_v4_rescore_review.zip"
        assert zp.exists() and zp.stat().st_size > 1000
        rev_zip = Path(os.environ["FIX_REVIEW_DIR"]) / "repnet_v4_rescore_review.zip"
        assert rev_zip.exists() and rev_zip.stat().st_size > 1000
        loaded = json.loads((out_dir / "rescore_conventions_summary.json").read_text(encoding="utf-8"))
        assert len(loaded["jobs"]) == 25 and len(loaded["c0_summary_tieouts"]) == 12
        tot_fa_sum = sum(jb["obs"]["fa_count"] for jb in loaded["jobs"])
        assert tot_fa_sum > 0, "synthetic fixture should produce non-zero FA across jobs to exercise FA branches"
        assert loaded["target_observability"]["P_old_mon_zero_keys"] == ["chb02_k002"]
        assert loaded["target_observability"]["P_lab_mon_zero_keys"] == ["chb02_k002"]
        for cv in CONVENTIONS:
            jb = next(j for j in loaded["jobs"] if j["conv"] == cv and j["job_label"] == "fixed0.5/mmcd_causal_mc")
            assert jb["obs"]["folds"] == 6 and jb["obs"]["n_targets"] == 6
            assert jb["observable_folds"] == 5 and jb["unobservable_fold_keys"] == ["chb02_k002"], (cv, jb["unobservable_fold_keys"])
            assert jb["obs_observable"]["folds"] == 5 and jb["obs_observable"]["n_targets"] == 5
            assert jb["random_observable"] is not None and jb["random_observable"]["fold"]["n_targets"] == 5

    print(f"SELF-TEST PASSED (cond checks={n_cond_checks}, interval fuzz shift checks={iv_checks}+4, end-to-end 6-fold synthetic pipeline->zip+review OK)", flush=True)


# ---------------- Main pipeline ----------------

def build_fold_contexts(summary, run_dir, cache_root, expect_folds):
    assert summary["sop_mode"] == "fixed", f"expect fixed SOP mode, got {summary['sop_mode']}"
    assert int(summary["total_folds"]) == int(expect_folds) and not summary["allow_partial"], (
        f"expect complete {expect_folds}-fold non-pilot summary")
    lc = summary["label_config"]
    sph_c, sop_c, sih_c = float(lc["sph_sec"]), float(lc["sop_sec"]), float(lc["sih_sec"])
    k_pred, n_pred = int(summary["k_of_n"][0]), int(summary["k_of_n"][1])
    refractory = float(summary["refractory_sec"])
    step_ref = float(summary["step_sec"])

    patients = list(summary["patients_requested"])
    meta_by_pat = {p: load_clean_cache_meta(Path(cache_root) / p) for p in patients}
    contexts = []
    folds_by_p = {p: [] for p in patients}

    for p in patients:
        ref_pat = summary["systems"]["fixed"]["mmcd_causal_mc"]["per_patient"][p]
        fjs = sorted((Path(run_dir) / "folds").glob(f"{p}_k*.json"))
        assert len(fjs) == int(ref_pat["n_folds"]), f"{p}: found {len(fjs)} fold jsons, summary says {ref_pat['n_folds']}"
        seiz_all = meta_by_pat[p]["all_global_seizures_abs"]
        all_sih = merge_touching([(float(s) - sih_c, float(e) + sih_c) for s, e in seiz_all])
        all_sop_win = merge_touching([(float(s) - sph_c - sop_c, float(s) - sph_c) for s, _ in seiz_all])
        all_sph_ict = merge_touching([(float(s) - sph_c, float(e)) for s, e in seiz_all])

        for fj_path in fjs:
            fj = json.loads(fj_path.read_text(encoding="utf-8"))
            k = int(fj["heldout"])
            st = _stream_from_npz(fj["npz"])
            assert abs(st["win"] - st["step"]) < 1e-6 and abs(st["step"] - step_ref) < 1e-6
            assert len(st["times"]) > 0
            s_k = float(st["onset"])

            stream_iv = merge_touching(list(zip(st["t_start"].tolist(), st["times"].tolist())))
            fa_iv = subtract_intervals(stream_iv, all_sih)

            P_old = [(s_k - sop_c, s_k - sph_c)]
            P_lab = [(s_k - sph_c - sop_c, s_k - sph_c)]
            d_old = merge_touching(intersect_intervals(stream_iv, P_old) + fa_iv)
            d_lab = merge_touching(intersect_intervals(stream_iv, P_lab) + fa_iv)
            P_old_mon = intersect_intervals(stream_iv, P_old)
            P_lab_mon = intersect_intervals(stream_iv, P_lab)
            d_c2 = merge_intervals(P_lab_mon + fa_iv)
            fd_c2 = subtract_intervals(d_c2, P_lab_mon)

            prev_sop = [(float(s) - sph_c - sop_c, float(s) - sph_c) for s, _ in seiz_all if float(s) < s_k - 1e-6]
            T_attr_k = merge_touching(subtract_intervals(P_lab, prev_sop))
            T_attr_mon = intersect_intervals(stream_iv, T_attr_k)
            d_s2a = merge_touching(intersect_intervals(stream_iv, T_attr_mon) + fa_iv)
            fd_s2a = subtract_intervals(d_s2a, T_attr_mon)
            fd_s2b = subtract_intervals(stream_iv, merge_touching(all_sop_win + all_sph_ict))

            # Runtime guards on every fold BEFORE any randomization:
            # Domains & FA hours must be positive; monitored target coverage may legitimately be 0
            # when LOSO train-candidate overlap purge removed all windows of this target window.
            for nm, iv in (("stream_iv", stream_iv), ("fa_iv", fa_iv), ("fd_s2b", fd_s2b)):
                assert _iv_sec(iv) > 1e-6, f"{p} k={k}: empty/zero guard on {nm}"
            assert _iv_sec(subtract_intervals(T_attr_k, P_lab)) < 1e-5, f"{p} k={k}: T_attr not subset of P_lab"
            assert abs(_iv_sec(fd_s2a) - _iv_sec(fa_iv)) < 1e-5, f"{p} k={k}: S2A false domain != fa_iv"
            assert abs(_iv_sec(fd_c2) - _iv_sec(fa_iv)) < 1e-5, f"{p} k={k}: C2 false domain != fa_iv"
            assert abs(_iv_sec(d_old) - (_iv_sec(fa_iv) + _iv_sec(P_old_mon))) < 1e-4, f"{p} k={k}: d_old partition"
            assert abs(_iv_sec(d_lab) - (_iv_sec(fa_iv) + _iv_sec(P_lab_mon))) < 1e-4, f"{p} k={k}: d_lab partition"

            key = f"{p}_k{k:03d}"
            contexts.append({
                "p": p, "k": k, "key": key, "patient": p, "st": st, "s_k": s_k,
                "k_pred": k_pred, "n_pred": n_pred, "refractory": refractory,
                "stream_iv": stream_iv, "fa_iv": fa_iv,
                "P_old": P_old, "P_lab": P_lab, "d_old": d_old, "d_lab": d_lab,
                "P_old_mon": P_old_mon, "P_lab_mon": P_lab_mon, "d_c2": d_c2, "fd_c2": fd_c2,
                "T_attr_k": T_attr_k, "T_attr_mon": T_attr_mon, "d_s2a": d_s2a, "fd_s2a": fd_s2a,
                "fd_s2b": fd_s2b,
            })
            folds_by_p[p].append(key)

    assert len(contexts) == int(expect_folds) and sum(len(v) for v in folds_by_p.values()) == int(expect_folds)
    return contexts, folds_by_p, meta_by_pat


def _verify_cond_against_official(st, probs, k_pred, n_pred, thr, refractory):
    """Cross-check cond boolean state against official ev0 runs per segment; return canonical raw-run intervals.

    Real CHB-MIT streams contain micro-gaps of 2-7s between non-overlapping 15s windows (window-end spacing
    17-22s <= 22.5s segment tolerance). Official kofn_alert_events merges such consecutive cond=True windows
    into ONE run whose span [t_first, t_end] is a continuous envelope bridging micro-gaps. To avoid splitting
    one sustained alarm episode into fake extra episodes at a 2s gap, canonical raw runs are defined DIRECTLY
    by official ev0 (refractory=0, merge_inactive_windows=0): envelopes [e.t-win, e.t_end] and issue times e.t
    (window-end of first run window = causal issue timestamp, with NO 30min refractory suppression).
    """
    ev = kofn_alert_events(st["times"], probs, k_pred, n_pred, thr, refractory=refractory,
                           seg_ids=st["seg"], expected_dt=st["step"], merge_inactive_windows=0)
    ev0 = kofn_alert_events(st["times"], probs, k_pred, n_pred, thr, refractory=0.0,
                            seg_ids=st["seg"], expected_dt=st["step"], merge_inactive_windows=0)
    cond = kofn_cond_mask(st["times"], probs, k_pred, n_pred, thr, seg_ids=st["seg"], expected_dt=st["step"])

    seg_c = contiguous_segment_ids(st["times"], st["seg"], expected_dt=st["step"])
    for s_id in np.unique(seg_c):
        idx = np.flatnonzero(seg_c == s_id)
        ts_seg = st["times"][idx]
        cs_local = cond[idx]
        t_idx = np.flatnonzero(cs_local)
        runs_local = []
        if len(t_idx):
            rs = int(t_idx[0])
            pr = rs
            for a in t_idx[1:]:
                a = int(a)
                if a - pr <= 1:
                    pr = a
                else:
                    runs_local.append((rs, pr))
                    rs = pr = a
            runs_local.append((rs, pr))
        ev0_seg = [e for e in ev0 if int(e["seg"]) == int(s_id)]
        assert len(ev0_seg) == len(runs_local), f"segment {s_id}: official raw runs {len(ev0_seg)} != cond runs {len(runs_local)}"
        for e0, (r0, r1) in zip(ev0_seg, runs_local):
            assert abs(float(e0["t"]) - float(ts_seg[r0])) < 1e-6 and abs(float(e0["t_end"]) - float(ts_seg[r1])) < 1e-6, (
                f"segment {s_id} run start/end mismatch vs cond: {(e0['t'], e0['t_end'])} vs {(ts_seg[r0], ts_seg[r1])}")

    cond_iv = merge_intervals([(float(e["t"]) - st["win"], float(e["t_end"])) for e in ev0])
    assert len(cond_iv) == len(ev0), f"raw run envelopes touched/merged across distinct runs: {len(cond_iv)} vs {len(ev0)}"
    t0_sorted = np.array(sorted(float(e["t"]) for e in ev0), dtype=np.float64)
    for e in ev:
        pos = int(np.searchsorted(t0_sorted, float(e["t"]) - 1e-4))
        found = any(pos + off < len(t0_sorted) and pos + off >= 0 and abs(t0_sorted[pos + off] - float(e["t"])) < 1e-3
                    for off in (0, 1))
        assert found, "emitted refractory event not found among raw runs"
    issue_ts = [float(e["t"]) for e in ev0]
    return {"ev": ev, "cond": cond, "cond_iv": cond_iv, "issue_ts": issue_ts, "ev0_count": int(len(ev0))}


def _score_fold_by_conv(conv, fctx, raw):
    return score_convention(conv, fctx, raw)


def build_md_and_tables(meta_out, all_job_results, extra_v4oof_rows, scan_rows, tieouts, anchors, oof_info):
    md = []
    md.append("# RepNet R1 v4 正式 100 折模型：自洽 SOP/SPH 口径离线重评分与精确循环时间平移随机检验")
    md.append("")
    md.append(f"- 生成时间：{meta_out['created']}；随机重复次数 B={meta_out['n_rep']}；随机种子基数={meta_out['seed']}。")
    md.append(f"- 只读输入：`{meta_out['run_dir']}`（正式 100 折 `main_v4` 已保存概率 npz，不重训、不用 GPU、不改任何原文件或汇总）。")
    md.append("- 所有点事件口径与 C2 区间口径均通过了：① `d=0` 与观测逐折命中/误报硬一致；② 每折 8 个位移下圆环评分与原始坐标 `fix_common` 区间代数交叉核验；③ 随机检验前全部 100 折预检与 `summary.json` 12 组 C0 硬对齐。")
    md.append("")
    md.append("## 1. 为什么旧口径 Sn 只有 39%（本次预检硬核验的三个锚点）")
    md.append("")
    md.append("1. **目标起点口径不一致（代码漏减 SPH）**：`label_config.preictal_def`、训练正样本与测试正标签均用 `[onset-SPH-SOP, onset-SPH] = [-35min, -5min]`（SPH=5min、SOP=30min，与论文一致），但后处理把命中目标写成 `[onset-SOP, onset-SPH] = [-30min, -5min]`，把训练正样本前 5 分钟切掉了。")
    md.append("2. **评分域与事件生成域错位**：测试流包含整个 `[s-4h, e+4h]` 留出区，而旧评分域只含 25min 目标窗与 4h SIH 外干净间期；在域外 SIH 区发出的报警被 `in_dom` 直接丢弃（既不记命中也不记误报），但这些报警却参与了 k-of-n 段合并（只取段首时刻）和 30min 事件发射不应期计时，把目标窗内的命中名额挤掉。")
    md.append(f"3. **本次脚本独立硬核验复现锚点**：现行 C0 = `{anchors['C0_hits']}/{meta_out['total_folds']}`；仅对齐目标起点的 C1 = `{anchors['C1_hits']}/{meta_out['total_folds']}`（官方 `eval_prediction_events` 原封不动）；已发射持续段物理跨度重叠诊断 B（闭区间端点接触也算）= `{anchors['diagB_hits']}/{meta_out['total_folds']}`（其中正重叠时长的折数 = `{anchors.get('diagB_pos_overlap_hits')}`）；C2 原始报警段（无 30min 发射抑制）正重叠覆盖 = `{anchors['C2_hits']}/{meta_out['total_folds']}`（严格 ≥ 正重叠版 B 折数，脚本已按集合包含定理核验）。C2 比诊断 B 额外多出的折来自两部分：被 30min 发射不应期跳过的原始段重新计入覆盖，以及去掉了零重叠纯端点接触的误判。")
    zc = meta_out.get("target_observability", {})
    if zc:
        md.append("")
        md.append("### 1b. 部分目标窗在测试流中“零监控覆盖”（不可观测目标折）的如实处理")
        md.append("")
        md.append(f"- `P_old`（[-30m,-5m]）与测试流交集为 0 的折（{len(zc.get('P_old_mon_zero_keys', []))} 个）：`{zc.get('P_old_mon_zero_keys', [])}`")
        md.append(f"- `P_lab`（[-35m,-5m]）与测试流交集为 0 的折（{len(zc.get('P_lab_mon_zero_keys', []))} 个）：`{zc.get('P_lab_mon_zero_keys', [])}`")
        md.append(f"- `T_attr`（归因目标窗）与测试流交集为 0 的折（{len(zc.get('T_attr_mon_zero_keys', []))} 个）：`{zc.get('T_attr_mon_zero_keys', [])}`")
        md.append("- 原因：v4 `select_fold_pools` 的测试窗过滤 `in_hz & ~overlap_mask(..., train_spans)` 把与**训练候选窗**（同患者其他发作的正样本 preictal 候选）有重叠的窗全部从测试流中剔除。个别发作的 25/30min 目标窗因此没有任何测试窗留下。这是防训练-测试重叠清洗的副作用，不是模型在该折没报警。")
        md.append("- 主表（第 3 节）保持**与 `summary.json` 完全相同的目标分母**（全折数，未观测目标折 `hit=0`；圆环上这些折 `p_is_target` 全 False，故任意平移下随机命中也恒为 0，观测与随机完全同规则）；**第 3c 节另给出只统计“监控目标时长 > 0 的可观测折”的子集结果及配套子集循环平移随机 p 值**，两种口径并列供审阅，绝不暗中丢折。")
    md.append("")
    md.append("## 2. 五套口径精确定义（命中与误报配对看，不能只看 Sn）")
    md.append("")
    md.append("| 口径 | 目标/归因区间 | 报警来源 | 命中判据 | 误报计数规则 | 误报分母 |")
    md.append("|---|---|---|---|---|---|")
    for c in CONVENTIONS:
        ci = CONV_INFO[c]
        md.append(f"| **{ci['tag']}** | {ci['target_rule']} | {ci['alarm_source']} | {ci['hit_rule']} | {ci['fa_rule']} | {ci['fa_denom']} |")
    md.append("")
    md.append("> 注：`state_time_pct_pooled` 对全部 25 行统一定义为 **k-of-n 连续报警状态时间落在该行误报域 `false_domain` 内的时间占比（%）**，便于横向比较模型在相应区域“亮灯时间”的长短。`FA_rate_per_h` 对 C0/C1/S2A/S2B 是离散事件数/小时，对 C2 是 `cond` 连续段离散 FA 段数/小时——跨行比较时请看该行的 `conv` 定义，且 C2 额外给出时间占比。S2A 与 S2B 命中完全相同（脚本逐折断言），二者并列正好展示“误报域/分母选择对 FAR 的影响”。")
    md.append("")

    def fmt_row(r):
        o = r["obs"]
        rf = r["random"]["fold"]
        rp = r["random"]["patient"]
        return (f"| {r['conv_label']} | {r['job_label']} | {o['hits']}/{o['n_targets']} ({100*o['sn_fold_micro']:.2f}%) | "
                f"{100*o['sn_patient_macro']:.2f}% | {o['fa_count']} / {o['fa_hours']:.2f}h | {o['far_pooled_per_h']:.4f} | "
                f"{o['far_patient_macro_per_h']:.4f} | {o['state_time_pct_pooled']:.2f}% | "
                f"{rf['null_expected_hits']:.2f} ({100*rf['null_expected_sn_micro']:.2f}%) | {rf['p_upper_formatted']} | {rp['p_upper_formatted']} | "
                f"{rf['null_mean_far_per_h']:.4f} |")

    hdr = ("| 口径 | 任务/阈值来源 | 观测命中 (Sn micro) | Sn 患者宏 | FA数 / FA小时 | FA率/h(pooled) | FA率/h(患者宏) | 报警状态时间% | 随机期望命中(Sn) | p_fold(上侧) | p_pat(上侧) | 随机FA率/h |\n"
           "|---|---|---|---|---|---|---|---|---|---|---|---|")

    md.append("## 3. 主模型 `mmcd_causal_mc` 五口径总对照（fixed 0.5 与各口径自身 LOO 重校准 OOF）")
    md.append("")
    md.append("每行都配了同一口径、同一目标/误报域下的 B 次循环时间平移随机检验（p 为上侧单侧 `(1+#{nh>=obs})/(B+1)`，越小说明真实报警命中越不可能由随机时序解释）。")
    md.append("")
    md.append(hdr)
    for r in all_job_results:
        if r["mname"] == "mmcd_causal_mc" and (r["thr_kind"] in ("fixed", "conv_oof") or (r["conv"] == "C0" and r["thr_kind"] == "v4_oof")):
            md.append(fmt_row(r))
    md.append("")

    md.append("### 3a-bis. 主模型 `mmcd_causal_mc` 可观测目标子集对照（仅统计该口径下监控目标时长 > 0 的折）")
    md.append("")
    md.append("| 口径 | 任务 | 可观测折数/全折数 | 子集观测命中 (Sn micro) | 子集 Sn 患者宏 | 子集 FA数 / FA小时 | 子集 FA率/h | 子集随机期望 Sn | 子集 p_fold | 子集 p_pat |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in all_job_results:
        if r["mname"] == "mmcd_causal_mc" and r.get("random_observable") is not None:
            os_ = r["obs_observable"]
            rf = r["random_observable"]["fold"]
            rp = r["random_observable"]["patient"]
            md.append(f"| {r['conv_label']} | {r['job_label']} | {r['observable_folds']}/{r['obs']['n_targets']} | "
                      f"{os_['hits']}/{os_['n_targets']} ({100*os_['sn_fold_micro']:.2f}%) | {100*os_['sn_patient_macro']:.2f}% | "
                      f"{os_['fa_count']} / {os_['fa_hours']:.2f}h | {os_['far_pooled_per_h']:.4f} | "
                      f"{100*rf['null_expected_sn_micro']:.2f}% | {rf['p_upper_formatted']} | {rp['p_upper_formatted']} |")
    md.append("")

    md.append("### 3b. 主模型剔除 chb08 敏感性（17 患者 / 95 折，与 `summary.json` 的 `excluding_chb08_sensitivity` 对应）")
    md.append("")
    md.append("| 口径 | 任务 | 观测命中 (Sn micro) | Sn 患者宏 | FA数 / FA小时 | FA率/h(pooled) | 报警状态时间% |")
    md.append("|---|---|---|---|---|---|---|")
    for r in all_job_results:
        if r["mname"] == "mmcd_causal_mc" and r["thr_kind"] in ("fixed", "conv_oof", "v4_oof"):
            o = r["obs_excl_chb08"]
            if o["folds"] != 95:
                continue
            md.append(f"| {r['conv_label']} | {r['job_label']} | {o['hits']}/{o['n_targets']} ({100*o['sn_fold_micro']:.2f}%) | {100*o['sn_patient_macro']:.2f}% | {o['fa_count']} / {o['fa_hours']:.2f}h | {o['far_pooled_per_h']:.4f} | {o['state_time_pct_pooled']:.2f}% |")
    md.append("")

    md.append("## 4. 全部 MC/base 模型模式在 fixed 0.5 与 OOF 下的五口径 Sn 与 FA 率")
    md.append("")
    md.append("| 模型模式 | 阈值来源 | " + " | ".join(f"{c} Sn / FA率/h" for c in CONVENTIONS) + " |")
    md.append("|---|---|" + "---|" * len(CONVENTIONS))
    mnames_order = []
    for r in all_job_results:
        if r["mname"] not in mnames_order:
            mnames_order.append(r["mname"])
    for mname in mnames_order:
        for label in sorted({r["job_label"] for r in all_job_results if r["mname"] == mname}):
            cells = []
            for c in CONVENTIONS:
                hit_row = [r for r in all_job_results if r["conv"] == c and r["mname"] == mname and r["job_label"] == label]
                if hit_row:
                    o = hit_row[0]["obs"]
                    cells.append(f"{100*o['sn_fold_micro']:.1f}% / {o['far_pooled_per_h']:.3f}")
                else:
                    cells.append("—")
            md.append(f"| `{mname}` | {label} | " + " | ".join(cells) + " |")
    md.append("")

    md.append("### 4b. v4 原 OOF 阈值（按旧目标选出）直接套用到新口径的观测结果（诊断对照，未另跑随机）")
    md.append("")
    md.append("| 口径 | 观测命中 (Sn micro) | Sn 患者宏 | FA数 / FA小时 | FA率/h(pooled) | 报警状态时间% |")
    md.append("|---|---|---|---|---|---|")
    for o in extra_v4oof_rows:
        md.append(f"| {o['conv_label']} | {o['hits']}/{o['n_targets']} ({100*o['sn_fold_micro']:.2f}%) | {100*o['sn_patient_macro']:.2f}% | {o['fa_count']} / {o['fa_hours']:.2f}h | {o['far_pooled_per_h']:.4f} | {o['state_time_pct_pooled']:.2f}% |")
    md.append("")

    md.append("## 5. 主模型 `mmcd_causal_mc` 阈值扫描（固定阈值 0.1–0.8，无 OOF 选择）")
    md.append("")
    for c in CONVENTIONS:
        md.append(f"**{CONV_INFO[c]['tag']}**（FA 计数含义见第 2 节定义；最后一列 `报警状态时间%` 为 `false_domain` 内的亮灯时间占比）：")
        md.append("")
        md.append("| 阈值 | 命中/目标 | Sn micro | Sn 患者宏 | FA数 | FA小时 | FA率/h(pooled) | 患者宏FA率/h | 报警状态时间% |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for s in [x for x in scan_rows if x["conv"] == c]:
            md.append(f"| {s['threshold']:.2f} | {s['hits']}/{s['n_targets']} | {100*s['sn_fold_micro']:.2f}% | {100*s['sn_patient_macro']:.2f}% | {s['fa_count']} | {s['fa_hours']:.2f} | {s['far_pooled_per_h']:.4f} | {s['far_patient_macro_per_h']:.4f} | {s['state_time_pct_pooled']:.2f}% |")
        md.append("")

    md.append("## 6. OOF 阈值重校准摘要（`mmcd_causal_mc`）")
    md.append("")
    md.append(f"校准规则与 v4 完全一致（仅用同患者其他折 `other_keys` 的 pooled 结果选阈值：在其他折 pooled FA率/h ≤ `{meta_out['calib_target_far']}` 的网格候选中最大化其他折 micro Sn；平局按更低 FAR、再按最接近 0.5 排序；无候选满足 FAR 上限时退回全网格最大 Sn 并标 `target_met=False`；不用任何测试折标签）。其中 FA率/h 用各口径自身主表那一列的 FA 计数与分母（C1/S2A 为 `fa_iv` 内官方或 issue 时间戳计数；C2 为 `fa_iv` 内 `cond` 离散 FA 段数；S2B 为其 `false_domain_S2B` 内 issue 时间戳计数）。")
    md.append("")
    md.append("| 口径 | 阈值中位 / 最小 / 最大 | `target_met` 折数 | 阈值分布 |")
    md.append("|---|---|---|---|")
    for c in ("C1", "C2", "S2A", "S2B"):
        oi = oof_info[c]
        md.append(f"| {c}（本口径重校准） | {oi['median']:.2f} / {oi['min']:.2f} / {oi['max']:.2f} | {oi['target_met_count']}/{oi['n_folds']} | `{oi['dist']}` |")
    md.append("")

    md.append("## 7. 主模型 fixed 0.5 `mmcd_causal_mc` 逐患者五口径对照")
    md.append("")
    md.append("论文 Table IV 参照提醒：论文为 18 患者、87 次发作（N 合计 87、干净间期小时 337.2h、Sn micro 81/87=93.1%）；本 R1 缓存为 18 患者、100 折（10/18 患者 N 与论文一致），fold 集不同，且论文 MMCD 后处理与报警统计代码未完全公开，**不能直接拿本表 Sn 与论文 93.1% 做等价优劣结论**。")
    md.append("")
    hdr_p = "| 患者 | N折 | " + " | ".join(f"{c} 命中(Sn)" for c in CONVENTIONS) + " | " + " | ".join(f"{c} FA/h" for c in CONVENTIONS) + " |"
    md.append(hdr_p)
    md.append("|---|" + "---|" * (1 + 2 * len(CONVENTIONS)))
    ref_main = next(r for r in all_job_results if r["conv"] == "C0" and r["job_label"] == "fixed0.5/mmcd_causal_mc")
    main_pat = [r for r in all_job_results if r["job_label"] == "fixed0.5/mmcd_causal_mc"]
    main_pat_by_conv = {r["conv"]: r["obs"]["per_patient"] for r in main_pat}
    for p in sorted(ref_main["obs"]["per_patient"].keys()):
        np_ = ref_main["obs"]["per_patient"][p]["n_folds"]
        s_cells, f_cells = [], []
        for c in CONVENTIONS:
            pr = main_pat_by_conv[c][p]
            s_cells.append(f"{pr['hits']}/{pr['n_folds']} ({pr['sn_pct']:.0f}%)")
            f_cells.append(f"{pr['far_per_h']:.3f}")
        md.append(f"| {p} | {np_} | " + " | ".join(s_cells) + " | " + " | ".join(f_cells) + " |")
    md.append("")

    md.append("## 8. 预检与交叉核验记录（全部通过才启动随机抽样）")
    md.append("")
    md.append(f"- `cond` 布尔状态与官方 `kofn_alert_events(refractory=0)` 逐段核对段数与每段首末窗时间戳完全一致（含脑电 2–7s 微缝隙场景），原始段包络互不合并（段数=官方 ev0 段数），带 30min 不应期事件为原始段发出时间戳子集：覆盖全部 `{anchors['raw_pairs_verified']}` 个 `(fold, mode, thr)` 组合。")
    md.append(f"- C0 与 `summary.json` 硬对齐：`{len(tieouts)}` 组 `(tmode, mname)` 全部通过（折数、命中数、FA 次数、FA 小时、Sn 患者宏、FPR 患者宏逐项一致）。")
    md.append(f"- 圆环交叉核验：{anchors.get('n_jobs', 25)} 个正式对照任务 × {anchors.get('n_folds_total', 100)} 折（共 {anchors.get('n_jobs', 25) * anchors.get('n_folds_total', 100)} 个折-圆环实例）全部通过 `d=0` 与观测一致 + 每折 8 个位移下与原始坐标区间代数对账（C2 另在 `d=0` 直接对未上圆环的原始 `cond_iv` 区间代数核验）。")
    md.append("")
    return "\n".join(md) + "\n"


def run_pipeline(args):
    t_start = time.time()
    run_dir = Path(args.run_dir)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    cal_data = json.loads((run_dir / "threshold_calibration_oof.json").read_text(encoding="utf-8"))
    grid = [float(x) for x in str(args.threshold_grid).split(",") if x.strip()]
    assert len(grid) > 0 and 0.5 in [round(float(g), 8) for g in grid], "threshold grid must be non-empty and contain 0.5"

    print(f"[phase 1] loading {args.expect_folds} folds streams & building guarded contexts...", flush=True)
    contexts, folds_by_p, _meta_by_pat = build_fold_contexts(summary, run_dir, args.cache_root, args.expect_folds)
    zero_cov_info = {
        "P_old_mon_zero_keys": [c["key"] for c in contexts if _iv_sec(c["P_old_mon"]) <= 1e-6],
        "P_lab_mon_zero_keys": [c["key"] for c in contexts if _iv_sec(c["P_lab_mon"]) <= 1e-6],
        "T_attr_mon_zero_keys": [c["key"] for c in contexts if _iv_sec(c["T_attr_mon"]) <= 1e-6],
        "P_old_mon_hours_min": float(min(interval_hours(c["P_old_mon"]) for c in contexts)),
        "P_lab_mon_hours_min": float(min(interval_hours(c["P_lab_mon"]) for c in contexts)),
    }
    print(f"  [target coverage] zero monitored P_old: {zero_cov_info['P_old_mon_zero_keys']} | "
          f"zero monitored P_lab: {zero_cov_info['P_lab_mon_zero_keys']} | "
          f"zero monitored T_attr: {zero_cov_info['T_attr_mon_zero_keys']}", flush=True)

    mcd_t = int(next(k_name for k_name in summary["systems"]["fixed"] if k_name.startswith("mcd_t")).split("mcd_t")[1])
    mmcd_d = int(summary["mmcd_D"])
    probs_mm = {
        "base_eval": lambda st: st["pred_eval"],
        f"mcd_t{mcd_t}": lambda st: st["pred_mcd"],
        "mmcd_causal_mc": lambda st: apply_mmcd(st["pred_mc1"], st["seg"], D=mmcd_d, causal=True),
        "mmcd_paper_mc": lambda st: apply_mmcd(st["pred_mc1"], st["seg"], D=mmcd_d, causal=False),
        "mmcd_causal_eval": lambda st: apply_mmcd(st["pred_eval"], st["seg"], D=mmcd_d, causal=True),
        "mmcd_paper_eval": lambda st: apply_mmcd(st["pred_eval"], st["seg"], D=mmcd_d, causal=False),
    }
    for mname in summary["systems"]["fixed"]:
        assert mname in probs_mm, f"unknown system mname {mname}"
    probs_arr = {mname: {c["key"]: fn(c["st"]) for c in contexts} for mname, fn in probs_mm.items()}

    raw_memo = {}
    raw_verify_counter = [0]

    def get_raw(c, mname, thr):
        key = (c["key"], mname, round(float(thr), 10))
        if key not in raw_memo:
            raw_memo[key] = _verify_cond_against_official(
                c["st"], probs_arr[mname][c["key"]], c["k_pred"], c["n_pred"], float(thr), c["refractory"])
            raw_verify_counter[0] += 1
        return raw_memo[key]

    print("[phase 2] C0 hard tie-out against summary.json for ALL 12 v4 systems...", flush=True)
    tieouts = []
    for tmode in ("fixed", "calibrate_oof"):
        for mname in summary["systems"][tmode]:
            rows = []
            for c in contexts:
                thr = 0.5 if tmode == "fixed" else float(cal_data[f"{tmode}__{mname}"][c["key"]]["chosen"])
                m, _me = _score_fold_by_conv("C0", c, get_raw(c, mname, thr))
                m["patient"] = c["p"]
                rows.append(m)
            sm = summary["systems"][tmode][mname]
            obs = summarize_fold_metrics(rows)
            assert obs["folds"] == int(sm["folds"]), (tmode, mname, "folds", obs["folds"], sm["folds"])
            assert obs["hits"] == int(sm["hits"]), (tmode, mname, "hits", obs["hits"], sm["hits"])
            assert obs["fa_count"] == int(sm["false_events_clean_interictal"]), (tmode, mname, "FA", obs["fa_count"], sm["false_events_clean_interictal"])
            assert abs(obs["fa_hours"] - float(sm["false_hours_clean_interictal"])) < 1e-6, (tmode, mname, "FH")
            assert abs(obs["sn_patient_macro"] - float(sm["sn_patient_macro"])) < 1e-12, (tmode, mname, "Sn macro")
            assert abs(obs["far_patient_macro_per_h"] - float(sm["fpr_patient_macro_per_h"])) < 1e-12, (tmode, mname, "FPR macro")
            tieouts.append({"tmode": tmode, "mname": mname, "hits": obs["hits"], "fa_count": obs["fa_count"],
                            "fa_hours": obs["fa_hours"], "sn_fold_micro": obs["sn_fold_micro"]})
            print(f"  [tie-out OK] {tmode}/{mname}: folds={obs['folds']} hits={obs['hits']} FA={obs['fa_count']} FH={obs['fa_hours']:.4f}", flush=True)

    print("[phase 3] computing threshold grid store (mmcd_causal_mc) & per-convention OOF calibration...", flush=True)
    main_mname = "mmcd_causal_mc"
    per_fold_grid_by_conv = {cv: {} for cv in CONVENTIONS}
    for th in grid:
        for cv in CONVENTIONS:
            per_fold_grid_by_conv[cv][th] = {}
        for c in contexts:
            raw = get_raw(c, main_mname, th)
            for cv in CONVENTIONS:
                m, _me = _score_fold_by_conv(cv, c, raw)
                per_fold_grid_by_conv[cv][th][c["key"]] = (int(m["hit"]), int(m["fa_count"]), float(m["fa_hours"]), int(m["n_targets"]), m)

    oof_maps, oof_infos = {}, {}
    for cv in ("C1", "C2", "S2A", "S2B"):
        thr_map, info_map = compute_conv_oof(cv, folds_by_p, per_fold_grid_by_conv[cv], grid, args.calib_target_far)
        oof_maps[cv] = thr_map
        vals = [thr_map[k] for k in sorted(thr_map)]
        dist = {}
        for v in vals:
            kk = f"{v:.2f}"
            dist[kk] = dist.get(kk, 0) + 1
        oof_infos[cv] = {
            "median": float(np.median(vals)), "min": float(min(vals)), "max": float(max(vals)),
            "target_met_count": int(sum(1 for k in info_map if info_map[k]["target_met"])),
            "n_folds": len(vals), "dist": dist, "chosen_by_fold": thr_map, "per_fold_info": info_map,
        }
        print(f"  [OOF {cv}] median={oof_infos[cv]['median']:.2f} min={oof_infos[cv]['min']:.2f} max={oof_infos[cv]['max']:.2f} target_met={oof_infos[cv]['target_met_count']}/{len(vals)} dist={dist}", flush=True)

    # Build 25 formal jobs (metrics + circle models) BEFORE randomization, then pre-verify ALL circles.
    job_specs = []
    mc_base_modes = [m for m in summary["systems"]["fixed"] if m in ("base_eval", f"mcd_t{mcd_t}", "mmcd_causal_mc", "mmcd_paper_mc")]
    for cv in CONVENTIONS:
        for mname in mc_base_modes:
            job_specs.append({"conv": cv, "mname": mname, "thr_kind": "fixed", "job_label": f"fixed0.5/{mname}", "conv_label": CONV_INFO[cv]["tag"]})
        if cv == "C0":
            job_specs.append({"conv": cv, "mname": main_mname, "thr_kind": "v4_oof", "job_label": f"v4OOF/{main_mname}", "conv_label": CONV_INFO[cv]["tag"]})
        else:
            job_specs.append({"conv": cv, "mname": main_mname, "thr_kind": "conv_oof", "job_label": f"convOOF/{main_mname}", "conv_label": CONV_INFO[cv]["tag"]})

    print(f"[phase 4] building {len(job_specs)} jobs & pre-verifying ALL circles on ALL folds before randomization...", flush=True)
    prepared_jobs = []
    for spec in job_specs:
        cv, mname, tkind = spec["conv"], spec["mname"], spec["thr_kind"]
        fold_rows, model_entries, thrs = [], [], []
        for c in contexts:
            if tkind == "fixed":
                thr = 0.5
            elif tkind == "v4_oof":
                thr = float(cal_data[f"calibrate_oof__{mname}"][c["key"]]["chosen"])
            elif tkind == "conv_oof":
                thr = float(oof_maps[cv][c["key"]])
            else:
                raise ValueError(tkind)
            thrs.append(thr)
            raw = get_raw(c, mname, thr)
            m, me = _score_fold_by_conv(cv, c, raw)
            m["patient"] = c["p"]
            m["k"] = c["k"]
            fold_rows.append(m)
            model_entries.append(me)
        obs_mask = [bool(float(r["target_cov_denom_sec"]) > 1e-6) for r in fold_rows]
        assert sum(int(x) for x in obs_mask) > 0, f"{spec}: no observable folds at all"
        prepared_jobs.append({**spec, "fold_rows": fold_rows, "model_entries": model_entries, "thrs": thrs, "obs_mask": obs_mask})

    for pj in prepared_jobs:
        if pj["conv"] == "C2":
            _verify_interval_models(pj["model_entries"])
        else:
            _verify_point_models(pj["model_entries"])
    print(f"[pre-verify OK] all {len(prepared_jobs)} jobs x {len(contexts)} fold-circle models passed d=0 & 8-shift direct cross-checks", flush=True)

    # Hard anchor verification on fixed0.5/mmcd_causal_mc before any randomization:
    anchors_rows = {}
    for cv in CONVENTIONS:
        pj = next(j for j in prepared_jobs if j["conv"] == cv and j["mname"] == main_mname and j["thr_kind"] == "fixed")
        anchors_rows[cv] = pj["fold_rows"]
    anchors = {
        "C0_hits": int(sum(r["hit"] for r in anchors_rows["C0"])),
        "C1_hits": int(sum(r["hit"] for r in anchors_rows["C1"])),
        "C2_hits": int(sum(r["hit"] for r in anchors_rows["C2"])),
        "raw_pairs_verified": int(raw_verify_counter[0]),
    }
    diagB_hits = 0
    diagB_pos_hits = 0
    for c in contexts:
        raw = get_raw(c, main_mname, 0.5)
        ev = raw["ev"]
        ta, tb = c["P_lab"][0]
        ov_b = any((float(e["t_end"]) >= ta) and ((float(e["t"]) - c["st"]["step"]) <= tb) for e in ev)
        diagB_hits += int(ov_b)
        # Every emitted event span [t-step, t_end] is literally a raw-run envelope in raw["cond_iv"] (ev0 superset of ev),
        # so per-fold overlap duration of cond_iv with target is >= overlap duration of diagB spans (exact set inclusion).
        diagB_spans = [(float(e["t"]) - c["st"]["step"], float(e["t_end"])) for e in ev]
        cond_ov = _iv_sec(intersect_intervals(raw["cond_iv"], c["P_lab_mon"]))
        d_ov = _iv_sec(intersect_intervals(diagB_spans, c["P_lab_mon"]))
        assert cond_ov >= d_ov - 1e-5, f"cond overlap < emitted span overlap on {c['key']}"
        diagB_pos_hits += int(d_ov > 1e-6)
    anchors["diagB_hits"] = int(diagB_hits)
    anchors["diagB_pos_overlap_hits"] = int(diagB_pos_hits)
    anchors["n_jobs"] = len(prepared_jobs)
    anchors["n_folds_total"] = len(contexts)
    if args.anchor_c0 is not None:
        assert anchors["C0_hits"] == int(args.anchor_c0), f"anchor C0 expected {args.anchor_c0}, got {anchors['C0_hits']}"
    if args.anchor_c1 is not None:
        assert anchors["C1_hits"] == int(args.anchor_c1), f"anchor C1 expected {args.anchor_c1}, got {anchors['C1_hits']}"
    if args.anchor_diagb is not None:
        assert anchors["diagB_hits"] == int(args.anchor_diagb), f"anchor diagB expected {args.anchor_diagb}, got {diagB_hits}"
    assert anchors["C2_hits"] >= anchors["diagB_pos_overlap_hits"], (
        f"C2 envelope overlap {anchors['C2_hits']} < diagB positive-overlap {diagB_pos_hits} (set inclusion theorem)")
    for i in range(len(contexts)):
        assert anchors_rows["S2A"][i]["hit"] == anchors_rows["S2B"][i]["hit"], f"S2A != S2B hit on fold {i}"
        assert abs(anchors_rows["C0"][i]["fa_hours"] - anchors_rows["C1"][i]["fa_hours"]) < 1e-6
        assert abs(anchors_rows["C1"][i]["fa_hours"] - anchors_rows["C2"][i]["fa_hours"]) < 1e-6
    print(f"[anchors OK] C0={anchors['C0_hits']}/{len(contexts)}, C1={anchors['C1_hits']}/{len(contexts)}, "
          f"diagB_inclusive={diagB_hits}/{len(contexts)}, diagB_posOverlap={diagB_pos_hits}, "
          f"C2_rawRunEnvelope_overlap={anchors['C2_hits']}/{len(contexts)} (set-inclusion & C2>=diagB_posOverlap verified)", flush=True)

    # Threshold scan observed summaries from grid store:
    scan_rows = []
    for cv in CONVENTIONS:
        for th in grid:
            rows = []
            for c in contexts:
                _h, _fa, _fh, _nt, m_full = per_fold_grid_by_conv[cv][th][c["key"]]
                m2 = dict(m_full)
                m2["patient"] = c["p"]
                rows.append(m2)
            o = summarize_fold_metrics(rows)
            o_row = {k: v for k, v in o.items() if k != "per_patient"}
            o_row.update({"conv": cv, "conv_label": CONV_INFO[cv]["tag"], "threshold": float(th)})
            scan_rows.append(o_row)

    # Extra observed-only diagnostic: v4 OOF thresholds applied directly to C1/C2/S2A/S2B.
    extra_v4oof_rows = []
    for cv in ("C1", "C2", "S2A", "S2B"):
        rows = []
        for c in contexts:
            thr = float(cal_data[f"calibrate_oof__{main_mname}"][c["key"]]["chosen"])
            m, _me = _score_fold_by_conv(cv, c, get_raw(c, main_mname, thr))
            m["patient"] = c["p"]
            rows.append(m)
        o = summarize_fold_metrics(rows)
        o["conv_label"] = CONV_INFO[cv]["tag"] + "（套 v4原OOF阈值）"
        extra_v4oof_rows.append(o)

    print(f"[phase 5] pre-sim & cross-checks ALL DONE in {time.time()-t_start:.1f}s; starting B={args.n_rep} randomization for {len(prepared_jobs)} jobs...", flush=True)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_job_results = []
    all_jobs_csv_rows = []
    per_patient_csv_rows = []
    for ji, pj in enumerate(prepared_jobs, 1):
        tj = time.time()
        if pj["conv"] == "C2":
            scopes, _ochk = _make_interval_random(pj["model_entries"], args.n_rep, int(args.seed) + ji * 53)
        else:
            scopes, _ochk = _make_point_random(pj["model_entries"], args.n_rep, int(args.seed) + ji * 53)
        obs = summarize_fold_metrics(pj["fold_rows"])
        obs_ex = summarize_fold_metrics([r for r in pj["fold_rows"] if r["patient"] != "chb08"])
        sub_idx = [i for i, ok in enumerate(pj["obs_mask"]) if ok]
        obs_sub = summarize_fold_metrics([pj["fold_rows"][i] for i in sub_idx])
        assert obs_sub["folds"] == len(sub_idx) and obs_sub["folds"] > 0
        unobs_keys = [f"{pj['fold_rows'][i]['patient']}_k{pj['fold_rows'][i]['k']:03d}" for i in range(len(pj["fold_rows"])) if not pj["obs_mask"][i]]

        scopes_obs = None
        if pj["mname"] == main_mname:
            me_sub = [pj["model_entries"][i] for i in sub_idx]
            seed_obs = int(args.seed) + 10000 + ji * 53
            if pj["conv"] == "C2":
                scopes_obs, _ = _make_interval_random(me_sub, args.n_rep, seed_obs)
            else:
                scopes_obs, _ = _make_point_random(me_sub, args.n_rep, seed_obs)

        job_obj = {
            "conv": pj["conv"], "conv_label": pj["conv_label"], "conv_info": CONV_INFO[pj["conv"]],
            "mname": pj["mname"], "thr_kind": pj["thr_kind"], "job_label": pj["job_label"],
            "thr_mean": float(np.mean(pj["thrs"])), "thr_min": float(min(pj["thrs"])), "thr_max": float(max(pj["thrs"])),
            "obs": obs, "obs_excl_chb08": obs_ex, "obs_observable": obs_sub,
            "observable_folds": int(obs_sub["folds"]), "unobservable_fold_keys": unobs_keys,
            "random": scopes, "random_observable": scopes_obs, "random_n_rep": int(args.n_rep),
            "random_seed": int(args.seed) + ji * 53,
        }
        all_job_results.append(job_obj)

        rf, rp = scopes["fold"], scopes["patient"]
        print(f"[done {ji:02d}/{len(prepared_jobs)}] {pj['conv_label']} {pj['job_label']}: "
              f"Sn={100*obs['sn_fold_micro']:.2f}% ({obs['hits']}/{obs['n_targets']}) nullSn={100*rf['null_expected_sn_micro']:.2f}% "
              f"p_fold={rf['p_upper_formatted']} p_pat={rp['p_upper_formatted']} FA={obs['fa_count']}/{obs['fa_hours']:.2f}h "
              f"FA/h={obs['far_pooled_per_h']:.4f} (null {rf['null_mean_far_per_h']:.4f}) "
              f"stateTime={obs['state_time_pct_pooled']:.2f}% ({time.time()-tj:.1f}s)", flush=True)

        flat = {
            "conv": pj["conv"], "conv_label": pj["conv_label"], "mname": pj["mname"], "thr_kind": pj["thr_kind"],
            "job_label": pj["job_label"], "thr_mean": job_obj["thr_mean"], "thr_min": job_obj["thr_min"], "thr_max": job_obj["thr_max"],
            "folds": obs["folds"], "hits": obs["hits"], "n_targets": obs["n_targets"],
            "sn_fold_micro": obs["sn_fold_micro"], "sn_patient_macro": obs["sn_patient_macro"],
            "fa_count": obs["fa_count"], "fa_hours": obs["fa_hours"],
            "fa_rate_pooled_per_h": obs["far_pooled_per_h"], "fa_rate_patient_macro_per_h": obs["far_patient_macro_per_h"],
            "state_time_pct_pooled": obs["state_time_pct_pooled"], "target_cov_pct_pooled": obs["target_cov_pct_pooled"],
            "lead_before_onset_min_mean": obs["lead_before_onset_min_mean"],
            "emitted_total_sum": obs["emitted_total_sum"], "out_of_domain_count_sum": obs["out_of_domain_count_sum"],
            "null_hits_fold": rf["null_expected_hits"], "null_sn_micro_fold": rf["null_expected_sn_micro"],
            "p_fold_upper": rf["p_upper_better_than_random"], "p_fold_upper_str": rf["p_upper_formatted"],
            "null_hits_pat": rp["null_expected_hits"], "null_sn_micro_pat": rp["null_expected_sn_micro"],
            "p_pat_upper": rp["p_upper_better_than_random"], "p_pat_upper_str": rp["p_upper_formatted"],
            "null_fa_mean_fold": rf["null_mean_fa"], "null_fa_rate_per_h_fold": rf["null_mean_far_per_h"],
            "obs_fa_time_pct_fold": rf.get("obs_fa_time_pct"), "null_fa_time_pct_fold": rf.get("null_mean_fa_time_pct"),
            "excl_chb08_hits": obs_ex["hits"], "excl_chb08_folds": obs_ex["n_targets"],
            "excl_chb08_sn_micro": obs_ex["sn_fold_micro"], "excl_chb08_fa_rate_per_h": obs_ex["far_pooled_per_h"],
            "mon_target_hours_mean": float(np.mean([float(r["target_cov_denom_sec"]) / 3600.0 for r in pj["fold_rows"]])),
            "observable_folds": job_obj["observable_folds"], "unobservable_fold_keys": ";".join(unobs_keys),
            "obs_only_hits": obs_sub["hits"], "obs_only_n_targets": obs_sub["n_targets"],
            "obs_only_sn_micro": obs_sub["sn_fold_micro"], "obs_only_fa_rate_per_h": obs_sub["far_pooled_per_h"],
            "obs_only_null_sn_micro": (scopes_obs["fold"]["null_expected_sn_micro"] if scopes_obs else None),
            "obs_only_p_fold_upper_str": (scopes_obs["fold"]["p_upper_formatted"] if scopes_obs else None),
            "obs_only_p_pat_upper_str": (scopes_obs["patient"]["p_upper_formatted"] if scopes_obs else None),
        }
        all_jobs_csv_rows.append(flat)

        pats = sorted(obs["per_patient"].keys())
        for p in pats:
            prow = {"conv": pj["conv"], "conv_label": pj["conv_label"], "mname": pj["mname"],
                    "job_label": pj["job_label"], "thr_kind": pj["thr_kind"]}
            prow.update(obs["per_patient"][p])
            per_patient_csv_rows.append(prow)

    meta_out = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "run_dir": str(run_dir), "cache_root": str(args.cache_root),
        "total_folds": int(summary["total_folds"]), "n_rep": int(args.n_rep), "seed": int(args.seed),
        "calib_target_far": float(args.calib_target_far), "threshold_grid": grid,
        "conventions": {c: CONV_INFO[c] for c in CONVENTIONS},
        "target_observability": zero_cov_info,
        "target_observability_note": "monitored target = interval ∩ stream_iv. Zero-length monitored target means LOSO training-candidate overlap purge (~overlap_mask(train_spans)) removed every stream window overlapping that target window. Primary tables keep n_targets=all folds (same denominator as summary.json, hit=0 on unobservable folds, circle p_is_target all False so null hit=0 at every shift); obs_observable / random_observable report the subset with monitored target coverage >0 for each convention.",
        "random_method": "Monitoring-time concatenated circle per fold; fold scope = independent uniform circular shift per fold; patient scope = phase shared across folds of same patient. Upper-tail one-sided p=(1+#(null_hits>=obs_hits))/(B+1). All circle scorers cross-checked against original-coordinate interval algebra at d=0 and 8 shifts on every fold before Monte Carlo.",
        "anchors": anchors, "c0_summary_tieouts": tieouts,
        "oof_calibration": {c: {k: v for k, v in oof_infos[c].items() if k not in ("chosen_by_fold", "per_fold_info")} for c in oof_infos},
        "oof_chosen_thresholds_by_conv": {c: oof_infos[c]["chosen_by_fold"] for c in oof_infos},
        "threshold_scan": scan_rows,
        "extra_v4oof_thresholds_applied": extra_v4oof_rows,
        "jobs": all_job_results,
    }

    j_path = out_dir / "rescore_conventions_summary.json"
    md_path = out_dir / "rescore_conventions_summary.md"
    c1_path = out_dir / "rescore_all_jobs.csv"
    c2_path = out_dir / "rescore_per_patient.csv"
    c3_path = out_dir / "rescore_threshold_scan.csv"
    atomic_write_json(j_path, meta_out)

    md_text = build_md_and_tables(meta_out, all_job_results, extra_v4oof_rows, scan_rows, tieouts, anchors, oof_infos)
    atomic_write_text(md_path, md_text)

    write_csv(c1_path, list(all_jobs_csv_rows[0].keys()), all_jobs_csv_rows)
    write_csv(c2_path, list(per_patient_csv_rows[0].keys()), per_patient_csv_rows)
    scan_fields = [k for k in scan_rows[0].keys() if k != "per_patient"]
    write_csv(c3_path, scan_fields, scan_rows)

    zp = out_dir / "repnet_v4_rescore_review.zip"
    make_zip(zp, [j_path, md_path, c1_path, c2_path, c3_path])
    publish_review(zp)
    print(f"RESCORE CONVENTIONS DONE ({time.time()-t_start:.1f}s) -> {zp}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "main_v4"))
    ap.add_argument("--cache-root", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "repnet"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "rescore_conventions_20261230"))
    ap.add_argument("--n-rep", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--expect-folds", type=int, default=100)
    ap.add_argument("--threshold-grid", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8")
    ap.add_argument("--calib-target-far", type=float, default=0.1, help="default 0.1 matches v4 postprocess default")
    ap.add_argument("--anchor-c0", type=int, default=39, help="expected C0 anchor hits on fixed0.5/mmcd_causal_mc; negative disables")
    ap.add_argument("--anchor-c1", type=int, default=52, help="expected C1 anchor hits; negative disables")
    ap.add_argument("--anchor-diagb", type=int, default=74, help="expected diagnostic B emitted-span overlap hits; negative disables")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    for nm in ("anchor_c0", "anchor_c1", "anchor_diagb"):
        if getattr(args, nm) is not None and int(getattr(args, nm)) < 0:
            setattr(args, nm, None)
    if args.self_test:
        with isolated_review_env():
            _self_test()
        return
    run_pipeline(args)


if __name__ == "__main__":
    main()
