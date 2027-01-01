#!/usr/bin/env python
"""PDNet Detector 允许重叠豁免离线重扫描 + Detector alone 4 发射器对照（纯 CPU、只读已保存概率）。

NEW standalone script; never modifies locked scripts, formal run outputs, caches, or previous result dirs.
窗口划分2（PDNet 98 fold，全局 <30 min 合并）Detector alone 离线评估：
  Part A: 允许重叠豁免判据（早期 summarize_det_far.py 豁免思想，区间代数精确实现）
    - 事件分组直接调用锁定 group_detection_events（不跨 EDF 段合并，event_gap=max(step,2s)）。
    - 每个事件物理包络取 [t_first - step, t_end)，且验证其完整落在单一 dom 区间内。
    - 命中：事件包络与目标 [onset,end] 正重叠（>1e-6 s），不要求包络起点在 onset 后。
    - 误报豁免：事件包络与全部发作区间并集 all_ictal 的总重叠时长 >1e-6 s 即整段豁免（可加测度，平移/跨缝严格守恒）；
      否则记 1 次 FA。误报小时分母固定为 dom 扣除 all_ictal 后的小时数 H_fa。
    - 45 组固定参数（与 Path A FIXED_CONFIGS 完全相同）+ 4 组无偏 OOF（OOF2b 8 候选，refr=30 固定，
      target FAR 预算 {0.5,1.0,2.0,4.0}/h，fallback=conservative_min_far，PA.select_oof_config 原样调用）。
    - 与 Path A 已发布 table_fixed_grid.csv 做 45 行严格起点观测全量硬对账（<1e-9），并排输出严格/豁免结果。
    - 49 个任务全部配 B=5000 区间包络圆环平移（fold 与 patient 双尺度）；所有圆环模型在抽样前用独立
      原始坐标区间代数暴力对拍通过才允许抽取第一次 Monte Carlo。
  Part B: Detector alone 在窗口划分2 下的 4 发射器比较（用户批准参数）
    - 概率 p_ictal = det[:,4:7].max(axis=1)（max_ictal_prob）；k=9, n=15；发射间隔 refr=30.0 s；
      阈值 th in {0.5, 0.1}（0.5 预注册固定，0.1 事后对照）。发射函数 EM.emit_point_ts 锁定原样调用。
    - 官方事件点判据 eval_detection_events（t_alert 落点 [onset,end]±1e-6 记命中，false_domain 记 FA）。
    - 8 行全部配 B=5000 点圆环平移双尺度随机检验；圆环与官方函数在抽样前逐折暴力对拍。
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import bisect
import csv
import hashlib
import json
import math
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

PINNED = {
    "fix_common_20261229.py": "3598b99eeb740f69590a0a1f6a48e240a3ce8d8af56379dd3c7f606e004aeb2c",
    "fix_offline_metrics_20261229.py": "40f0f192e9d2cf43e11d073c22bb686253258b01a8c567c036ffde82cbfa862b",
    "fix_pdnet_paper_20261229.py": "31fb31adadb581f2eb683266a4f7fe91ac012e9d79faaa015aaa4bca36fd9c4c",
    "fix_pdnet_exact_random_20261229.py": "948b52e065181eb24c59a718ace37c572886d2d0c087428c7feb4c2d18d91c81",
    "fix_pdnet_det_pathA_offline_20261230.py": "156d599e2f8c83e455f6614cb7e5e74a01523b7028d2bbd040e5085c3a001ca0",
    "fix_repnet_old_vs_new_postproc_v2_20261230.py": "46400bb3e5732b26291446d5dccdbcdcee1db630f7c2643e0103611d7d25718d",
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

import fix_common_20261229 as C
import fix_pdnet_det_pathA_offline_20261230 as PA
import fix_repnet_old_vs_new_postproc_v2_20261230 as EM
from fix_common_20261229 import (
    group_detection_events, eval_detection_events, intersect_intervals, subtract_intervals, interval_hours,
    time_in_intervals, domain_intervals_from_mask, load_clean_cache_meta,
    atomic_write_json, atomic_write_text, write_csv, make_zip, publish_review,
)

for _mod, _fn in (
    (C, "fix_common_20261229.py"),
    (PA, "fix_pdnet_det_pathA_offline_20261230.py"),
    (EM, "fix_repnet_old_vs_new_postproc_v2_20261230.py"),
):
    assert Path(_mod.__file__).resolve() == (HERE / _fn).resolve(), f"unexpected module path {_mod.__file__}"

PDNET_PATIENTS = C.PDNET_PATIENTS
OOF_BUDGETS = (0.5, 1.0, 2.0, 4.0)
OOF_CAND_CIS = [c["ci"] for c in PA.FIXED_CONFIGS
                if c["refractory"] == 30.0 and c["decision"] in ("argmax_ictal", "max_ictal_prob")]
assert len(OOF_CAND_CIS) == 8
OOF_FALLBACK = "conservative_min_far"

EM_THRS = (0.5, 0.1)
EM_K, EM_N, EM_REFR = 9, 15, 30.0
EMITTER_CN = {
    "OLD_REEMIT": "1旧滑窗重发",
    "SEG_ISO_REEMIT": "2段隔离重发",
    "SEG_START_REFR": "3段首+30s发射间隔",
    "SEG_START_NOREFR": "4段首无抑制",
}


def _sec(iv):
    return float(sum(float(b) - float(a) for a, b in iv))


def _merge_disjoint_precise(ivs):
    """Standard union merge of closed/touching intervals into sorted disjoint-interior pieces."""
    pts = sorted((float(a), float(b)) for a, b in ivs if float(b) - float(a) > 1e-12)
    if not pts:
        return []
    merged = [list(pts[0])]
    for a, b in pts[1:]:
        if a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [(float(a), float(b)) for a, b in merged]


# ==================== Overlap-exemption scoring (original interval algebra) ====================

def overlap_envelopes_raw(events, step_sec):
    """Envelope [t_first - step, t_end) for each grouped detection event dict with t and t_end."""
    out = []
    prev_b = -float("inf")
    for e in events:
        a = float(e["t"]) - float(step_sec)
        b = float(e["t_end"])
        assert b >= a - 1e-9, ("inverted envelope", a, b)
        assert a >= prev_b - 1e-6, ("envelopes overlap before dom clipping", a, b, prev_b)
        prev_b = b
        out.append((a, b))
    return out


def score_overlap_exemption_from_envelopes(envs_dom, target_iv, all_ictal, false_domain):
    """Each element of envs_dom is a single interval (a,b) inside dom. Returns (hit, fa)."""
    hit = 0
    fa = 0
    for a, b in envs_dom:
        ov_t = _sec(intersect_intervals([(a, b)], target_iv))
        if ov_t > 1e-6:
            hit = 1
        ov_i_sum = _sec(intersect_intervals([(a, b)], all_ictal))
        if ov_i_sum <= 1e-6:
            fa += 1
    return hit, fa


def eval_overlap_fold(st, dom, all_ictal, decision, thr, refractory, event_gap=None):
    eg = max(float(st["step_sec"]), 2.0) if event_gap is None else float(event_gap)
    ev = group_detection_events(
        st["times"], st["det"], seg_ids=st["seg"], expected_dt=st["step_sec"],
        event_gap=eg, refractory=float(refractory), decision=decision, prob_threshold=float(thr),
    )
    envs_raw = overlap_envelopes_raw(ev, st["step_sec"])
    # Clip to dom and verify each envelope lies entirely inside one dom piece and inside monitoring domain
    envs_dom = []
    for a, b in envs_raw:
        pieces = intersect_intervals([(a, b)], dom)
        tot_len = _sec(pieces)
        assert abs(tot_len - (b - a)) <= 1e-4, ("envelope extends outside dom unexpectedly", a, b, tot_len)
        assert len(pieces) <= 1 or abs(tot_len - sum(float(y) - float(x) for x, y in pieces)) < 1e-6
        if pieces:
            covered_one = any(float(x) - 1e-6 <= a and b <= float(y) + 1e-6 for x, y in dom)
            assert covered_one, ("envelope straddles non-domain gap", a, b, dom[:5])
            assert len(pieces) == 1
            envs_dom.append((float(a), float(b)))
    onset, end = float(st["onset"]), float(st["end"])
    target_iv = [(onset, end)]
    hit = 0
    fa = 0
    first_hit_a = None
    for a, b in envs_dom:
        ov_t = _sec(intersect_intervals([(a, b)], target_iv))
        if ov_t > 1e-6:
            hit = 1
            if first_hit_a is None:
                first_hit_a = a
        ov_i_sum = sum(max(0.0, min(b, ib) - max(a, ia)) for ia, ib in all_ictal)
        if ov_i_sum <= 1e-6:
            fa += 1
    lat = float(max(0.0, first_hit_a - onset)) if hit and first_hit_a is not None else float("nan")
    false_domain = subtract_intervals(dom, all_ictal)
    fh = float(interval_hours(false_domain))
    mon_target_sec = _sec(intersect_intervals(target_iv, dom))

    # Independent numpy envelope-overlap cross-check (no intersect_intervals helper for envelope overlap)
    a_arr = np.array([x[0] for x in envs_dom], dtype=np.float64) if envs_dom else np.empty(0)
    b_arr = np.array([x[1] for x in envs_dom], dtype=np.float64) if envs_dom else np.empty(0)
    if len(a_arr):
        # per-envelope target overlap computed explicitly
        t_left = np.maximum(a_arr, onset)
        t_right = np.minimum(b_arr, end)
        ov_t_vec = np.maximum(0.0, t_right - t_left)
        ind_hit = bool((ov_t_vec > 1e-6).any())
        i_left = np.maximum(a_arr[:, None], np.array([x[0] for x in all_ictal], dtype=np.float64)[None, :]) if all_ictal else None
        if all_ictal:
            i_right = np.minimum(b_arr[:, None], np.array([x[1] for x in all_ictal], dtype=np.float64)[None, :])
            ov_i_mat = np.maximum(0.0, i_right - i_left)
            ind_ex = (ov_i_mat.sum(axis=1) > 1e-6)
        else:
            ind_ex = np.zeros(len(a_arr), dtype=bool)
        ind_fa = int((~ind_ex).sum())
        assert ind_hit == bool(hit) and ind_fa == int(fa), ("overlap independent cross-check failed", ind_hit, hit, ind_fa, fa)
    return {
        "hit": bool(hit), "fa": int(fa), "fh": fh, "latency": lat,
        "n_env": int(len(envs_dom)), "mon_target_sec": float(mon_target_sec),
        "envs_dom": envs_dom, "target_iv": target_iv, "false_domain": false_domain,
        "all_ictal": all_ictal, "dom": dom,
    }


# ==================== Overlap-exemption circular shift model (exact segment lookup table) ====================

def _intervals_to_ring(orig_ivs, dom_u, dom_w, dom_ps, L):
    """Map original intervals (intersected with dom) onto ring positions in [0,L], merged disjoint."""
    ring = []
    dom_iv = [(float(u), float(u + w)) for u, w in zip(dom_u, dom_w)]
    for a, b in intersect_intervals(orig_ivs, dom_iv):
        j = int(np.searchsorted(dom_u, float(a), side="right") - 1)
        j = max(0, min(len(dom_u) - 1, j))
        assert dom_u[j] - 1e-5 <= float(a) and float(b) <= dom_u[j] + dom_w[j] + 1e-5, ("ring piece straddle", a, b, j)
        ra = float(dom_ps[j]) + (float(a) - float(dom_u[j]))
        rb = float(dom_ps[j]) + (float(b) - float(dom_u[j]))
        ring.append((ra, rb))
    return _merge_disjoint_precise(ring)


def _merge_d_intervals_on_circle(d_ints, L):
    """d_ints: list of (lo,hi) intervals on real line representing d modulo L. Return sorted disjoint list inside [0,L]."""
    clipped = []
    for lo, hi in d_ints:
        lo, hi = float(lo), float(hi)
        if hi <= lo + 1e-12:
            continue
        # Wrap [lo, hi) (length < L) into [0, L) possibly split in two
        l0 = lo % L
        length = hi - lo
        if length >= L - 1e-9:
            clipped.append((0.0, L))
            continue
        e0 = l0 + length
        if e0 <= L:
            clipped.append((l0, min(L, e0)))
        else:
            clipped.append((l0, L))
            clipped.append((0.0, e0 - L))
    return _merge_disjoint_precise(clipped)


def build_ov_circle(dom, target_iv, all_ictal, envs_dom, ctx):
    dom_m = _merge_disjoint_precise(dom)
    dom_u = np.array([float(a) for a, b in dom_m], dtype=np.float64)
    dom_w = np.array([float(b) - float(a) for a, b in dom_m], dtype=np.float64)
    dom_ps = np.concatenate([[0.0], np.cumsum(dom_w)[:-1]]) if len(dom_u) else np.empty(0)
    L = float(dom_w.sum())
    assert L > 0.0 and len(dom_u) > 0

    # Envelope ring positions and lengths; assert each envelope lies in one dom piece and disjoint on ring
    x_list, len_list = [], []
    for a, b in envs_dom:
        a, b = float(a), float(b)
        j = int(np.searchsorted(dom_u, a, side="right") - 1)
        j = max(0, min(len(dom_u) - 1, j))
        assert dom_u[j] - 1e-6 <= a and b <= dom_u[j] + dom_w[j] + 1e-6, ("envelope outside single dom piece", a, b, j)
        x_m = float(dom_ps[j]) + (a - float(dom_u[j]))
        L_m = b - a
        assert L_m > 0.0 and L_m < L - 1.0, ("envelope length abnormal vs domain L", L_m, L)
        x_list.append(x_m)
        len_list.append(L_m)
    x_arr = np.array(x_list, dtype=np.float64) if x_list else np.empty(0, dtype=np.float64)
    len_arr = np.array(len_list, dtype=np.float64) if len_list else np.empty(0, dtype=np.float64)
    order = np.argsort(x_arr, kind="mergesort") if len(x_arr) else np.empty(0, dtype=np.int64)
    xs, ls = x_arr[order] if len(x_arr) else x_arr, len_arr[order] if len(len_arr) else len_arr
    for m in range(len(xs) - 1):
        assert xs[m] + ls[m] <= xs[m + 1] + 1e-5, ("ring envelopes overlap", m, xs[m], ls[m], xs[m + 1])
    M = len(xs)

    t_ring = _intervals_to_ring(target_iv, dom_u, dom_w, dom_ps, L)
    i_ring = _intervals_to_ring(all_ictal, dom_u, dom_w, dom_ps, L)

    eps = 1e-6
    # Periodic fixed intervals in s domain; q in (-1..3) covers [-L, 4L], containing every envelope [s, s+Lm]
    # for s in [0, 2L] and Lm < L (s + Lm < 3L).
    t_list, i_list = [], []
    for q in (-1, 0, 1, 2, 3):
        for a, b in t_ring:
            t_list.append((a + q * L, b + q * L))
        for a, b in i_ring:
            i_list.append((a + q * L, b + q * L))
    tA = np.array([x[0] for x in t_list], dtype=np.float64) if t_list else np.empty(0)
    tB = np.array([x[1] for x in t_list], dtype=np.float64) if t_list else np.empty(0)
    iA = np.array([x[0] for x in i_list], dtype=np.float64) if i_list else np.empty(0)
    iB = np.array([x[1] for x in i_list], dtype=np.float64) if i_list else np.empty(0)
    L2 = 2.0 * L
    a_all = np.concatenate([tA, iA]) if (len(tA) or len(iA)) else np.empty(0)
    b_all = np.concatenate([tB, iB]) if (len(tB) or len(iB)) else np.empty(0)

    breaks_d = [0.0, L]
    d_lo_all_h, d_hi_all_h = [], []
    d_lo_all_e, d_hi_all_e = [], []
    for m in range(M):
        xm, Lm = float(xs[m]), float(ls[m])
        s_min, s_max = max(0.0, xm), min(L2, xm + L)
        knots_set = [s_min, s_max]
        if len(a_all):
            cand = np.concatenate((a_all - Lm, a_all, b_all - Lm, b_all, a_all + eps - Lm, b_all - eps))
            cand = cand[(cand > s_min) & (cand < s_max)]
            knots_arr = np.concatenate((np.array(knots_set, dtype=np.float64), cand))
        else:
            knots_arr = np.array(knots_set, dtype=np.float64)
        knots = np.unique(knots_arr)
        if len(knots) < 2:
            continue
        mids = 0.5 * (knots[:-1] + knots[1:])
        s0, s1 = mids, mids + Lm
        if len(tA):
            t_ov_m = np.maximum(0.0, np.minimum(s1[:, None], tB[None, :]) - np.maximum(s0[:, None], tA[None, :])).sum(axis=1)
        else:
            t_ov_m = np.zeros(len(mids), dtype=np.float64)
        if len(iA):
            e_ov_m = np.maximum(0.0, np.minimum(s1[:, None], iB[None, :]) - np.maximum(s0[:, None], iA[None, :])).sum(axis=1)
            e_hit_m = e_ov_m > eps
        else:
            e_hit_m = np.zeros(len(mids), dtype=bool)
        h_m = t_ov_m > eps

        def _s_to_d_ints(mask_bool):
            out = []
            if not mask_bool.any():
                return out
            idx = np.flatnonzero(mask_bool)
            starts_i = idx[np.concatenate(([True], np.diff(idx) > 1))]
            ends_i = idx[np.concatenate((np.diff(idx) > 1, [True]))]
            for si, ei in zip(starts_i, ends_i):
                a_s = float(knots[int(si)])
                b_s = float(knots[int(ei) + 1])
                out.append((a_s - xm, b_s - xm))
            return out

        h_ints_d = _merge_disjoint_precise(_s_to_d_ints(h_m))
        e_ints_d = _merge_disjoint_precise(_s_to_d_ints(e_hit_m))
        for lo, hi in _merge_d_intervals_on_circle(h_ints_d, L):
            d_lo_all_h.append(lo)
            d_hi_all_h.append(hi)
            breaks_d.extend((lo, hi))
        for lo, hi in _merge_d_intervals_on_circle(e_ints_d, L):
            d_lo_all_e.append(lo)
            d_hi_all_e.append(hi)
            breaks_d.extend((lo, hi))

    # Exact integer sweep-line on sorted unique breakpoints in [0,L]
    bpts = np.unique(np.array([min(L, max(0.0, float(x))) for x in breaks_d] + [0.0, L], dtype=np.float64))
    bpts = np.unique(bpts)
    assert len(bpts) >= 2 and abs(bpts[0]) < 1e-9 and abs(bpts[-1] - L) < 1e-6
    nb_seg = len(bpts) - 1
    d_lo_h = np.array(d_lo_all_h, dtype=np.float64) if d_lo_all_h else np.empty(0)
    d_hi_h = np.array(d_hi_all_h, dtype=np.float64) if d_hi_all_h else np.empty(0)
    d_lo_e = np.array(d_lo_all_e, dtype=np.float64) if d_lo_all_e else np.empty(0)
    d_hi_e = np.array(d_hi_all_e, dtype=np.float64) if d_hi_all_e else np.empty(0)

    def _counts(lo_arr, hi_arr):
        if len(lo_arr) == 0:
            return np.zeros(nb_seg, dtype=np.int64)
        i0 = np.clip(np.searchsorted(bpts, lo_arr, side="left"), 0, nb_seg)
        i1 = np.clip(np.searchsorted(bpts, hi_arr, side="left"), 0, nb_seg)
        # If interval endpoints lie inside an existing segment only if equal to a breakpoint -> i0/i1 exact segment indices
        diff = np.zeros(nb_seg + 1, dtype=np.int64)
        np.add.at(diff, i0, 1)
        np.add.at(diff, i1, -1)
        return np.cumsum(diff[:-1]).astype(np.int64)

    cnt_h = _counts(d_lo_h, d_hi_h)
    cnt_e = _counts(d_lo_e, d_hi_e)
    assert np.all(cnt_h >= 0) and np.all(cnt_h <= M), ("cnt_h out of range", cnt_h.min() if len(cnt_h) else None)
    assert np.all(cnt_e >= 0) and np.all(cnt_e <= M), ("cnt_e out of range", cnt_e.min() if len(cnt_e) else None, M)
    const_hit = (cnt_h > 0).astype(np.int8)
    const_fa = (M - cnt_e).astype(np.int32)

    return {
        "L": L, "b_starts": bpts[:-1], "const_hit": const_hit, "const_fa": const_fa,
        "x_arr": x_arr, "len_arr": len_arr, "M": M,
        "tA": tA, "tB": tB, "iA": iA, "iB": iB,
        "envs_dom": envs_dom, "t_ring": t_ring, "i_ring": i_ring,
        "target_iv": target_iv, "all_ictal": all_ictal, "dom": dom_m,
        "ctx": ctx,
    }


def _score_ov_circle(fc, d_vals):
    d = np.asarray(d_vals, dtype=np.float64)
    if len(d) == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    L = fc["L"]
    r = np.mod(d, L)
    idx = np.searchsorted(fc["b_starts"], r, side="right") - 1
    idx = np.clip(idx, 0, len(fc["b_starts"]) - 1)
    return fc["const_hit"][idx].astype(np.int64), fc["const_fa"][idx].astype(np.int64)


def _brute_ov_circle_at_d(fc, d):
    """Independent brute scorer: direct interval-overlap algebra on unwrapped envelopes vs periodic fixed intervals.

    Completely bypasses b_starts/const_hit/const_fa lookup tables and sweep-line difference arrays.
    Uses isometry of piecewise-linear ring map (slope 1 on every dom piece) for overlap-length equivalence,
    and per-envelope original-coordinate intersect_intervals is cross-checked separately at d=0.
    """
    L = fc["L"]
    d_m = float(d) % L
    xs, ls = fc["x_arr"], fc["len_arr"]
    if len(xs) == 0:
        return 0, 0
    s0 = xs + d_m
    s1 = s0 + ls
    if len(fc["tA"]):
        t_ov = np.maximum(0.0, np.minimum(s1[:, None], fc["tB"][None, :]) - np.maximum(s0[:, None], fc["tA"][None, :])).sum(axis=1)
    else:
        t_ov = np.zeros(len(xs), dtype=np.float64)
    hit = int((t_ov > 1e-6).any())
    if len(fc["iA"]):
        i_ov = np.maximum(0.0, np.minimum(s1[:, None], fc["iB"][None, :]) - np.maximum(s0[:, None], fc["iA"][None, :])).sum(axis=1)
        ex = i_ov > 1e-6
    else:
        ex = np.zeros(len(xs), dtype=bool)
    fa = int((~ex).sum())
    return hit, fa


def _direct_orig_overlap_per_env(envs_dom, target_iv, all_ictal):
    t_secs, i_secs = [], []
    for a, b in envs_dom:
        t_secs.append(_sec(intersect_intervals([(a, b)], target_iv)))
        i_secs.append(_sec(intersect_intervals([(a, b)], all_ictal)))
    return np.array(t_secs, dtype=np.float64), np.array(i_secs, dtype=np.float64)


def preverify_ov_circle(fc, obs_hit, obs_fa, n_rand=24, seed=12345):
    L = fc["L"]
    assert L > 0.0 and fc["M"] >= 0
    # At d=0 check ring CDF-free brute AND original coordinate intersect_intervals per envelope
    h0, f0 = _score_ov_circle(fc, np.array([0.0]))
    hb0, fb0 = _brute_ov_circle_at_d(fc, 0.0)
    assert int(h0[0]) == int(obs_hit) and int(f0[0]) == int(obs_fa), (
        "ov circle d=0 mismatch vs direct obs", int(h0[0]), obs_hit, int(f0[0]), obs_fa)
    assert hb0 == int(obs_hit) and fb0 == int(obs_fa), ("ov brute d=0 mismatch vs direct obs", hb0, obs_hit, fb0, obs_fa)
    t_orig, i_orig = _direct_orig_overlap_per_env(fc["envs_dom"], fc["target_iv"], fc["all_ictal"])
    assert int((t_orig > 1e-6).any()) == int(obs_hit) and int((i_orig <= 1e-6).sum()) == int(obs_fa), "orig per-env d=0 tie failed"
    if fc["M"]:
        t_ring_d0 = np.maximum(0.0, np.minimum(fc["x_arr"][:, None] + fc["len_arr"][:, None], fc["tB"][None, :]) - np.maximum(fc["x_arr"][:, None], fc["tA"][None, :])).sum(axis=1) if len(fc["tA"]) else np.zeros(fc["M"])
        i_ring_d0 = np.maximum(0.0, np.minimum(fc["x_arr"][:, None] + fc["len_arr"][:, None], fc["iB"][None, :]) - np.maximum(fc["x_arr"][:, None], fc["iA"][None, :])).sum(axis=1) if len(fc["iA"]) else np.zeros(fc["M"])
        # envs_dom is in original order matching fc["envs_dom"]; x_arr/len_arr were built in envs_dom order
        assert np.all(np.abs(t_ring_d0 - t_orig) < 1e-5), ("d=0 ring vs orig target overlap seconds mismatch", np.max(np.abs(t_ring_d0 - t_orig)))
        assert np.all(np.abs(i_ring_d0 - i_orig) < 1e-5), ("d=0 ring vs orig ictal overlap seconds mismatch", np.max(np.abs(i_ring_d0 - i_orig)))

    rng = np.random.default_rng(seed)
    d_test = [float(x) for x in rng.uniform(0.0, L, size=n_rand)]
    d_test.extend([0.0, 1e-5, L - 1e-5])
    xs, ls = fc["x_arr"], fc["len_arr"]
    for m in range(min(len(xs), 8)):
        for edge in (xs[m], xs[m] + ls[m]):
            d_test.append(float((-edge) % L))
            for tpos in [x for ab in fc["t_ring"] for x in ab][:12]:
                for off in (-2e-5, 2e-5):
                    d_test.append(float((tpos - edge + off) % L))
            for ipos in [x for ab in fc["i_ring"] for x in ab][:12]:
                for off in (-2e-5, 2e-5):
                    d_test.append(float((ipos - edge + off) % L))
    d_arr = np.array(d_test, dtype=np.float64)
    hf, ff = _score_ov_circle(fc, d_arr)
    # Vectorized brute across all test shifts at once for speed
    s0 = xs[None, :] + (d_arr[:, None] % L)
    s1 = s0 + ls[None, :]
    if len(fc["tA"]):
        t_ov_all = np.maximum(0.0, np.minimum(s1[:, :, None], fc["tB"][None, None, :]) - np.maximum(s0[:, :, None], fc["tA"][None, None, :])).sum(axis=2)
        h_br = (t_ov_all > 1e-6).any(axis=1)
    else:
        h_br = np.zeros(len(d_arr), dtype=bool)
    if len(fc["iA"]):
        i_ov_all = np.maximum(0.0, np.minimum(s1[:, :, None], fc["iB"][None, None, :]) - np.maximum(s0[:, :, None], fc["iA"][None, None, :])).sum(axis=2)
        fa_br = (i_ov_all <= 1e-6).sum(axis=1)
    else:
        fa_br = np.full(len(d_arr), int(fc["M"]), dtype=np.int64)
    for i in range(len(d_arr)):
        assert int(hf[i]) == int(h_br[i]) and int(ff[i]) == int(fa_br[i]), (
            "ov circle brute mismatch at test shift", i, float(d_arr[i]), int(hf[i]), int(h_br[i]), int(ff[i]), int(fa_br[i]))


# ==================== Point circle with official eval_detection_events semantics ====================

def _official_point_score(ts, dom, target_seiz, all_ictal):
    ts_arr = np.asarray(ts, dtype=np.float64)
    ev = [{"t": float(x)} for x in ts_arr]
    r = eval_detection_events(ev, dom, target_seiz, all_ictal, max_latency_sec=None)
    hit = bool(r["successes"][0]) if r["successes"] else False
    fa = int(r["false_events"])
    lat = float(r["latencies"][0]) if (r["latencies"] and hit) else float("nan")
    false_dom = subtract_intervals(dom, all_ictal)
    ts_dom = ts_arr[time_in_intervals(ts_arr, dom)]
    in_t = (ts_dom >= target_seiz[0][0] - 1e-6) & (ts_dom <= target_seiz[0][1] + 1e-6)
    cat_t = in_t
    cat_f = (~in_t) & time_in_intervals(ts_dom, false_dom)
    n_dom = int(len(ts_dom))
    n_t = int(cat_t.sum())
    n_f_excl = int(cat_f.sum())
    n_other = int(n_dom - n_t - n_f_excl)
    assert n_other >= 0 and (n_t + n_f_excl + n_other == n_dom)
    assert bool(in_t.any()) == hit
    return {
        "hit": hit, "fa": fa, "lat": lat, "fh": float(r["false_hours"]),
        "ts_total": int(len(ts_arr)), "ts_in_dom": n_dom, "ts_out_dom": int(len(ts_arr) - n_dom),
        "ts_target": n_t, "ts_fa_excl": n_f_excl, "ts_other_dom": n_other,
    }


def build_pt_circle(dom, target_iv, false_domain, alert_ts):
    """Monitoring-time circle on effective domain dom_eff = union[a_k, b_k + 1e-6] (exact time_in_intervals domain).

    Every alert accepted by time_in_intervals(t, dom) lies inside dom_eff; mapping uses its exact containing
    dom_eff piece WITHOUT clamping to a ring seam, guaranteeing map_back(map_to_ring(t)) == t at d=0.
    """
    dom = _merge_disjoint_precise(dom)
    fa_m = _merge_disjoint_precise(false_domain)
    dom_eff = _merge_disjoint_precise([(float(a), float(b) + 1e-6) for a, b in dom])
    u_arr = np.array([float(a) for a, b in dom_eff], dtype=np.float64)
    v_arr = np.array([float(b) for a, b in dom_eff], dtype=np.float64)
    widths = v_arr - u_arr
    p_starts = np.concatenate([[0.0], np.cumsum(widths)[:-1]]) if len(widths) else np.empty(0)
    L = float(widths.sum())
    assert L > 0.0 and len(p_starts) > 0

    ar = np.asarray(sorted(float(x) for x in alert_ts), dtype=np.float64)
    # Call official time_in_intervals ONCE on original dom (it already embeds b+1e-6 tolerance once).
    in_dom_off = time_in_intervals(ar, dom)
    ar_in = ar[in_dom_off]
    if len(ar_in):
        pidx = np.clip(np.searchsorted(u_arr, ar_in, side="right") - 1, 0, len(u_arr) - 1)
        # Plain interval containment in dom_eff (no second tolerance application)
        assert np.all(ar_in >= u_arr[pidx] - 1e-9) and np.all(ar_in <= v_arr[pidx] + 1e-9), "alert not inside containing dom_eff interval"
        rel = ar_in - u_arr[pidx]
        a_arr = p_starts[pidx] + rel
        idx_rt = np.clip(np.searchsorted(p_starts, a_arr, side="right") - 1, 0, len(p_starts) - 1)
        orig_rt = u_arr[idx_rt] + (a_arr - p_starts[idx_rt])
        assert np.all(np.abs(orig_rt - ar_in) < 1e-8), ("round-trip mismatch at d=0", np.max(np.abs(orig_rt - ar_in)))
    else:
        a_arr = np.empty(0, dtype=np.float64)

    fa_m_eff = [(float(a), float(b)) for a, b in fa_m]
    return {
        "L": L, "p_starts": p_starts, "widths": widths, "u_arr": u_arr,
        "fa_starts": np.array([float(a) for a, b in fa_m_eff], dtype=np.float64),
        "fa_ends": np.array([float(b) for a, b in fa_m_eff], dtype=np.float64),
        "onset": float(target_iv[0][0]), "end": float(target_iv[0][1]),
        "alerts": a_arr, "fa_hours": interval_hours(fa_m),
    }


def _in_iv_vec_exact(arr, starts, ends):
    """Bit-for-bit same rule as fix_common.time_in_intervals (arr >= starts - 1e-6) & (arr <= ends + 1e-6)."""
    if len(starts) == 0 or arr.size == 0:
        return np.zeros(arr.shape, dtype=bool)
    pos = np.searchsorted(starts, arr, side="right") - 1
    pos_c = np.clip(pos, 0, len(starts) - 1)
    return (pos >= 0) & (arr >= starts[pos_c] - 1e-6) & (arr <= ends[pos_c] + 1e-6)


def _score_pt_circle(fc, d_vals):
    """Map rotated alerts back to original coordinates then apply exact official membership rules (no midpoint approx)."""
    d = np.asarray(d_vals, dtype=np.float64)
    B = len(d)
    out_h = np.zeros(B, dtype=np.int64)
    out_fa = np.zeros(B, dtype=np.int64)
    L, ar, ps, u_arr = fc["L"], fc["alerts"], fc["p_starts"], fc["u_arr"]
    if L <= 0 or len(ar) == 0 or len(ps) == 0:
        return out_h, out_fa
    rot = np.mod(ar[None, :] + d[:, None], L)
    # Exact piece index: piece j covers ring [ps_j, ps_j + width_j) for j < last; last piece covers up to L
    idx = np.clip(np.searchsorted(ps, rot, side="right") - 1, 0, len(ps) - 1)
    orig_x = u_arr[idx] + (rot - ps[idx])
    # All orig_x lie inside dom pieces by construction (piecewise linear inverse map); apply official target and FA masks
    t_mask = (orig_x >= fc["onset"] - 1e-6) & (orig_x <= fc["end"] + 1e-6)
    f_mask = _in_iv_vec_exact(orig_x, fc["fa_starts"], fc["fa_ends"])
    out_h = t_mask.any(axis=1).astype(np.int64)
    out_fa = f_mask.sum(axis=1).astype(np.int64)
    return out_h, out_fa


def preverify_pt_circle(fc, obs_hit, obs_fa, dom, target_seiz, all_ictal, n_rand=12, seed=777):
    h0, f0 = _score_pt_circle(fc, np.array([0.0]))
    assert int(h0[0]) == int(obs_hit) and int(f0[0]) == int(obs_fa), ("pt circle d=0 mismatch", h0, f0, obs_hit, obs_fa)
    rng = np.random.default_rng(seed)
    L = fc["L"]
    d_test = list(rng.uniform(0.0, L, size=n_rand)) + [0.0, 1e-5, L - 1e-5]
    # shifts placing each of up to 10 alerts exactly on segment ring starts or near target boundary ring positions
    for k in range(min(len(fc["alerts"]), 10)):
        a_pos = fc["alerts"][k]
        for j in range(0, len(fc["p_starts"]), max(1, len(fc["p_starts"]) // 10)):
            d_test.append(float((fc["p_starts"][j] - a_pos) % L))
            d_test.append(float((fc["p_starts"][j] + 1e-7 - a_pos) % L))
            d_test.append(float((fc["p_starts"][j] - 1e-7 - a_pos) % L))
    d_arr = np.array(d_test, dtype=np.float64)
    hc, fc_fa = _score_pt_circle(fc, d_arr)
    ps_list = [float(x) for x in fc["p_starts"]]
    u_list = [float(x) for x in fc["u_arr"]]
    w_list = [float(x) for x in fc["widths"]]
    for i, d in enumerate(d_arr):
        rot = np.mod(fc["alerts"] + float(d), L)
        # Independent inverse map via stdlib bisect_right (C binary search, distinct from np.searchsorted scoring path)
        orig_pts = []
        last_j = len(ps_list) - 1
        for r_val in rot.tolist():
            rv = float(r_val)
            if rv >= L:
                rv = 0.0
            j = bisect.bisect_right(ps_list, rv) - 1
            if j < 0:
                j = 0
            if j > last_j:
                j = last_j
            found = u_list[j] + (rv - ps_list[j])
            orig_pts.append(found)
        orig_arr = np.array(orig_pts, dtype=np.float64)
        assert np.all(time_in_intervals(orig_arr, dom)), "mapped-back point outside official time_in_intervals(dom)"
        br = _official_point_score(orig_arr, dom, target_seiz, all_ictal)
        assert int(hc[i]) == int(br["hit"]) and int(fc_fa[i]) == int(br["fa"]), (
            "pt circle vs official mismatch at shift", i, float(d), int(hc[i]), br["hit"], int(fc_fa[i]), br["fa"])


# ==================== Generic dual-scope Monte Carlo for pre-verified models ====================

def run_dual_mc(models, score_fn, obs_hit_key, obs_fa_key, fa_hours_list, n_rep, seed):
    """models: list of dicts each with 'p' and circle object. score_fn(circle_obj, d_vals_sec) -> (h_arr, fa_arr)."""
    B = int(n_rep)
    n_folds = len(models)
    assert B >= 1 and n_folds >= 1
    obs_h = int(sum(int(m[obs_hit_key]) for m in models))
    obs_fa = int(sum(int(m[obs_fa_key]) for m in models))
    obs_fh = float(sum(float(x) for x in fa_hours_list))
    assert obs_fh > 0.0
    pats = sorted({m["p"] for m in models})
    pat_col_groups = [np.array([mi for mi, m in enumerate(models) if m["p"] == p], dtype=np.int64) for p in pats]
    obs_macro = float(np.mean([sum(int(models[c]["hit"]) for c in cols) / float(len(cols)) for cols in pat_col_groups]))
    rng = np.random.default_rng(seed)
    out = {}
    for si, scope in enumerate(("fold", "patient")):
        if scope == "fold":
            U = rng.random(size=(B, n_folds))
        else:
            pu = rng.random(size=(B, len(pats)))
            pmap = {p: i for i, p in enumerate(pats)}
            for mi, m in enumerate(models):
                U[:, mi] = pu[:, pmap[m["p"]]]
        H_all = np.zeros((B, n_folds), dtype=np.int8)
        FA_all = np.zeros((B, n_folds), dtype=np.int32)
        chunk = 250
        for b0 in range(0, B, chunk):
            b1 = min(B, b0 + chunk)
            for mi, m in enumerate(models):
                L = m["L"]
                hh, ff = score_fn(m["circle"], U[b0:b1, mi] * L)
                assert np.all(hh >= 0) and np.all(hh <= 1)
                H_all[b0:b1, mi] = hh
                FA_all[b0:b1, mi] = ff
        nh = H_all.sum(axis=1).astype(np.int64)
        nfa = FA_all.sum(axis=1).astype(np.int64)
        macro_b = np.stack([H_all[:, cols].mean(axis=1) for cols in pat_col_groups], axis=1).mean(axis=1)
        n_ge = int(np.sum(nh >= obs_h))
        p_up = (1.0 + n_ge) / float(B + 1)
        out[scope] = {
            "null_exp_hits": float(nh.mean()),
            "null_exp_sn_micro": float(nh.mean()) / float(n_folds),
            "null_exp_sn_macro": float(macro_b.mean()),
            "p_up": float(p_up),
            "p_up_fmt": (f"<={1.0/(B+1):.4g}" if n_ge == 0 else f"{p_up:.4g}"),
            "null_mean_fa": float(nfa.mean()),
            "null_mean_far": float(nfa.mean()) / obs_fh,
            "null_fa_q025": float(np.quantile(nfa, 0.025)),
            "null_fa_q975": float(np.quantile(nfa, 0.975)),
        }
    out["obs_h"] = obs_h
    out["obs_fa"] = obs_fa
    out["obs_fh"] = obs_fh
    out["obs_macro"] = obs_macro
    return out


def aggregate_fold_records(recs):
    """recs have 'p','hit','fa','fh','latency' -> use PA.aggregate_det."""
    return PA.aggregate_det(recs)


# ==================== Part A and Part B execution on formal PD data ====================

def load_formal_pd(run_dir, cache_root):
    run_dir = Path(run_dir).expanduser().resolve()
    summary_path = run_dir / "summary.json"
    per_csv = run_dir / "per_patient_summary.csv"
    assert summary_path.is_file(), f"missing {summary_path}"
    assert per_csv.is_file(), f"missing {per_csv}"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    cfg_files = sorted(run_dir.glob("run_config_shard*.json"))
    cr = Path(cache_root).expanduser()
    if cfg_files:
        cfgs = [json.loads(p.read_text(encoding="utf-8")) for p in cfg_files]
        base_tc = cfgs[0]["train_config"]
        for c in cfgs[1:]:
            assert c["train_config"] == base_tc, "run_config_shard train_config mismatch"
        if "cache_root" in cfgs[0]:
            cr = Path(cfgs[0]["cache_root"])
    assert cr.is_dir(), f"cache_root not found: {cr}"

    fold_jsons = sorted((run_dir / "folds").glob("*.json"))
    folds = [json.loads(p.read_text(encoding="utf-8")) for p in fold_jsons]
    by_pat = {}
    for d in folds:
        assert all(k in d for k in ("patient", "heldout", "npz"))
        by_pat.setdefault(d["patient"], {})[int(d["heldout"])] = d
    assert set(by_pat.keys()) == set(PDNET_PATIENTS)

    streams, dom_by_fk, all_seiz_by_p, fold_keys = {}, {}, {}, []
    for p in PDNET_PATIENTS:
        meta = load_clean_cache_meta(Path(cr) / p)
        all_seiz_by_p[p] = meta["all_global_seizures_abs"]
        ks = sorted(by_pat[p].keys())
        exp_n = len(meta["evaluable_seizures_abs"])
        assert ks == list(range(exp_n)), (p, ks, exp_n)
        for k in ks:
            fj = by_pat[p][k]
            npz_path = Path(fj["npz"])
            if not npz_path.is_file():
                npz_path = run_dir / "folds" / f"{p}_k{k:03d}_probs.npz"
            npz_path = npz_path.resolve()
            assert run_dir in npz_path.parents and npz_path.is_file(), f"npz outside run_dir: {npz_path}"
            st = PA.load_fold_stream_local(npz_path)
            assert st["onset"] < st["end"]
            st["step"] = float(st["step_sec"])
            streams[(p, k)] = st
            dom_by_fk[(p, k)] = C.domain_intervals_from_mask(st["times"], np.ones(len(st["times"]), dtype=bool), st["step_sec"])
            fold_keys.append((p, k))
    assert len(fold_keys) == 98
    assert len(fold_keys) == int(summary["systems"]["fixed"]["detector_alone"]["folds"])
    return summary, per_csv, streams, dom_by_fk, all_seiz_by_p, fold_keys


def load_and_tieout_pathA_csv(prev_pathA_dir, streams, dom_by_fk, all_seiz_by_p, fold_keys):
    p_csv = Path(prev_pathA_dir).expanduser() / "table_fixed_grid.csv"
    assert p_csv.is_file(), f"missing previous Path A table_fixed_grid.csv: {p_csv}"
    rows = list(csv.DictReader(open(p_csv, encoding="utf-8-sig")))
    assert len(rows) == 45
    rows_by_ci = {int(r["ci"]): r for r in rows}
    assert sorted(rows_by_ci.keys()) == list(range(45))

    strict_grid = []
    for ci, cfg in enumerate(PA.FIXED_CONFIGS):
        r_ref = rows_by_ci[ci]
        assert r_ref["decision"] == cfg["decision"]
        assert abs(float(r_ref["theta"]) - float(cfg["thr"])) < 1e-12
        assert abs(float(r_ref["refractory_s"]) - float(cfg["refractory"])) < 1e-12
        recs_ci = []
        for fk in fold_keys:
            st = streams[fk]
            dom = dom_by_fk[fk]
            all_seiz = all_seiz_by_p[fk[0]]
            ts, m = PA.official_det_eval(st, dom, all_seiz, max(st["step_sec"], 2.0),
                                         cfg["refractory"], cfg["decision"], cfg["thr"])
            recs_ci.append({"p": fk[0], "k": fk[1], "ts": ts, "hit": m["hit"], "latency": m["latency"], "fa": m["fa"], "fh": m["fh"]})
        strict_grid.append(recs_ci)
        if ci == PA.BASE_CI:
            agg_b = aggregate_fold_records(recs_ci)
            # Also verify formal summary hard tie-out via PA.verify_formal_tieout on this fresh baseline
        agg = aggregate_fold_records(recs_ci)
        assert int(agg["hits"]) == int(r_ref["hits"]), ("Path A CSV hits mismatch", ci, agg["hits"], r_ref["hits"])
        assert int(agg["total_false_events"]) == int(r_ref["total_false_events"]), ("Path A CSV FA mismatch", ci)
        for name, a, b, tol in (
            ("sn_fold_micro", agg["sn_fold_micro"], float(r_ref["sn_fold_micro"]), 1e-12),
            ("sn_patient_macro", agg["sn_patient_macro"], float(r_ref["sn_patient_macro"]), 1e-12),
            ("far_pooled", agg["far_pooled"], float(r_ref["far_pooled"]), 1e-9),
            ("far_patient_macro", agg["far_patient_macro"], float(r_ref["far_patient_macro"]), 1e-9),
            ("latency_patient_macro", agg["latency_patient_macro"], float(r_ref["latency_patient_macro_s"]), 1e-9),
        ):
            assert abs(float(a) - float(b)) <= tol, ("Path A CSV field mismatch", ci, name, a, b)
    print("[tie-out OK] Fresh strict-start 45 configs match Path A table_fixed_grid.csv (hits, FA, Sn micro/macro, FAR pooled/macro, latency) 100%.", flush=True)
    return rows_by_ci, strict_grid


def run_partA(streams, dom_by_fk, all_seiz_by_p, fold_keys, summary, per_csv, pathA_rows_by_ci, strict_grid, n_rep, seed):
    t0 = time.time()
    # Formal baseline tie-out via locked PA.verify_formal_tieout
    base_agg = aggregate_fold_records(strict_grid[PA.BASE_CI])
    PA.verify_formal_tieout(base_agg, summary, per_csv)
    assert int(base_agg["hits"]) == 55, f"formal baseline expected 55 hits, got {base_agg['hits']}"

    print(f"[Part A pre 1/3] Evaluating {len(PA.FIXED_CONFIGS)} fixed configs under overlap-exemption ({len(fold_keys)} folds)...", flush=True)
    ov_fixed = []
    for ci, cfg in enumerate(PA.FIXED_CONFIGS):
        recs_ci = []
        for fk in fold_keys:
            st = streams[fk]
            r = eval_overlap_fold(st, dom_by_fk[fk], all_seiz_by_p[fk[0]],
                                  cfg["decision"], cfg["thr"], cfg["refractory"],
                                  event_gap=max(st["step_sec"], 2.0))
            recs_ci.append({
                "p": fk[0], "k": fk[1], "hit": r["hit"], "fa": r["fa"], "fh": r["fh"],
                "latency": r["latency"], "n_env": r["n_env"], "mon_target_sec": r["mon_target_sec"],
                "_eval": r,
            })
        ov_fixed.append(recs_ci)
        if (ci + 1) % 15 == 0:
            print(f"  ... overlap fixed eval {ci + 1}/45 ({time.time() - t0:.1f}s)", flush=True)

    # Observable subset info (target window overlap with dom > 1e-6 s)
    n_obs_mon = sum(1 for fi in range(len(fold_keys)) if ov_fixed[0][fi]["mon_target_sec"] > 1e-6)
    assert n_obs_mon >= 1
    print(f"[Part A] Monitored-target-observable folds: {n_obs_mon}/{len(fold_keys)}", flush=True)

    # OOF selectors (leak-isolated via locked PA.select_oof_config)
    overlap_cells = {}
    for fi, fk in enumerate(fold_keys):
        overlap_cells[fk] = {ci: ov_fixed[ci][fi] for ci in range(len(PA.FIXED_CONFIGS))}
    oof_jobs = []
    for tf in OOF_BUDGETS:
        chosen_ci_by_fk, tmet_by_fk, log_rows = {}, {}, []
        for fk in fold_keys:
            ci, tmet, fb_no_other, rows_c = PA.select_oof_config(
                fk, OOF_CAND_CIS, overlap_cells, float(tf), OOF_FALLBACK)
            assert ci in OOF_CAND_CIS
            # Leak perturbation invariance check (once per fold per budget, cheap)
            pert = {k2: v2 for k2, v2 in overlap_cells.items()}
            orig_cell = dict(pert[fk][ci])
            orig_cell["hit"] = not bool(orig_cell["hit"])
            orig_cell["fa"] = int(orig_cell["fa"]) + 999999
            pert_target = {k2: dict(v2) for k2, v2 in pert[fk].items()}
            pert_target[ci] = orig_cell
            pert[fk] = pert_target
            ci2, _tm2, _fb2, _rc2 = PA.select_oof_config(fk, OOF_CAND_CIS, pert, float(tf), OOF_FALLBACK)
            assert ci2 == ci, ("OOF leak invariance failed!", fk, tf, ci, ci2)
            chosen_ci_by_fk[fk] = ci
            tmet_by_fk[fk] = bool(tmet) and not fb_no_other
            log_rows.append({
                "budget_target_far": float(tf), "patient": fk[0], "fold_k": fk[1],
                "chosen_ci": int(ci), "chosen_label": PA.cfg_label(PA.FIXED_CONFIGS[ci]),
                "target_met_on_other_folds": bool(tmet_by_fk[fk]), "fallback_no_other_folds": bool(fb_no_other),
            })
        recs_oof = []
        for fi, fk in enumerate(fold_keys):
            ci = chosen_ci_by_fk[fk]
            src = ov_fixed[ci][fi]
            recs_oof.append(dict(src))
        oof_jobs.append({"target_far": float(tf), "recs": recs_oof, "log": log_rows,
                         "n_met_other_folds": sum(1 for v in tmet_by_fk.values() if v)})
        print(f"  OOF budget<={tf}/h: target-met-on-other-folds folds={oof_jobs[-1]['n_met_other_folds']}/98, "
              f"obs hits={sum(int(r['hit']) for r in recs_oof)}", flush=True)

    # Build and pre-verify ALL circle models BEFORE first Monte Carlo
    print(f"[Part A pre 2/3] Building & brute-verifying all overlap interval circle models BEFORE MC...", flush=True)
    ov_model_cache = {}  # key (ci, fi) -> model dict; exact same envelope signature shares pre-verified circle object
    sig_circle_cache = {}  # key (fi, exact_env_tuple) -> (fc, obs_hit, obs_fa) already brute-verified
    n_circle_models_verified = 0

    def get_verified_fixed_model(ci, fi):
        nonlocal n_circle_models_verified
        key = (ci, fi)
        if key not in ov_model_cache:
            fk = fold_keys[fi]
            r = ov_fixed[ci][fi]["_eval"]
            sig = (fi, tuple((float(a), float(b)) for a, b in r["envs_dom"]))
            if sig in sig_circle_cache:
                fc_slim, ch, cf = sig_circle_cache[sig]
                assert int(r["hit"]) == ch and int(r["fa"]) == cf, ("shared envelope sig but different obs score!", key)
            else:
                fc = build_ov_circle(r["dom"], r["target_iv"], r["all_ictal"], r["envs_dom"],
                                     ctx=(fk[0], fk[1], ci))
                preverify_ov_circle(fc, int(r["hit"]), int(r["fa"]), n_rand=24, seed=seed + ci * 1009 + fi * 37)
                fc_slim = {"L": fc["L"], "b_starts": fc["b_starts"],
                           "const_hit": fc["const_hit"], "const_fa": fc["const_fa"]}
                sig_circle_cache[sig] = (fc_slim, int(r["hit"]), int(r["fa"]))
                n_circle_models_verified += 1
            m = {
                "p": fk[0], "k": fk[1], "hit": int(r["hit"]), "fa": int(r["fa"]), "fh": float(r["fh"]),
                "L": fc_slim["L"], "circle": fc_slim, "obs_sn_f": float(r["hit"]),
            }
            ov_model_cache[key] = m
        return ov_model_cache[key]

    fixed_models = []
    for ci in range(len(PA.FIXED_CONFIGS)):
        models_ci = [get_verified_fixed_model(ci, fi) for fi in range(len(fold_keys))]
        fixed_models.append(models_ci)
        if (ci + 1) % 10 == 0 or ci + 1 == len(PA.FIXED_CONFIGS):
            print(f"  ... pre-verified overlap circles for fixed config {ci + 1}/45 ({time.time() - t0:.1f}s)", flush=True)
    print(f"[Part A pre 2/3 OK] {n_circle_models_verified} unique (ci,fold) overlap circle models verified before MC ({time.time() - t0:.1f}s).", flush=True)
    # Free bulky envelope copies in row dicts now that all MC circles are slim and pre-verified (keep scalar fields used downstream)
    for recs_ci in ov_fixed:
        for r in recs_ci:
            r.pop("_eval", None)

    # MC for 45 fixed tasks
    print(f"[Part A pre 3/3] Running B={n_rep} MC for 45 fixed + 4 OOF overlap tasks...", flush=True)
    fixed_rows_out, per_patient_rows, per_fold_rows = [], [], []
    for ci, cfg in enumerate(PA.FIXED_CONFIGS):
        models_ci = fixed_models[ci]
        job_seed = int(seed) + 101 * (ci + 1)
        mc = run_dual_mc(models_ci, _score_ov_circle, "hit", "fa", [m["fh"] for m in models_ci], n_rep, job_seed)
        agg = aggregate_fold_records(ov_fixed[ci])
        obs_hits = int(agg["hits"])
        assert int(mc["obs_h"]) == obs_hits and int(mc["obs_fa"]) == int(agg["total_false_events"])
        p_f, p_p = mc["fold"]["p_up"], mc["patient"]["p_up"]
        row = {
            "ci": ci, "config_label": PA.cfg_label(cfg), "decision": cfg["decision"], "theta": float(cfg["thr"]),
            "refractory_s": float(cfg["refractory"]), "is_baseline_ref_params": int(ci == PA.BASE_CI),
            "strict_sn_micro": float(pathA_rows_by_ci[ci]["sn_fold_micro"]),
            "strict_sn_macro": float(pathA_rows_by_ci[ci]["sn_patient_macro"]),
            "strict_far_pooled": float(pathA_rows_by_ci[ci]["far_pooled"]),
            "strict_p_fold": float(pathA_rows_by_ci[ci]["p_up_fold"]), "strict_p_pat": float(pathA_rows_by_ci[ci]["p_up_pat"]),
            "sn_fold_micro": agg["sn_fold_micro"], "sn_patient_macro": agg["sn_patient_macro"],
            "hits": int(agg["hits"]), "n_folds": int(agg["n_folds"]),
            "total_false_events": int(agg["total_false_events"]), "false_hours": float(agg["total_false_hours"]),
            "far_pooled": agg["far_pooled"], "far_patient_macro": agg["far_patient_macro"],
            "latency_patient_macro_s": agg["latency_patient_macro"], "latency_fold_median_s": agg["latency_fold_median"],
            "n_obs_monitored_folds": int(n_obs_mon),
            "null_exp_hits_fold": mc["fold"]["null_exp_hits"], "null_exp_hits_pat": mc["patient"]["null_exp_hits"],
            "null_exp_sn_macro_fold": mc["fold"]["null_exp_sn_macro"],
            "p_fold": p_f, "p_pat": p_p,
            "p_fold_fmt": mc["fold"]["p_up_fmt"], "p_pat_fmt": mc["patient"]["p_up_fmt"],
            "double_sig_005": bool(p_f < 0.05 and p_p < 0.05),
            "null_mean_fa_fold": mc["fold"]["null_mean_fa"], "null_mean_far_fold": mc["fold"]["null_mean_far"],
            "null_fa_q025_fold": mc["fold"]["null_fa_q025"], "null_fa_q975_fold": mc["fold"]["null_fa_q975"],
            "mc_seed": job_seed,
        }
        assert row["double_sig_005"] == (row["p_fold"] < 0.05 and row["p_pat"] < 0.05)
        fixed_rows_out.append(row)

        if ci == PA.BASE_CI or row["double_sig_005"]:
            for p in sorted({r["p"] for r in ov_fixed[ci]}):
                sub = [r for r in ov_fixed[ci] if r["p"] == p]
                h_p = sum(int(r["hit"]) for r in sub)
                fa_p = sum(int(r["fa"]) for r in sub)
                fh_p = sum(float(r["fh"]) for r in sub)
                per_patient_rows.append({
                    "ci": ci, "config_label": row["config_label"], "patient": p, "folds": len(sub),
                    "hits": h_p, "sn": h_p / float(len(sub)), "fa": fa_p, "fa_hours": fh_p,
                    "far": fa_p / fh_p if fh_p > 0 else float("nan"),
                })
        for fi, fk in enumerate(fold_keys):
            r = ov_fixed[ci][fi]
            per_fold_rows.append({
                "ci": ci, "patient": fk[0], "fold_k": fk[1], "n_env": r["n_env"], "hit": int(r["hit"]),
                "fa": r["fa"], "fa_hours": r["fh"], "latency": r["latency"], "mon_target_sec": r["mon_target_sec"],
            })
        if (ci + 1) % 10 == 0:
            print(f"  ... MC overlap fixed {ci + 1}/45 done ({time.time() - t0:.1f}s)", flush=True)

    # Subset MC on monitored-target-observable folds for fixed grid (all models already pre-verified)
    obs_sub_rows = []
    obs_indices = [fi for fi in range(len(fold_keys)) if ov_fixed[0][fi]["mon_target_sec"] > 1e-6]
    if len(obs_indices) < len(fold_keys):
        print(f"[Part A] Running observable-subset MC on n={len(obs_indices)} folds...", flush=True)
        for ci in range(len(PA.FIXED_CONFIGS)):
            models_sub = [fixed_models[ci][fi] for fi in obs_indices]
            job_seed = int(seed) + 500003 + 131 * (ci + 1)
            mc_sub = run_dual_mc(models_sub, _score_ov_circle, "hit", "fa", [m["fh"] for m in models_sub], n_rep, job_seed)
            h_sub = sum(int(ov_fixed[ci][fi]["hit"]) for fi in obs_indices)
            obs_sub_rows.append({
                "ci": ci, "n_obs_folds": len(obs_indices), "hits_obs": int(h_sub),
                "sn_obs_micro": h_sub / float(len(obs_indices)),
                "p_fold_obs": mc_sub["fold"]["p_up"], "p_pat_obs": mc_sub["patient"]["p_up"],
            })
    else:
        obs_sub_rows = []

    oof_rows_out = []
    oof_log_all = []
    oof_per_fold = []
    for oi, oj in enumerate(oof_jobs):
        recs = oj["recs"]
        models_oof = []
        for fi, fk in enumerate(fold_keys):
            ci = oj["log"][fi]["chosen_ci"]
            m_ref = fixed_models[ci][fi]  # exact same envelope model as verified fixed config ci on fold fi
            models_oof.append(dict(m_ref, p=fk[0], k=fk[1], hit=int(recs[fi]["hit"]), fa=int(recs[fi]["fa"]),
                                   fh=float(recs[fi]["fh"])))
        # Verify every model_oof's circle d=0 still matches chosen rec (guards mapping ci per fold)
        for fi, m_o in enumerate(models_oof):
            hh, ff = _score_ov_circle(m_o["circle"], np.array([0.0]))
            assert int(hh[0]) == int(m_o["hit"]) and int(ff[0]) == int(m_o["fa"]), ("OOF chosen model d=0 mismatch", fi)
        job_seed = int(seed) + 900001 + 173 * oi
        mc = run_dual_mc(models_oof, _score_ov_circle, "hit", "fa", [m["fh"] for m in models_oof], n_rep, job_seed)
        agg = aggregate_fold_records(recs)
        p_f, p_p = mc["fold"]["p_up"], mc["patient"]["p_up"]
        oof_rows_out.append({
            "scheme": f"OOF_overlap_exempt_剔sum_argmax与max(refr30固定)/预算{oj['target_far']:g}h",
            "target_far": float(oj["target_far"]), "fallback": OOF_FALLBACK,
            "n_candidates": len(OOF_CAND_CIS), "n_target_met_other_folds": int(oj["n_met_other_folds"]),
            "n_folds": int(agg["n_folds"]), "hits": int(agg["hits"]),
            "sn_fold_micro": agg["sn_fold_micro"], "sn_patient_macro": agg["sn_patient_macro"],
            "total_false_events": int(agg["total_false_events"]), "false_hours": float(agg["total_false_hours"]),
            "far_pooled": agg["far_pooled"], "far_patient_macro": agg["far_patient_macro"],
            "latency_patient_macro_s": agg["latency_patient_macro"], "latency_fold_median_s": agg["latency_fold_median"],
            "null_exp_hits_fold": mc["fold"]["null_exp_hits"], "null_exp_hits_pat": mc["patient"]["null_exp_hits"],
            "p_fold": p_f, "p_pat": p_p, "p_fold_fmt": mc["fold"]["p_up_fmt"], "p_pat_fmt": mc["patient"]["p_up_fmt"],
            "double_sig_005": bool(p_f < 0.05 and p_p < 0.05), "mc_seed": job_seed,
        })
        oof_log_all.extend(oj["log"])
        for fi, fk in enumerate(fold_keys):
            r = recs[fi]
            oof_per_fold.append({
                "budget_target_far": oj["target_far"], "patient": fk[0], "fold_k": fk[1],
                "chosen_ci": oj["log"][fi]["chosen_ci"], "hit": int(r["hit"]), "fa": r["fa"],
                "fa_hours": r["fh"], "latency": r["latency"],
            })

    return {
        "fixed_rows": fixed_rows_out, "oof_rows": oof_rows_out,
        "per_patient_rows": per_patient_rows, "per_fold_rows": per_fold_rows,
        "oof_log": oof_log_all, "oof_per_fold": oof_per_fold,
        "n_obs_monitored": int(n_obs_mon), "obs_subset_rows": obs_sub_rows,
        "n_overlap_circles_pre_mc_verified": n_circle_models_verified,
        "elapsed_sec": time.time() - t0,
    }


def run_partB(streams, dom_by_fk, all_seiz_by_p, fold_keys, n_rep, seed):
    t0 = time.time()
    emitters = list(EM.EMITTERS)
    assert emitters == ["OLD_REEMIT", "SEG_ISO_REEMIT", "SEG_START_REFR", "SEG_START_NOREFR"]

    # Build all jobs and pre-verify all point circles before any MC
    jobs = []
    all_models_pre = []
    for ti, th in enumerate(EM_THRS):
        for ei, em in enumerate(emitters):
            recs, pt_models = [], []
            for fi, fk in enumerate(fold_keys):
                st = streams[fk]
                p_ictal = np.asarray(st["det"], dtype=np.float64)[:, 4:7].max(axis=1)
                ts = EM.emit_point_ts(em, st, p_ictal, EM_K, EM_N, float(th), EM_REFR)
                assert np.all(np.diff(ts) > 0) or len(ts) <= 1
                dom = dom_by_fk[fk]
                all_ictal = all_seiz_by_p[fk[0]]
                false_dom = subtract_intervals(dom, all_ictal)
                # Local coordinate centering (subtract t_ref) for numerical exactness in point circle
                t_ref = float(dom[0][0])
                ts_loc = np.asarray(ts, dtype=np.float64) - t_ref
                dom_loc = [(float(a) - t_ref, float(b) - t_ref) for a, b in dom]
                false_loc = [(float(a) - t_ref, float(b) - t_ref) for a, b in false_dom]
                tgt_loc = [(float(st["onset"]) - t_ref, float(st["end"]) - t_ref)]
                alli_loc = [(float(a) - t_ref, float(b) - t_ref) for a, b in all_ictal]
                # Cross-check local vs original epoch official scoring on unshifted timestamps
                r_orig = _official_point_score(ts, dom, [(st["onset"], st["end"])], all_ictal)
                obs = _official_point_score(ts_loc, dom_loc, tgt_loc, alli_loc)
                assert obs["hit"] == r_orig["hit"] and obs["fa"] == r_orig["fa"], ("local vs epoch point score mismatch", fk, obs, r_orig)
                assert abs(obs["fh"] - r_orig["fh"]) < 1e-9

                fc = build_pt_circle(dom_loc, tgt_loc, false_loc, ts_loc)
                preverify_pt_circle(fc, int(obs["hit"]), int(obs["fa"]), dom_loc, tgt_loc, alli_loc,
                                    n_rand=12, seed=seed + ti * 100003 + ei * 1009 + fi * 31)
                recs.append({"p": fk[0], "k": fk[1], **obs})
                pt_models.append({
                    "p": fk[0], "k": fk[1], "hit": int(obs["hit"]), "fa": int(obs["fa"]), "fh": float(obs["fh"]),
                    "obs_sn_f": float(obs["hit"]), "L": fc["L"], "circle": fc,
                })
            job_seed = int(seed) + 700001 + 199 * (ti * 4 + ei)
            jobs.append({
                "th": float(th), "emitter": em, "recs": recs, "pt_models": pt_models, "job_seed": job_seed,
            })
    print(f"[Part B pre-verify OK] All {len(jobs)}x{len(fold_keys)} point circle models brute-verified against official eval_detection_events before MC ({time.time() - t0:.1f}s).", flush=True)

    rows_out, per_fold_out = [], []
    for ji, job in enumerate(jobs):
        pt_models = job["pt_models"]
        mc = run_dual_mc(pt_models, _score_pt_circle, "hit", "fa", [m["fh"] for m in pt_models], n_rep, job["job_seed"])
        recs = job["recs"]
        p_recs = {}
        for p in sorted({r["p"] for r in recs}):
            fms = [r for r in recs if r["p"] == p]
            hits_p = sum(1 for r in fms if r["hit"])
            fa_p = sum(r["fa"] for r in fms)
            fh_p = sum(r["fh"] for r in fms)
            lats = [r["lat"] for r in fms if r["hit"] and not math.isnan(r["lat"])]
            p_recs[p] = {"sn": hits_p / float(len(fms)), "far": fa_p / fh_p if fh_p > 0 else float("nan"),
                         "lat": float(np.mean(lats)) if lats else float("nan"), "fa": fa_p, "n": len(fms)}
        vals = list(p_recs.values())
        n_tot = sum(v["n"] for v in vals)
        hits_tot = sum(int(r["hit"]) for r in recs)
        fa_tot = sum(int(r["fa"]) for r in recs)
        fh_tot = sum(float(r["fh"]) for r in recs)
        sn_micro = hits_tot / float(n_tot)
        sn_macro = float(np.mean([v["sn"] for v in vals]))
        far_pool = fa_tot / fh_tot if fh_tot > 0 else float("nan")
        far_mac = float(np.mean([v["far"] for v in vals]))
        lats_mac = [v["lat"] for v in vals if not math.isnan(v["lat"])]
        lat_mac = float(np.mean(lats_mac)) if lats_mac else float("nan")
        assert int(mc["obs_h"]) == hits_tot and int(mc["obs_fa"]) == fa_tot
        p_f, p_p = mc["fold"]["p_up"], mc["patient"]["p_up"]
        rows_out.append({
            "th": job["th"], "emitter": job["emitter"], "emitter_cn": EMITTER_CN[job["emitter"]],
            "prob_input": "max_ictal_prob=det[:,4:7].max(axis=1)", "k": EM_K, "n": EM_N, "emit_interval_s": EM_REFR,
            "criterion": "official_point_t_alert_in_[onset,end],_FA_in_dom_minus_all_ictal",
            "n_folds": int(n_tot), "hits": hits_tot, "sn_fold_micro": sn_micro, "sn_patient_macro": sn_macro,
            "total_false_events": fa_tot, "false_hours": fh_tot, "far_pooled": far_pool, "far_patient_macro": far_mac,
            "latency_patient_macro_s": lat_mac,
            "ts_total_all_folds": int(sum(r["ts_total"] for r in recs)),
            "ts_in_dom_all_folds": int(sum(r["ts_in_dom"] for r in recs)),
            "ts_out_dom_all_folds": int(sum(r["ts_out_dom"] for r in recs)),
            "ts_target_all_folds": int(sum(r["ts_target"] for r in recs)),
            "null_exp_hits_fold": mc["fold"]["null_exp_hits"], "null_exp_hits_pat": mc["patient"]["null_exp_hits"],
            "null_exp_sn_macro_fold": mc["fold"]["null_exp_sn_macro"],
            "null_mean_fa_fold": mc["fold"]["null_mean_fa"], "null_mean_far_fold": mc["fold"]["null_mean_far"],
            "p_fold": p_f, "p_pat": p_p, "p_fold_fmt": mc["fold"]["p_up_fmt"], "p_pat_fmt": mc["patient"]["p_up_fmt"],
            "double_sig_005": bool(p_f < 0.05 and p_p < 0.05), "mc_seed": job["job_seed"],
        })
        for fk, r in zip(fold_keys, recs):
            per_fold_out.append({
                "th": job["th"], "emitter": job["emitter"], "patient": fk[0], "fold_k": fk[1],
                "hit": int(r["hit"]), "fa": r["fa"], "fa_hours": r["fh"], "latency": r["lat"],
                "ts_total": r["ts_total"], "ts_in_dom": r["ts_in_dom"], "ts_out_dom": r["ts_out_dom"],
                "ts_target": r["ts_target"], "ts_fa_excl": r["ts_fa_excl"], "ts_other_dom": r["ts_other_dom"],
            })
        print(f"  [Part B] {EMITTER_CN[job['emitter']]} th={job['th']}: Sn微={100*sn_micro:.2f}% ({hits_tot}/{n_tot}), "
              f"FA/h={far_pool:.4f}, 随机期望命中={mc['fold']['null_exp_hits']:.2f}, p_fold={p_f:.4g}, p_pat={p_p:.4g}", flush=True)
    return {"rows": rows_out, "per_fold_rows": per_fold_out, "elapsed_sec": time.time() - t0}


# ==================== Self-test and mini end-to-end dry-run ====================

def _synth_det_stream(onset, end, seed=0, dur=40000.0):
    rng = np.random.default_rng(seed)
    step = 2.0
    times = np.arange(step, dur + 1e-9, step, dtype=np.float64)
    # seg 1 split after 15000s to make 2 segments with a 100s non-domain gap
    seg = np.ones(len(times), dtype=np.int64)
    times = np.where(times > 15000.0, times + 100.0, times)
    seg = np.where(times > 15100.0 - 1e-6, 2, 1).astype(np.int64)
    det = np.zeros((len(times), 11), dtype=np.float64)
    det[:, 10] = 0.92
    det[:, 0] = 0.05
    det[:, 4] = 0.03

    def put_bump(t_center, width, cls=4, peak=0.92):
        m = (times >= t_center - width / 2.0) & (times <= t_center + width / 2.0)
        det[m] = 0.0
        det[m, 10] = 0.04
        det[m, cls] = peak
        det[m, 0] = 0.01

    # Target ictal activity
    for off in (5.0, 40.0, 90.0):
        put_bump(onset + off, 8.0, cls=4, peak=0.95)
    # Pre-onset bump starting before onset (tests overlap exemption!)
    put_bump(onset - 12.0, 20.0, cls=4, peak=0.92)  # spans [onset-22, onset-2] -> some overlap target, some before
    put_bump(onset - 40.0, 12.0, cls=5, peak=0.85)  # purely pre-onset
    # False alarm bumps
    put_bump(1200.0 + float(seed % 7), 10.0, cls=6, peak=0.88)
    put_bump(4200.0, 24.0, cls=4, peak=0.91)
    put_bump(8000.0, 6.0, cls=4, peak=0.65)
    return {
        "times": times, "seg": seg, "seg_raw": seg.copy(), "det": det,
        "onset": float(onset), "end": float(end), "step_sec": step, "step": step,
    }


def _self_test():
    t0 = time.time()
    print(f"Running self-test for {Path(__file__).name} ...", flush=True)

    # 1) Overlap exemption rule unit check vs strict-start
    st = _synth_det_stream(1000.0, 1100.0, seed=1)
    all_ictal = [(1000.0, 1100.0), (5000.0, 5100.0)]
    dom = domain_intervals_local(st)
    r_strict_ts, m_strict = PA.official_det_eval(st, dom, all_ictal, 2.0, 30.0, "argmax_ictal", 0.5)
    r_ov = eval_overlap_fold(st, dom, all_ictal, "argmax_ictal", 0.5, 30.0, event_gap=2.0)
    assert r_ov["fh"] > 0 and r_ov["mon_target_sec"] > 0
    # Construct direct envelope cases manually for exact rule assertions:
    target_iv = [(1000.0, 1100.0)]
    # envelope A starts before onset and overlaps 20s into target -> overlap-exempt HIT
    envA = [(980.0, 1020.0)]
    assert score_overlap_exemption_from_envelopes(envA, target_iv, all_ictal, None) == (1, 0)
    # envelope B overlaps only second seizure ictal [5000,5100] by 5s -> exempt from FA, no target hit
    envB = [(4995.0, 5005.0)]
    assert score_overlap_exemption_from_envelopes(envB, target_iv, all_ictal, None) == (0, 0)
    # envelope C purely in clean non-ictal -> 1 FA
    envC = [(3000.0, 3020.0)]
    assert score_overlap_exemption_from_envelopes(envC, target_iv, all_ictal, None) == (0, 1)
    # envelope D overlaps ictal by 0.5e-6 s (<1e-6 threshold) -> NOT exempt -> 1 FA; and overlap target by 0.5e-6 -> no hit
    envD = [(999.0, 1000.0 + 0.5e-6)]
    h_d, f_d = score_overlap_exemption_from_envelopes(envD, target_iv, all_ictal, None)
    assert h_d == 0 and f_d == 1, ("1e-6 threshold unit check failed", h_d, f_d)

    # 2) Overlap circle pre-verification on synthetic envelopes including wrap and multi-seam geometries
    for fi, (oa, ob) in enumerate([(1000.0, 1100.0), (5030.0, 5120.0), (12000.0, 12050.0)]):
        st_f = _synth_det_stream(oa, ob, seed=10 + fi)
        dom_f = domain_intervals_local(st_f)
        alli_f = [(oa, ob), (5000.0, 5100.0)]
        ev = group_detection_events(st_f["times"], st_f["det"], seg_ids=st_f["seg"], expected_dt=2.0,
                                    event_gap=2.0, refractory=10.0, decision="max_ictal_prob", prob_threshold=0.4)
        envs = overlap_envelopes_raw(ev, 2.0)
        r_eval = eval_overlap_fold(st_f, dom_f, alli_f, "max_ictal_prob", 0.4, 10.0)
        fc = build_ov_circle(dom_f, [(oa, ob)], alli_f, envs, ctx=("syn", fi))
        preverify_ov_circle(fc, int(r_eval["hit"]), int(r_eval["fa"]), n_rand=25, seed=99 + fi)

    # 3) Point circle verification vs official on synthetic timestamps near boundaries
    st_p = _synth_det_stream(2000.0, 2100.0, seed=3)
    dom_p = domain_intervals_local(st_p)
    on_l, end_l = 2000.0, 2100.0
    ts_test = np.array([on_l - 1e-4, on_l - 2e-6, on_l - 1e-6, on_l, on_l + 1.0, end_l, end_l + 1e-6,
                        end_l + 2e-6, 5000.0, 5000.5, 5005.0, 8000.0, dom_p[-1][1] - 0.5], dtype=np.float64)
    false_p = subtract_intervals(dom_p, [(on_l, end_l), (5000.0, 5100.0)])
    obs_p = _official_point_score(ts_test, dom_p, [(on_l, end_l)], [(on_l, end_l), (5000.0, 5100.0)])
    fc_p = build_pt_circle(dom_p, [(on_l, end_l)], false_p, ts_test)
    preverify_pt_circle(fc_p, int(obs_p["hit"]), int(obs_p["fa"]), dom_p, [(on_l, end_l)],
                        [(on_l, end_l), (5000.0, 5100.0)], n_rand=40, seed=123)

    # 4) Full mini end-to-end dry-run of Part A and Part B orchestration on synthetic multi-patient folds (tiny MC)
    syn_fks = [("chb01", 0), ("chb01", 1), ("chb01", 2), ("chb02", 0), ("chb02", 1), ("chb02", 2)]
    syn_streams, syn_dom, syn_all = {}, {}, {}
    for i, fk in enumerate(syn_fks):
        oa = 1000.0 + 10000.0 * i
        st_f = _synth_det_stream(oa, oa + 100.0, seed=100 + i)
        syn_streams[fk] = st_f
        syn_dom[fk] = domain_intervals_local(st_f)
        syn_all[fk[0]] = syn_all.get(fk[0], []) + [(oa, oa + 100.0)]

    # Mini overlap fixed evaluation + circle verification + MC (using first 4 fixed configs)
    syn_fixed_eval = []
    for ci in range(4):
        cfg = PA.FIXED_CONFIGS[ci]
        rows_ci = []
        for fk in syn_fks:
            r = eval_overlap_fold(syn_streams[fk], syn_dom[fk], syn_all[fk[0]],
                                  cfg["decision"], cfg["thr"], cfg["refractory"])
            rows_ci.append({"p": fk[0], "k": fk[1], "hit": r["hit"], "fa": r["fa"], "fh": r["fh"],
                            "latency": r["latency"], "n_env": r["n_env"], "mon_target_sec": r["mon_target_sec"], "_eval": r})
        syn_fixed_eval.append(rows_ci)
        models_ci = []
        for fi, fk in enumerate(syn_fks):
            r = rows_ci[fi]["_eval"]
            fc = build_ov_circle(r["dom"], r["target_iv"], r["all_ictal"], r["envs_dom"], ctx=("syn", ci, fi))
            preverify_ov_circle(fc, int(r["hit"]), int(r["fa"]), n_rand=15, seed=500 + fi)
            models_ci.append({"p": fk[0], "hit": int(r["hit"]), "fa": int(r["fa"]), "L": fc["L"], "circle": fc})
        mc = run_dual_mc(models_ci, _score_ov_circle, "hit", "fa", [r["fh"] for r in rows_ci], 128, 1000 + ci)
        assert mc["obs_h"] == sum(int(r["hit"]) for r in rows_ci)
        assert 0.0 < mc["fold"]["p_up"] <= 1.0 and 0.0 < mc["patient"]["p_up"] <= 1.0

    # OOF select on synthetic overlap cells using the full 8-candidate pool, plus leak perturbation invariance test
    needed_cis = sorted(set(OOF_CAND_CIS) | set(range(4)))
    syn_ov_all = {}
    for ci in needed_cis:
        cfg = PA.FIXED_CONFIGS[ci]
        syn_ov_all[ci] = [
            eval_overlap_fold(syn_streams[fk], syn_dom[fk], syn_all[fk[0]], cfg["decision"], cfg["thr"], cfg["refractory"])
            for fk in syn_fks
        ]
    syn_cells_oof = {fk: {ci: syn_ov_all[ci][fi] for ci in needed_cis} for fi, fk in enumerate(syn_fks)}
    for tf in OOF_BUDGETS:
        for fk in syn_fks:
            ci, tmet, fbn, _ = PA.select_oof_config(fk, OOF_CAND_CIS, syn_cells_oof, tf, OOF_FALLBACK)
            assert ci in OOF_CAND_CIS
            pert = {k2: dict(v2) for k2, v2 in syn_cells_oof.items()}
            for ci2 in needed_cis:
                bad = dict(pert[fk][ci2])
                bad["hit"] = not bool(bad["hit"])
                bad["fa"] = int(bad["fa"]) + 12345
                pert[fk][ci2] = bad
            ci_b, _, _, _ = PA.select_oof_config(fk, OOF_CAND_CIS, pert, tf, OOF_FALLBACK)
            assert ci_b == ci, ("self-test OOF invariance failed", fk, tf)

    # Mini Part B 4 emitters x 2 thresholds on synthetic streams (all 8 combos end-to-end)
    for th in EM_THRS:
        for em in EM.EMITTERS:
            models_b = []
            for fi, fk in enumerate(syn_fks):
                st_f = syn_streams[fk]
                p_ict = st_f["det"][:, 4:7].max(axis=1)
                ts = EM.emit_point_ts(em, st_f, p_ict, EM_K, EM_N, th, EM_REFR)
                dom_b = syn_dom[fk]
                alli_b = syn_all[fk[0]]
                t_ref = float(dom_b[0][0])
                dom_loc = [(a - t_ref, b - t_ref) for a, b in dom_b]
                false_loc = [(a - t_ref, b - t_ref) for a, b in subtract_intervals(dom_b, alli_b)]
                tgt_loc = [(st_f["onset"] - t_ref, st_f["end"] - t_ref)]
                alli_loc = [(a - t_ref, b - t_ref) for a, b in alli_b]
                ts_loc = ts - t_ref
                obs = _official_point_score(ts_loc, dom_loc, tgt_loc, alli_loc)
                fc = build_pt_circle(dom_loc, tgt_loc, false_loc, ts_loc)
                preverify_pt_circle(fc, int(obs["hit"]), int(obs["fa"]), dom_loc, tgt_loc, alli_loc, n_rand=10, seed=900 + fi)
                models_b.append({"p": fk[0], "hit": int(obs["hit"]), "fa": int(obs["fa"]), "L": fc["L"], "circle": fc})
            mc_b = run_dual_mc(models_b, _score_pt_circle, "hit", "fa", [1.0] * len(models_b), 64, 3000)
            assert 0.0 < mc_b["fold"]["p_up"] <= 1.0

    # Regression test for the exact server failure mode: fringe alerts within +-1e-6 s of dom piece edges across large gaps
    dom_fr = [(0.0, 100.0), (500.0, 600.0), (2000.0, 2100.0), (9000.0, 9100.0)]
    ts_fr = np.array([
        100.0 + 0.5e-6, 100.0 - 0.5e-6, 100.0, 0.0,
        500.0 - 0.5e-6, 500.0, 599.0, 600.0 + 0.5e-6, 600.0,
        2000.0 - 0.5e-6, 2000.0 + 0.5e-6, 2050.0,
        9099.0, 9100.0 + 0.5e-6,
    ], dtype=np.float64)
    alli_fr = [(2020.0, 2030.0), (9005.0, 9015.0)]
    on_fr, end_fr = 2010.0, 2110.0
    false_fr = subtract_intervals(dom_fr, alli_fr)
    obs_fr = _official_point_score(ts_fr, dom_fr, [(on_fr, end_fr)], alli_fr)
    fc_fr = build_pt_circle(dom_fr, [(on_fr, end_fr)], false_fr, ts_fr)
    preverify_pt_circle(fc_fr, int(obs_fr["hit"]), int(obs_fr["fa"]), dom_fr, [(on_fr, end_fr)], alli_fr,
                        n_rand=300, seed=98765)
    # Also stress 50 randomized multi-gap domains with dense fringe timestamps and 80 random shifts each
    rng_fr = np.random.default_rng(424242)
    for _s in range(50):
        dom_s = []
        cur_s = 0.0
        for _k in range(12):
            w_s = float(rng_fr.uniform(100.0, 3000.0))
            dom_s.append((cur_s, cur_s + w_s))
            cur_s += w_s + float(rng_fr.uniform(50.0, 5000.0))
        on_s = dom_s[5][0] + 300.0
        end_s = on_s + 80.0
        alli_s = [(on_s, end_s), (dom_s[8][0] + 100.0, dom_s[8][0] + 200.0)]
        cand_ts = []
        for a_s, b_s in dom_s:
            cand_ts.extend([a_s - 0.5e-6, a_s, a_s + 0.5e-6, b_s - 0.5e-6, b_s, b_s + 0.5e-6])
            for _q in range(5):
                cand_ts.append(float(rng_fr.uniform(a_s, b_s)))
        # extra random fringe gaps (outside dom, should be excluded by time_in_intervals consistently)
        for a_s, b_s in dom_s[:-1]:
            gap_mid = 0.5 * (b_s + a_s + 100.0)
            cand_ts.extend([b_s + 0.5e-6, b_s + 1.5e-6, a_s - 1.5e-6])
            _ = gap_mid
        ts_s = np.array(sorted(set(cand_ts)), dtype=np.float64)
        false_s = subtract_intervals(dom_s, alli_s)
        obs_s = _official_point_score(ts_s, dom_s, [(on_s, end_s)], alli_s)
        fc_s = build_pt_circle(dom_s, [(on_s, end_s)], false_s, ts_s)
        preverify_pt_circle(fc_s, int(obs_s["hit"]), int(obs_s["fa"]), dom_s, [(on_s, end_s)], alli_s,
                            n_rand=80, seed=1000 + _s)

    # Test make_zip + atomic JSON/CSV writers in isolated temp dir
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        jp = td_p / "t.json"
        atomic_write_json(jp, {"ok": True, "v": np.int64(3), "f": np.float64(0.5)})
        assert json.loads(jp.read_text(encoding="utf-8"))["ok"] is True
        cp = td_p / "t.csv"
        write_csv(cp, ["a", "b"], [{"a": 1, "b": 2}])
        zp = td_p / "t.zip"
        make_zip(zp, [jp, cp])
        with zipfile.ZipFile(zp) as zf:
            assert zf.testzip() is None and sorted(zf.namelist()) == ["t.csv", "t.json"]

    print(f"SELF_TEST_PASS ({time.time() - t0:.2f}s): overlap rule/1e-6 threshold, overlap & point circle brute checks (incl wrap/boundary), "
          f"mini dual-scope MC, OOF leak isolation, 4 emitters x 2 thresholds, zip/JSON/CSV writers all passed.", flush=True)


def domain_intervals_local(st):
    return domain_intervals_from_mask_local(st)


def domain_intervals_from_mask_local(st):
    return C.domain_intervals_from_mask(st["times"], np.ones(len(st["times"]), dtype=bool), st["step_sec"])


def write_csv_strict(path, rows):
    assert rows, f"empty rows for {path}"
    fields = list(rows[0].keys())
    fset = set(fields)
    for r in rows:
        assert set(r.keys()) == fset
    write_csv(path, fields, rows)
    return path


def run_formal(args):
    out_dir = Path(args.out).expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"输出目录已存在且非空，拒绝覆盖：{out_dir}。请换一个全新 --out 路径。")
    t_all = time.time()
    print(f"Script SHA-256: {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}", flush=True)
    print(f"[load] run_dir={args.run_dir} cache_root={args.cache_root}", flush=True)
    summary, per_csv, streams, dom_by_fk, all_seiz_by_p, fold_keys = load_formal_pd(args.run_dir, args.cache_root)
    for p in PDNET_PATIENTS:
        ivs = sorted((float(a), float(b)) for a, b in all_seiz_by_p[p])
        for ii in range(len(ivs) - 1):
            assert ivs[ii + 1][0] >= ivs[ii][1] - 1e-9, ("all_ictal intervals overlap internally", p, ivs[ii], ivs[ii + 1])
    print(f"[load OK] {len(fold_keys)} folds loaded. Loading & tying out previous Path A 45 fixed CSV...", flush=True)
    pathA_rows_by_ci, strict_grid = load_and_tieout_pathA_csv(args.prev_pathA_dir, streams, dom_by_fk, all_seiz_by_p, fold_keys)

    res_a = run_partA(streams, dom_by_fk, all_seiz_by_p, fold_keys, summary, per_csv,
                      pathA_rows_by_ci, strict_grid, args.n_rep, args.seed)
    print(f"[Part A DONE in {res_a['elapsed_sec']:.1f}s]", flush=True)
    res_b = run_partB(streams, dom_by_fk, all_seiz_by_p, fold_keys, args.n_rep, args.seed)
    print(f"[Part B DONE in {res_b['elapsed_sec']:.1f}s]", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    files = []
    files.append(write_csv_strict(out_dir / "overlap_vs_strict_fixed45.csv", res_a["fixed_rows"]))
    files.append(write_csv_strict(out_dir / "overlap_oof_summary.csv", res_a["oof_rows"]))
    files.append(write_csv_strict(out_dir / "overlap_oof_chosen_per_fold.csv", res_a["oof_log"]))
    files.append(write_csv_strict(out_dir / "overlap_oof_per_fold.csv", res_a["oof_per_fold"]))
    if res_a["per_patient_rows"]:
        files.append(write_csv_strict(out_dir / "overlap_selected_per_patient.csv", res_a["per_patient_rows"]))
    files.append(write_csv_strict(out_dir / "overlap_all_per_fold.csv", res_a["per_fold_rows"]))
    if res_a["obs_subset_rows"]:
        files.append(write_csv_strict(out_dir / "overlap_observable_subset_mc.csv", res_a["obs_subset_rows"]))
    files.append(write_csv_strict(out_dir / "det_alone_four_emitters.csv", res_b["rows"]))
    files.append(write_csv_strict(out_dir / "det_alone_emitter_per_fold.csv", res_b["per_fold_rows"]))

    self_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    summary_out = {
        "created_by": Path(__file__).name, "script_sha256": self_sha,
        "n_rep": int(args.n_rep), "seed": int(args.seed),
        "window_division": "window_division_2_PDNet_98fold_global_lt30min_merge",
        "overlap_exemption_rule": {
            "grouping": "locked group_detection_events, event_gap=max(step,2s), no cross-seg merge",
            "envelope": "[e['t'] - step_sec, e['t_end']) intersect dom; verified inside single dom piece",
            "hit": "envelope overlap with target [onset,end] > 1e-6 s (start before onset allowed)",
            "fa_exemption": "envelope exempt from FA iff total overlap seconds with all_ictal (union) > 1e-6 s",
            "fa_hours": "interval_hours(dom - all_ictal), fixed across random shifts",
            "latency": "max(0.0, first_hitting_envelope_start - onset)",
            "oof": {"candidates_ci": OOF_CAND_CIS, "budgets_h": list(OOF_BUDGETS), "fallback": OOF_FALLBACK},
        },
        "partB_params": {"prob": "max_ictal_prob", "k": EM_K, "n": EM_N, "emit_interval_s": EM_REFR,
                         "thresholds": list(EM_THRS), "criterion": "official eval_detection_events point rule"},
        "anchors": {
            "formal_detector_alone_tieout_passed": True, "formal_hits": 55, "formal_n_folds": 98,
            "pathA_fixed45_csv_tieout_passed": True,
        },
        "n_overlap_circles_pre_mc_verified": res_a["n_overlap_circles_pre_mc_verified"],
        "n_partB_point_circles_pre_mc_verified": 8 * len(fold_keys),
        "n_overlap_observable_target_folds": res_a["n_obs_monitored"],
        "pinned_sha256": PINNED,
        "input_run_dir": str(Path(args.run_dir).expanduser().resolve()),
        "input_prev_pathA_dir": str(Path(args.prev_pathA_dir).expanduser().resolve()),
        "partA_elapsed_sec": res_a["elapsed_sec"], "partB_elapsed_sec": res_b["elapsed_sec"],
        "total_elapsed_sec": time.time() - t_all,
        "overlap_fixed45_all": res_a["fixed_rows"], "overlap_oof_all": res_a["oof_rows"],
        "det_alone_four_emitters_all": res_b["rows"],
        "overlap_observable_subset_mc": res_a["obs_subset_rows"],
    }
    pj = out_dir / "det_overlap_4emit_summary.json"
    atomic_write_json(pj, summary_out)
    files.append(pj)

    lines_md = [
        "# PDNet Detector 允许重叠豁免重扫描 + Detector alone 4 发射器（窗口划分2，98 fold）",
        "",
        f"- 运行耗时：{time.time() - t_all:.1f} s；B={args.n_rep} 循环时间平移；纯 CPU。",
        f"- 锚点对账：正式 Detector alone 55/98 硬对账通过；严格起点 45 组与 Path A table_fixed_grid.csv 全量硬对账通过。",
        f"- 抽样前暴力对拍：重叠豁免 {res_a['n_overlap_circles_pre_mc_verified']} 组唯一 (ci,fold) 圆环模型全部通过；点口径 {8*len(fold_keys)} 个圆环模型全部通过。",
        f"- 目标窗可监控折数：{res_a['n_obs_monitored']}/98。",
        "",
        "## Detector alone 4 发射器（官方点判据，max_ictal_prob, k=9/n=15, 发射间隔30s）",
        "| th | 发射器 | Sn微 | Sn宏 | FA/h(pooled) | 随机期望命中(fold) | p_fold | p_pat |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in res_b["rows"]:
        lines_md.append(f"| {r['th']} | {r['emitter_cn']} | {100*r['sn_fold_micro']:.2f}% ({r['hits']}/{r['n_folds']}) | "
                        f"{100*r['sn_patient_macro']:.2f}% | {r['far_pooled']:.4f} | {r['null_exp_hits_fold']:.2f} | {r['p_fold_fmt']} | {r['p_pat_fmt']} |")
    lines_md += ["", "## 重叠豁免基线参数点对照（ci=2，argmax_ictal/refr30s）"]
    b_row = next(r for r in res_a["fixed_rows"] if r["ci"] == PA.BASE_CI)
    lines_md.append(
        f"- 严格起点：Sn微 {100*b_row['strict_sn_micro']:.2f}%、FAR pooled {b_row['strict_far_pooled']:.4f}/h；"
        f"允许重叠豁免：Sn微 {100*b_row['sn_fold_micro']:.2f}%（{b_row['hits']}/98）、FA {b_row['total_false_events']} 次、"
        f"FAR pooled {b_row['far_pooled']:.4f}/h（随机均值 {b_row['null_mean_far_fold']:.4f}/h）、p_fold={b_row['p_fold_fmt']}、p_pat={b_row['p_pat_fmt']}。"
    )
    lines_md += ["", "## 重叠豁免无偏 OOF（4 档预算）", "| 预算FAR(/h) | Sn微 | Sn宏 | FAR pooled(/h) | 随机期望命中 | p_fold | p_pat |",
                 "|---|---|---|---|---|---|---|"]
    for r in res_a["oof_rows"]:
        lines_md.append(f"| {r['target_far']} | {100*r['sn_fold_micro']:.2f}% ({r['hits']}/98) | {100*r['sn_patient_macro']:.2f}% | "
                        f"{r['far_pooled']:.4f} | {r['null_exp_hits_fold']:.2f} | {r['p_fold_fmt']} | {r['p_pat_fmt']} |")
    md_p = out_dir / "SUMMARY.md"
    atomic_write_text(md_p, "\n".join(lines_md) + "\n")
    files.append(md_p)

    zip_path = out_dir / "pdnet_det_overlap_4emit_v2_review.zip"
    make_zip(zip_path, files)
    dst = publish_review(zip_path)

    print("\n==================== SUMMARY ====================", flush=True)
    print(md_p.read_text(encoding="utf-8"), flush=True)
    print(f"[zip OK] {zip_path}", flush=True)
    print(f"[review published] {dst}", flush=True)
    print(f"DET OVERLAP + 4EMIT DONE ({time.time() - t_all:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p05_pdnet" / "main_classbal_eq9"))
    ap.add_argument("--cache-root", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "pdnet"))
    ap.add_argument("--prev-pathA-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p05_pdnet" / "det_pathA_offline_20261230"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p05_pdnet" / "det_overlap_4emit_v2_20261231"))
    ap.add_argument("--n-rep", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
        return
    run_formal(args)


if __name__ == "__main__":
    main()
