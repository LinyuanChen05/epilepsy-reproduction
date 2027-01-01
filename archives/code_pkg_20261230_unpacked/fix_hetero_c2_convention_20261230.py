#!/usr/bin/env python
"""Heterogeneous 'prediction + detection' system under C2 continuous-coverage convention.

NEW standalone script; pure CPU; read-only on formal runs and caches. Reuses (imports, never
modifies) locked, server-verified modules:
  - fix_hetero_repnet_pdnet_clean_20261230 (SHA256 5dbad2c5...): identical 75 strict same-target
    zero-leakage pairs and common domain M / false_domain (same 224.02h false-hour denominator).
  - fix_repnet_v4_rescore_conventions_20261230 (SHA256 36aaf0db...): interval envelope circle
    builder/scorer and brute-force unglue verifier used for single-model C2.

C2 hit criterion for every method: physical intervals S_iv overlap the target interval with
positive duration (>1e-6 s), NO point-timestamp-in-window requirement. Two target windows are
scored side-by-side on shared false_domain:
  C2_pre: target [-35m, -5m) (pure pre-onset SOP coverage) intersected with M;
  C2_sys: target [-35m, end) (system-level window incl SPH/ictal confirmation coverage) ∩ M.
Effective state intervals S_iv per method (all subsets of M):
  S1_C2           : RepNet raw k-of-n run envelopes (refractory=0) ∩ M (same envelope rule as C2).
  Strategy_A_C2   : gate open state intervals G_open = merge([t_pred, t_pred+G]) ∩ M.
  Strategy_B_C2   : PDNet confirmed detection envelopes from official gated group_detection_events
                    ([e.t - step_P, e.t_end]) ∩ G_open (physical confirmed-alarm spans under gate).
  PD_det_alone_C2 : ungated PD detection event envelopes ∩ M (always-on reference).

Random baseline: interval-envelope circle shifts on monitoring-time concatenated domain M
(shared phase between pre and sys circle of each pair). Scope 'pair' (independent shift per pair)
and 'patient' (phase shared across pairs of same patient), B default 5000, upper-tail one-sided p.
Every fc_pre and fc_sys passes brute-force unglue interval-algebra verification at d=0 and 8 random
shifts per pair BEFORE Monte Carlo.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from fix_common_20261229 import (
    merge_intervals, intersect_intervals, interval_hours, group_detection_events,
    kofn_alert_events, apply_mmcd, load_clean_cache_meta, atomic_write_json,
    write_csv, make_zip, publish_review, isolated_review_env,
)
from fix_hetero_repnet_pdnet_clean_20261230 import (
    load_fold_index, find_strict_pairs, build_pair_base, AUDIT_EXPECT_PAIRS_PER_PATIENT,
    _load_rep_stream, _load_pd_stream,
)
from fix_repnet_v4_rescore_conventions_20261230 import _iv_sec


def _build_triple_circle(domain_M, t_pre, t_sys, false_domain, S_iv):
    """Pure-geometry concatenation of domain M into elementary pieces cut ONLY at boundaries of
    t_pre / t_sys / false_domain. Each piece carries three independent boolean masks (a piece may
    be neutral: all False). Because every piece is a real original sub-interval with unit slope
    mapping to circle, overlap lengths and seam-aware FA component counts on circle equal exact
    original interval algebra on brute-force unglued intervals (verified per pair before random)."""
    dom = merge_intervals(domain_M)
    cuts = set()
    for lst in (dom, t_pre, t_sys, false_domain):
        for a, b in lst:
            cuts.update((float(a), float(b)))
    cuts = sorted(cuts)
    segs = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] - cuts[i] > 1e-9]
    pieces = []
    for a, b in segs:
        mid = 0.5 * (a + b)
        if h_open_local(mid, dom):
            pieces.append((a, b, h_open_local(mid, t_pre), h_open_local(mid, t_sys), h_open_local(mid, false_domain)))
    assert pieces and abs(sum(b - a for a, b, *_ in pieces) - sum(b - a for a, b in dom)) < 1e-4
    u = np.array([p[0] for p in pieces], dtype=np.float64)
    w = np.array([p[1] - p[0] for p in pieces], dtype=np.float64)
    ps = np.concatenate([[0.0], np.cumsum(w)[:-1]])
    L = float(w.sum())
    P = len(pieces)
    seam_join = np.zeros(P, dtype=bool)
    for i in range(P - 1):
        seam_join[i] = (pieces[i + 1][0] - pieces[i][1]) <= 1e-9
    m_pre = np.array([p[2] for p in pieces], dtype=bool)
    m_sys = np.array([p[3] for p in pieces], dtype=bool)
    m_fa = np.array([p[4] for p in pieces], dtype=bool)

    # Map S_iv (already subset of M) per piece onto circle slot so interval interiors stay disjoint
    A = []
    s_dom = intersect_intervals(S_iv, dom)
    for i in range(P):
        ui, wi = pieces[i][0], w[i]
        p0 = float(ps[i])
        for a, b in intersect_intervals(s_dom, [(pieces[i][0], pieces[i][1])]):
            x = max(p0, min(p0 + wi, p0 + (a - ui)))
            y = max(p0, min(p0 + wi, p0 + (b - ui)))
            if y - x > 1e-12:
                A.append((x, y))
    a_lo = np.array([x for x, _ in A], dtype=np.float64) if A else np.empty(0, dtype=np.float64)
    a_len = np.array([y - x for x, y in A], dtype=np.float64) if A else np.empty(0, dtype=np.float64)
    return {
        "L": L, "ps": ps, "pw": w, "u": u, "seam_join": seam_join,
        "m_pre": m_pre, "m_sys": m_sys, "m_fa": m_fa, "A_lo": a_lo, "A_len": a_len,
        "t_pre": t_pre, "t_sys": t_sys, "false_domain": false_domain, "domain_M": dom,
        "fa_hours": interval_hours(false_domain),
    }


def h_open_local(x, ivs):
    for a, b in ivs:
        if float(a) <= float(x) < float(b):
            return True
    return False


def _overlap_sec_vec(lo, hi, pieces_mask, ps, pw):
    B = lo.shape[0]
    tot = np.zeros(B, dtype=np.float64)
    for i in np.flatnonzero(pieces_mask):
        p0, p1 = float(ps[i]), float(ps[i] + pw[i])
        tot += np.maximum(0.0, np.minimum(hi, p1) - np.maximum(lo, p0)).sum(axis=1)
    return tot


def _score_triple_circle(fc, d_vals):
    d = np.asarray(d_vals, dtype=np.float64)
    B = len(d)
    ps, pw, L = fc["ps"], fc["pw"], fc["L"]
    A_lo, A_len = fc["A_lo"], fc["A_len"]
    if len(A_lo) == 0 or L <= 0 or B == 0:
        zf = np.zeros(B, dtype=np.float64)
        return zf, zf.copy(), np.zeros(B, dtype=np.int64), zf.copy()
    s1 = np.mod(A_lo[None, :] + d[:, None], L)
    e1u = s1 + A_len[None, :]
    lo = np.concatenate([s1, np.zeros_like(s1)], axis=1)
    hi = np.concatenate([np.minimum(e1u, L), np.maximum(e1u - L, 0.0)], axis=1)

    pre_sec = _overlap_sec_vec(lo, hi, fc["m_pre"], ps, pw)
    sys_sec = _overlap_sec_vec(lo, hi, fc["m_sys"], ps, pw)

    # FA seconds and seam-aware component count on m_fa pieces only
    fa_sec = np.zeros(B, dtype=np.float64)
    n_loc_l, tr_l, tl_l, idx_l = [], [], [], []
    for i in np.flatnonzero(fc["m_fa"]):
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
        n_loc_l.append((valid_o & (lo_o > prev_max + 1e-9)).sum(axis=1))
        tl_l.append(np.where(valid, c_lo, np.inf).min(axis=1) <= p0 + 1e-9)
        tr_l.append(np.where(valid, c_hi, -np.inf).max(axis=1) >= p1 - 1e-9)
        idx_l.append(int(i))
    if idx_l:
        fa_ep = sum(n_loc_l, np.zeros(B, dtype=np.int64))
        for k in range(len(idx_l) - 1):
            i0, i1 = idx_l[k], idx_l[k + 1]
            if i1 == i0 + 1 and fc["seam_join"][i0]:
                fa_ep = fa_ep - (tr_l[k] & tl_l[k + 1]).astype(np.int64)
    else:
        fa_ep = np.zeros(B, dtype=np.int64)
    return pre_sec, sys_sec, fa_ep, fa_sec


def _brute_orig_shift(fc, d):
    ps, pw, u_arr, L = fc["ps"], fc["pw"], fc["u"], fc["L"]
    lin = []
    for x, ln in zip(fc["A_lo"].tolist(), fc["A_len"].tolist()):
        s = (x + float(d)) % L
        for a, b in ((s, min(s + ln, L)), (0.0, max(s + ln - L, 0.0))):
            if b > a + 1e-12:
                lin.append((a, b))
    orig = []
    for c, e in lin:
        for i in range(len(ps)):
            p0 = float(ps[i])
            lo, hi = max(c, p0), min(e, p0 + float(pw[i]))
            if hi > lo + 1e-12:
                orig.append((float(u_arr[i]) + (lo - p0), float(u_arr[i]) + (hi - p0)))
    return merge_intervals(orig)


def verify_triple_circle(m, n_random_shifts=8):
    fc, obs, S_iv = m["fc"], m["obs"], m["S_iv"]
    p0, s0, fep0, fs0 = _score_triple_circle(fc, np.array([0.0]))
    assert (int(p0[0] > 1e-6) == obs["hit_pre"] and int(s0[0] > 1e-6) == obs["hit_sys"]
            and int(fep0[0]) == obs["fa_count"] and abs(float(fs0[0]) - obs["fa_state_sec"]) < 1e-4)
    rng = np.random.default_rng(20261250 + abs(hash(m["pair_key"])) % 100000)
    ds = [0.0] + list(rng.uniform(0.0, fc["L"], size=n_random_shifts))
    for d in ds:
        ps_c, ss_c, fa_c, fs_c = _score_triple_circle(fc, np.array([d]))
        orig = _brute_orig_shift(fc, d)
        ref_fiv = merge_intervals(intersect_intervals(orig, fc["false_domain"]))
        ref_pre = _iv_sec(intersect_intervals(orig, fc["t_pre"]))
        ref_sys = _iv_sec(intersect_intervals(orig, fc["t_sys"]))
        assert int(fa_c[0]) == len(ref_fiv), f"fa_ep mismatch at d={d}: {fa_c[0]} vs {len(ref_fiv)}"
        assert abs(float(fs_c[0]) - _iv_sec(ref_fiv)) < 1e-4
        assert abs(float(ps_c[0]) - ref_pre) < 1e-4 and abs(float(ss_c[0]) - ref_sys) < 1e-4

C2_METHODS = ("S1_C2", "Strategy_A_C2", "Strategy_B_C2", "PD_det_alone_C2")
C2_METHOD_CN = {
    "S1_C2": "RepNet 单独 C2（原始段包络覆盖公共域基准）",
    "Strategy_A_C2": "策略 A · C2（门控开启状态区间覆盖）",
    "Strategy_B_C2": "策略 B · C2（门控内 PD 确认段包络覆盖）",
    "PD_det_alone_C2": "PDNet 检测单独常开 · C2（确认段包络覆盖参照）",
}


def score_c2_pair(S_iv, domain_M, t_pre_mon, t_sys_mon, false_domain, duty_pct):
    fa_segs = merge_intervals(intersect_intervals(S_iv, false_domain))
    fa_ep = int(len(fa_segs))
    fa_sec = _iv_sec(fa_segs)
    fa_hours = interval_hours(false_domain)
    assert fa_hours > 0.0
    pre_sec = _iv_sec(intersect_intervals(S_iv, t_pre_mon))
    sys_sec = _iv_sec(intersect_intervals(S_iv, t_sys_mon))
    pre_denom = _iv_sec(t_pre_mon)
    sys_denom = _iv_sec(t_sys_mon)
    hit_pre = int(pre_sec > 1e-6)
    hit_sys = int(sys_sec > 1e-6)
    return {
        "hit_pre": hit_pre, "hit_sys": hit_sys, "n_targets": 1,
        "fa_count": fa_ep, "fa_hours": float(fa_hours), "fa_state_sec": float(fa_sec),
        "fa_time_pct": (100.0 * fa_sec / (fa_hours * 3600.0)),
        "target_cov_pre_sec": float(pre_sec), "target_cov_pre_denom_sec": float(pre_denom),
        "target_cov_sys_sec": float(sys_sec), "target_cov_sys_denom_sec": float(sys_denom),
        "pre_cov_pct": (100.0 * pre_sec / pre_denom) if pre_denom > 0 else float("nan"),
        "sys_cov_pct": (100.0 * sys_sec / sys_denom) if sys_denom > 0 else float("nan"),
        "gate_duty_pct": float(duty_pct),
    }


def build_pair_c2_entries(pb, rep_probs, k_p, n_p, thr_r, refr_r, gate_sec):
    st_R, st_P, M = pb["rep_st"], pb["pd_st"], pb["M"]
    t_pre_mon = intersect_intervals(M, pb["t_pre"])
    t_sys_mon = intersect_intervals(M, pb["t_sys"])
    fd = pb["false_domain"]

    # S1 raw run envelopes (identical envelope rule to single-model C2: [e.t - win, e.t_end] on refractory=0 runs)
    ev_raw = kofn_alert_events(st_R["times"], rep_probs, k_p, n_p, thr_r, refractory=0.0,
                               seg_ids=st_R["seg"], expected_dt=st_R["step"])
    raw_env = merge_intervals([(float(e["t"]) - st_R["win"], float(e["t_end"])) for e in ev_raw])
    S_s1 = intersect_intervals(raw_env, M)

    # Gates from raw RepNet issue times inside M
    ts_raw = np.array([float(e["t"]) for e in ev_raw], dtype=np.float64)
    from fix_hetero_repnet_pdnet_clean_20261230 import h_open_mask
    t_g = ts_raw[h_open_mask(ts_raw, M)] if len(ts_raw) else np.empty(0, dtype=np.float64)
    G_raw = merge_intervals([(float(t), float(t) + float(gate_sec)) for t in t_g])
    G_open = intersect_intervals(G_raw, M)
    gate_duty = 100.0 * interval_hours(G_open) / interval_hours(M)

    # PD detection inside gates (official group_detection_events with active_mask)
    active_mask = h_open_mask(st_P["times"], G_open)
    gated_ev = group_detection_events(
        st_P["times"], st_P["det"], seg_ids=st_P["seg"], expected_dt=st_P["step_sec"],
        event_gap=pb["eff_event_gap"], refractory=30.0, decision="argmax_ictal",
        prob_threshold=0.5, active_mask=active_mask)
    env_b = merge_intervals([(float(e["t"]) - st_P["step_sec"], float(e["t_end"])) for e in gated_ev])
    S_b = intersect_intervals(env_b, G_open)

    # PD always on reference
    det_all = group_detection_events(
        st_P["times"], st_P["det"], seg_ids=st_P["seg"], expected_dt=st_P["step_sec"],
        event_gap=pb["eff_event_gap"], refractory=30.0, decision="argmax_ictal", prob_threshold=0.5)
    env_pd = merge_intervals([(float(e["t"]) - st_P["step_sec"], float(e["t_end"])) for e in det_all])
    S_pd = intersect_intervals(env_pd, M)

    S_map = {
        "S1_C2": (S_s1, 100.0),
        "Strategy_A_C2": (G_open, gate_duty),
        "Strategy_B_C2": (S_b, gate_duty),
        "PD_det_alone_C2": (S_pd, 100.0),
    }
    metrics_out, models_out = {}, {}
    for mname in C2_METHODS:
        S_iv, duty = S_map[mname]
        m = score_c2_pair(S_iv, M, t_pre_mon, t_sys_mon, fd, duty)
        m["p"] = pb["p"]
        m["pair_key"] = pb["pair_key"]
        metrics_out[mname] = m
        fc = _build_triple_circle(M, t_pre_mon, t_sys_mon, fd, S_iv)
        models_out[mname] = {
            "p": pb["p"], "pair_key": pb["pair_key"], "fc": fc,
            "S_iv": S_iv, "obs": m, "observable": bool(pb["pre_mon_h"] > 0.0 and pb["sys_mon_h"] > 0.0),
        }
    return metrics_out, models_out


def verify_c2_models(models):
    for m in models:
        verify_triple_circle(m, n_random_shifts=8)


def _macro_from_mat(mat2d, pat_cols):
    return float(np.mean(np.stack([mat2d[:, c].mean(axis=1) for c in pat_cols], axis=1).mean(axis=1)))


def run_c2_dual_random(models, n_rep, seed):
    B = int(n_rep)
    n = len(models)
    assert n > 0
    obs_hp = int(sum(m["obs"]["hit_pre"] for m in models))
    obs_hs = int(sum(m["obs"]["hit_sys"] for m in models))
    obs_fa = int(sum(m["obs"]["fa_count"] for m in models))
    obs_fh = float(sum(m["obs"]["fa_hours"] for m in models))
    obs_fsec = float(sum(m["obs"]["fa_state_sec"] for m in models))
    denom_sec = obs_fh * 3600.0
    pats = sorted({m["p"] for m in models})
    pat_cols = [np.array([mi for mi, m in enumerate(models) if m["p"] == p], dtype=np.int64) for p in pats]

    def macro_mean(H):
        return float(np.stack([H[:, c].mean(axis=1) for c in pat_cols], axis=1).mean())

    rng = np.random.default_rng(seed)
    scopes = {}
    for scope in ("pair", "patient"):
        U = np.empty((B, n), dtype=np.float64)
        if scope == "pair":
            U[:] = rng.random(size=(B, n))
        else:
            pu = rng.random(size=(B, len(pats)))
            pmap = {p: i for i, p in enumerate(pats)}
            for mi, m in enumerate(models):
                U[:, mi] = pu[:, pmap[m["p"]]]
        HP = np.empty((B, n), dtype=np.int8)
        HS = np.empty((B, n), dtype=np.int8)
        FA = np.empty((B, n), dtype=np.int32)
        FSEC = np.empty((B, n), dtype=np.float64)
        chunk = 200
        for b0 in range(0, B, chunk):
            b1 = min(B, b0 + chunk)
            hpc = np.zeros((b1 - b0, n), dtype=np.int8)
            hsc = np.zeros((b1 - b0, n), dtype=np.int8)
            fac = np.zeros((b1 - b0, n), dtype=np.int32)
            fsc = np.zeros((b1 - b0, n), dtype=np.float64)
            for mi, m in enumerate(models):
                ds = U[b0:b1, mi] * m["fc"]["L"]
                pre_sec, sys_sec, fa_p, fsec_p = _score_triple_circle(m["fc"], ds)
                hp = (pre_sec > 1e-6).astype(np.int8)
                hs = (sys_sec > 1e-6).astype(np.int8)
                hpc[:, mi] = hp
                hsc[:, mi] = hs
                fac[:, mi] = fa_p
                fsc[:, mi] = fsec_p
            HP[b0:b1] = hpc
            HS[b0:b1] = hsc
            FA[b0:b1] = fac
            FSEC[b0:b1] = fsc
        nhp, nhs, nfa = HP.sum(axis=1).astype(np.int64), HS.sum(axis=1).astype(np.int64), FA.sum(axis=1).astype(np.int64)
        ge_p, ge_s = int(np.sum(nhp >= obs_hp)), int(np.sum(nhs >= obs_hs))
        p_pre = (1.0 + ge_p) / float(B + 1)
        p_sys = (1.0 + ge_s) / float(B + 1)
        fsec_tot = FSEC.sum(axis=1)
        scopes[scope] = {
            "obs_hits_pre": obs_hp, "obs_hits_sys": obs_hs, "n_targets": int(n),
            "null_expected_hits_pre": float(nhp.mean()), "null_expected_sn_pre_micro": float(nhp.mean()) / n,
            "null_expected_hits_sys": float(nhs.mean()), "null_expected_sn_sys_micro": float(nhs.mean()) / n,
            "null_expected_sn_pre_macro": macro_mean(HP), "null_expected_sn_sys_macro": macro_mean(HS),
            "p_pre_upper": p_pre, "p_pre_formatted": (f"<={1.0/(B+1):.4g}" if ge_p == 0 else f"{p_pre:.4g}"),
            "p_sys_upper": p_sys, "p_sys_formatted": (f"<={1.0/(B+1):.4g}" if ge_s == 0 else f"{p_sys:.4g}"),
            "obs_fa": obs_fa, "fa_hours": obs_fh, "obs_far_per_h": obs_fa / obs_fh,
            "null_mean_fa": float(nfa.mean()), "null_mean_far_per_h": float(nfa.mean()) / obs_fh,
            "obs_fa_time_pct": 100.0 * obs_fsec / denom_sec,
            "null_mean_fa_time_pct": float((100.0 * fsec_tot / denom_sec).mean()),
        }
    return scopes


def summarize_c2(rows):
    n = len(rows)
    hp = sum(r["hit_pre"] for r in rows)
    hs = sum(r["hit_sys"] for r in rows)
    fa = sum(r["fa_count"] for r in rows)
    fh = sum(r["fa_hours"] for r in rows)
    fa_sec = sum(r["fa_state_sec"] for r in rows)
    pats = sorted({r["p"] for r in rows})
    p_pre, p_sys, p_far, pp = [], [], [], {}
    for p in pats:
        pr = [r for r in rows if r["p"] == p]
        p_hp = sum(r["hit_pre"] for r in pr)
        p_hs = sum(r["hit_sys"] for r in pr)
        p_fa = sum(r["fa_count"] for r in pr)
        p_fh = sum(r["fa_hours"] for r in pr)
        p_pre.append(p_hp / len(pr))
        p_sys.append(p_hs / len(pr))
        if p_fh > 0:
            p_far.append(p_fa / p_fh)
        pp[p] = {"patient": p, "pairs": len(pr), "hit_pre": p_hp, "hit_sys": p_hs,
                 "sn_pre_pct": 100.0 * p_hp / len(pr), "sn_sys_pct": 100.0 * p_hs / len(pr),
                 "fa": p_fa, "far_per_h": (p_fa / p_fh) if p_fh > 0 else None}
    pre_secs = sum(r["target_cov_pre_sec"] for r in rows)
    pre_den = sum(r["target_cov_pre_denom_sec"] for r in rows)
    sys_secs = sum(r["target_cov_sys_sec"] for r in rows)
    sys_den = sum(r["target_cov_sys_denom_sec"] for r in rows)
    return {
        "pairs": n, "hit_pre": hp, "hit_sys": hs,
        "sn_pre_micro": hp / n, "sn_sys_micro": hs / n,
        "sn_pre_macro": float(np.mean(p_pre)), "sn_sys_macro": float(np.mean(p_sys)),
        "fa_count": fa, "fa_hours": fh, "far_per_h": fa / fh,
        "far_macro": float(np.mean(p_far)) if p_far else float("nan"),
        "fa_time_pct": 100.0 * fa_sec / (fh * 3600.0),
        "pre_cov_pct_pooled": (100.0 * pre_secs / pre_den) if pre_den > 0 else float("nan"),
        "sys_cov_pct_pooled": (100.0 * sys_secs / sys_den) if sys_den > 0 else float("nan"),
        "gate_duty_pct": float(np.mean([r["gate_duty_pct"] for r in rows])),
        "per_patient": pp,
    }


def run_pipeline(args):
    t0 = time.time()
    rep_run, pd_run = Path(args.rep_run_dir), Path(args.pd_run_dir)
    rs = json.loads((rep_run / "summary.json").read_text(encoding="utf-8"))
    ps = json.loads((pd_run / "summary.json").read_text(encoding="utf-8"))
    strict_totals = bool(getattr(args, "strict_formal_totals", True))
    if strict_totals:
        assert int(rs["total_folds"]) == 100 and not rs["allow_partial"]
        assert int(ps["total_folds"]) == 98 and not ps["allow_partial_pilot_flag"]
        rep_pats = list(rs["patients_requested"])
    else:
        rep_pats = sorted({str(json.loads(f.read_text(encoding="utf-8")).get("patient", f.stem.split("_k")[0])) for f in (rep_run / "folds").glob("*.json")})
    pd_pats = sorted({str(json.loads(f.read_text(encoding="utf-8"))["patient"]) for f in (pd_run / "folds").glob("*.json")})
    common_pats = sorted(set(rep_pats) & set(pd_pats))
    if strict_totals:
        assert len(common_pats) == 17

    lc = rs["label_config"]
    sph_c, sop_c = float(lc["sph_sec"]), float(lc["sop_sec"])
    k_p, n_p = int(rs["k_of_n"][0]), int(rs["k_of_n"][1])
    refr_r, mmcd_d = float(rs["refractory_sec"]), int(rs["mmcd_D"])

    print(f"[phase 1] matching strict zero-leakage pairs (expect {args.expect_pairs})...", flush=True)
    rep_idx = load_fold_index(rep_run, "rep", rep_pats, int(rs["total_folds"]))
    pd_idx = load_fold_index(pd_run, "pd", pd_pats, int(ps["total_folds"]))
    rep_metas = {p: load_clean_cache_meta(Path(args.rep_cache) / p) for p in rep_pats}
    pd_metas = {p: load_clean_cache_meta(Path(args.pd_cache) / p) for p in pd_pats}
    pairs_info = find_strict_pairs(rep_idx, pd_idx, rep_metas, pd_metas, common_pats)
    assert len(pairs_info) == int(args.expect_pairs), f"pairs {len(pairs_info)} != expect {args.expect_pairs}"
    if strict_totals and int(args.expect_pairs) == 75:
        got_pp = {}
        for m in pairs_info:
            got_pp[m["p"]] = got_pp.get(m["p"], 0) + 1
        assert got_pp == AUDIT_EXPECT_PAIRS_PER_PATIENT, f"{got_pp} != audit counts"

    pbs, probs_cache = [], {}
    for i, pi in enumerate(pairs_info):
        rst, pst = _load_rep_stream(pi["rep_npz"]), _load_pd_stream(pi["pd_npz"])
        pb = build_pair_base(pi, rst, pst, rep_metas[pi["p"]], pd_metas[pi["p"]], sph_c, sop_c)
        pb["idx"] = i
        pbs.append(pb)
        probs_cache[i] = {
            "mmcd_causal_mc": apply_mmcd(rst["pred_mc1"], rst["seg"], D=mmcd_d, causal=True),
            "base_eval": rst["pred_eval"],
        }

    configs = [
        ("causal_MMCD_G900s", "mmcd_causal_mc", 900.0),
        ("causal_MMCD_G1800s_MAIN", "mmcd_causal_mc", 1800.0),
        ("causal_MMCD_G3600s", "mmcd_causal_mc", 3600.0),
        ("base_eval_G900s", "base_eval", 900.0),
        ("base_eval_G1800s", "base_eval", 1800.0),
        ("base_eval_G3600s", "base_eval", 3600.0),
    ]
    prepared = []
    for cfg_tag, rmode, gsec in configs:
        per_method_rows = {m: [] for m in C2_METHODS}
        per_method_mods = {m: [] for m in C2_METHODS}
        for pb in pbs:
            mets, mods = build_pair_c2_entries(pb, probs_cache[pb["idx"]][rmode], k_p, n_p, 0.5, refr_r, gsec)
            for m in C2_METHODS:
                per_method_rows[m].append(mets[m])
                per_method_mods[m].append(mods[m])
        for m in C2_METHODS:
            verify_c2_models(per_method_mods[m])
            prepared.append({"cfg": cfg_tag, "rmode": rmode, "gate_sec": gsec, "method": m,
                             "rows": per_method_rows[m], "models": per_method_mods[m]})
    print(f"[pre-verify OK] {len(prepared)} C2 jobs x {len(pbs)} pairs (both pre & sys interval circles brute-force verified at d=0 & 8 shifts) in {time.time()-t0:.1f}s", flush=True)

    jobs_out, jobs_csv, per_p_csv = [], [], []
    for ji, pj in enumerate(prepared, 1):
        seed_j = int(args.seed) + ji * 41
        scopes = run_c2_dual_random(pj["models"], args.n_rep, seed_j)
        obs = summarize_c2(pj["rows"])
        obs_ex = summarize_c2([r for r in pj["rows"] if r["p"] != "chb08"])
        sub_mask = [m["observable"] for m in pj["models"]]
        sub_rows = [r for r, ok in zip(pj["rows"], sub_mask) if ok]
        sub_models = [m for m, ok in zip(pj["models"], sub_mask) if ok]
        obs_sub = summarize_c2(sub_rows)
        sub_scopes = run_c2_dual_random(sub_models, args.n_rep, seed_j + 99991)
        jobs_out.append({
            "config": pj["cfg"], "rmode": pj["rmode"], "gate_sec": pj["gate_sec"], "method": pj["method"],
            "method_cn": C2_METHOD_CN[pj["method"]], "obs_full": obs, "obs_excl_chb08": obs_ex,
            "obs_subset": obs_sub, "random_full": scopes, "random_subset": sub_scopes,
        })
        rf, rp = scopes["pair"], scopes["patient"]
        rsf, rsp = sub_scopes["pair"], sub_scopes["patient"]
        print(f"[done {ji:02d}/{len(prepared)}] {pj['cfg']} {pj['method']}: C2_pre={o_pct(obs['sn_pre_micro'])} C2_sys={o_pct(obs['sn_sys_micro'])} "
              f"FA/h={obs['far_per_h']:.3f} 亮灯={obs['fa_time_pct']:.2f}% p_pre={rf['p_pre_formatted']}/{rp['p_pre_formatted']} "
              f"p_sys={rf['p_sys_formatted']}/{rp['p_sys_formatted']} | sub_pre={o_pct(obs_sub['sn_pre_micro'])} p={rsf['p_pre_formatted']}/{rsp['p_pre_formatted']}", flush=True)
        jobs_csv.append({
            "config": pj["cfg"], "gate_sec": pj["gate_sec"], "method": pj["method"],
            "pairs": obs["pairs"], "hit_pre": obs["hit_pre"], "hit_sys": obs["hit_sys"],
            "c2_pre_micro": obs["sn_pre_micro"], "c2_pre_macro": obs["sn_pre_macro"],
            "c2_sys_micro": obs["sn_sys_micro"], "c2_sys_macro": obs["sn_sys_macro"],
            "fa_count": obs["fa_count"], "fa_hours": obs["fa_hours"], "far_per_h": obs["far_per_h"], "far_macro": obs["far_macro"],
            "fa_time_pct": obs["fa_time_pct"], "pre_cov_pct": obs["pre_cov_pct_pooled"], "gate_duty_pct": obs["gate_duty_pct"],
            "null_pre_h": rf["null_expected_hits_pre"], "null_sys_h": rf["null_expected_hits_sys"],
            "p_pre_pair": rf["p_pre_upper"], "p_pre_pat": rp["p_pre_upper"],
            "p_sys_pair": rf["p_sys_upper"], "p_sys_pat": rp["p_sys_upper"],
            "null_far_per_h": rf["null_mean_far_per_h"], "null_fa_time_pct": rf["null_mean_fa_time_pct"],
            "sub_pairs": obs_sub["pairs"], "sub_pre_micro": obs_sub["sn_pre_micro"], "sub_sys_micro": obs_sub["sn_sys_micro"],
            "sub_p_pre_pair": rsf["p_pre_upper"], "sub_p_pre_pat": rsp["p_pre_upper"],
            "excl_chb08_pre": obs_ex["sn_pre_micro"], "excl_chb08_sys": obs_ex["sn_sys_micro"], "excl_chb08_far": obs_ex["far_per_h"],
        })
        for p in sorted(obs["per_patient"].keys()):
            r = {"config": pj["cfg"], "method": pj["method"]}
            r.update(obs["per_patient"][p])
            per_p_csv.append(r)

    # Direct stdout tables
    main_c = "causal_MMCD_G1800s_MAIN"
    print("\n================ 表 A：主配置 C2 口径异构总表（G=30min 因果 MMCD，全配对分母） ================", flush=True)
    print("C2 判据 = 有效物理区间 S_iv 与目标窗正重叠（>1e-6s）；误报分母统一为公共误报域 fa_hours；p 为 pair/patient 尺度上侧随机 p", flush=True)
    for j in jobs_out:
        if j["config"] != main_c:
            continue
        o, rf, rp = j["obs_full"], j["random_full"]["pair"], j["random_full"]["patient"]
        print(f"\n【{j['method']}】 {j['method_cn']}", flush=True)
        print(f"  C2_pre 覆盖命中: {o['hit_pre']}/{o['pairs']} ({100*o['sn_pre_micro']:.2f}% 微 / {100*o['sn_pre_macro']:.2f}% 宏) | 随机期望 {rf['null_expected_hits_pre']:.2f} ({100*rf['null_expected_sn_pre_micro']:.2f}%) | p={rf['p_pre_formatted']}/{rp['p_pre_formatted']} | 目标覆盖均值 {o['pre_cov_pct_pooled']:.2f}%", flush=True)
        print(f"  C2_sys 覆盖命中: {o['hit_sys']}/{o['pairs']} ({100*o['sn_sys_micro']:.2f}% 微 / {100*o['sn_sys_macro']:.2f}% 宏) | 随机期望 {rf['null_expected_hits_sys']:.2f} ({100*rf['null_expected_sn_sys_micro']:.2f}%) | p={rf['p_sys_formatted']}/{rp['p_sys_formatted']}", flush=True)
        print(f"  误报与亮灯: FA段数={o['fa_count']} (随机期望均值 {rf['null_mean_fa']:.1f}) FA/h={o['far_per_h']:.4f} (随机 {rf['null_mean_far_per_h']:.4f}) | 亮灯时间占比={o['fa_time_pct']:.2f}% (随机 {rf['null_mean_fa_time_pct']:.2f}%) | 占空比={o['gate_duty_pct']:.2f}%", flush=True)

    print("\n================ 表 B：策略 B 的 C2 结果随门控时长与第一级概率模式变化 ================", flush=True)
    print("配置                  | 方法         | C2_pre命中(Sn)       | C2_sys命中(Sn)       | FA/h   | 亮灯%  | 占空%  | p_pre(pair/pat)       | p_sys(pair/pat)", flush=True)
    for j in jobs_out:
        if j["method"] not in ("Strategy_A_C2", "Strategy_B_C2"):
            continue
        o, rf, rp = j["obs_full"], j["random_full"]["pair"], j["random_full"]["patient"]
        print(f"{j['config']:<21s} | {j['method']:<12s} | {o['hit_pre']:2d}/75 ({100*o['sn_pre_micro']:5.2f}%) | {o['hit_sys']:2d}/75 ({100*o['sn_sys_micro']:5.2f}%) | {o['far_per_h']:6.3f} | {o['fa_time_pct']:5.2f} | {o['gate_duty_pct']:5.2f} | {rf['p_pre_formatted']:<8s}/{rp['p_pre_formatted']:<7s} | {rf['p_sys_formatted']:<8s}/{rp['p_sys_formatted']}", flush=True)

    print("\n================ 表 C：主配置可观测子集与剔除 chb08 对照 ================", flush=True)
    for j in jobs_out:
        if j["config"] != main_c:
            continue
        os_, rs = j["obs_subset"], j["random_subset"]
        ex = j["obs_excl_chb08"]
        print(f"{j['method']:<17s} | 子集({os_['pairs']}对) pre={os_['hit_pre']}/{os_['pairs']}({100*os_['sn_pre_micro']:.2f}%) sys={os_['hit_sys']}/{os_['pairs']}({100*os_['sn_sys_micro']:.2f}%) "
              f"p_pre(p/pat)={rs['pair']['p_pre_formatted']}/{rs['patient']['p_pre_formatted']} p_sys={rs['pair']['p_sys_formatted']}/{rs['patient']['p_sys_formatted']} "
              f"| 去chb08({ex['pairs']}对) pre={100*ex['sn_pre_micro']:.2f}% sys={100*ex['sn_sys_micro']:.2f}% FA/h={ex['far_per_h']:.3f}", flush=True)

    for field, label in (("hit_pre", "C2_pre 提前窗覆盖命中"), ("hit_sys", "C2_sys 系统窗覆盖命中")):
        print(f"\n================ 表 D：主配置（G=30min 因果 MMCD）17 患者逐人 {label} ================", flush=True)
        m_order = ["S1_C2", "Strategy_A_C2", "Strategy_B_C2", "PD_det_alone_C2"]
        per_m = {m: next(j["obs_full"]["per_patient"] for j in jobs_out if j["config"] == main_c and j["method"] == m) for m in m_order}
        print("病人   | 对数 | " + " | ".join(f"{m:<16s}" for m in ["S1_C2", "A_C2", "B_C2", "PD_alone_C2"]), flush=True)
        for p in sorted(per_m[m_order[0]].keys()):
            cells = [f"{per_m[m][p][field]:2d}/{per_m[m][p]['pairs']:<2d} ({100*per_m[m][p][field]/per_m[m][p]['pairs']:4.0f}%)" for m in m_order]
            print(f"{p} | {per_m[m_order[0]][p]['pairs']:2d}  | " + " | ".join(cells), flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    j_path = out_dir / "hetero_c2_summary.json"
    atomic_write_json(j_path, {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "n_rep": int(args.n_rep), "seed": int(args.seed),
        "n_strict_pairs": len(pbs), "c2_definition": "S_iv positive duration overlap (>1e-6s) with target interval (pre=[-35m,-5m)∩M or sys=[-35m,e)∩M); S1_C2=S_rep_raw_env∩M, Strategy_A_C2=G_open, Strategy_B_C2=PD_gated_event_envelopes∩G_open, PD_det_alone_C2=PD_ungated_event_envelopes∩M. Shared false_domain from M minus all seizures [sj-SPH-SOP,ej); interval-envelope circle random shift with shared phase across pre/sys.",
        "jobs": jobs_out,
    })
    c_path = out_dir / "hetero_c2_jobs.csv"
    write_csv(c_path, list(jobs_csv[0].keys()), jobs_csv)
    p_path = out_dir / "hetero_c2_per_patient.csv"
    write_csv(p_path, list(per_p_csv[0].keys()), per_p_csv)
    zp = out_dir / "hetero_c2_review.zip"
    make_zip(zp, [j_path, c_path, p_path])
    publish_review(zp)
    print(f"\nHETERO C2 DONE ({time.time()-t0:.1f}s) -> {zp}", flush=True)


def o_pct(x):
    return f"{100*x:.2f}%"


def _self_test():
    # Unit test of triple-mask interval-circle scorer + random runner on domain M with neutral zones
    models = []
    for i in range(8):
        p = f"p{i//3}"
        base = 100000.0 + i * 20000.0
        M = [(base, base + 7200.0), (base + 9000.0, base + 12000.0)]  # excised non-domain gap inside!
        t_pre = [(base + 1800.0, base + 3600.0)]
        t_sys = [(base + 1800.0, base + 4500.0)]
        fd = [(base, base + 1500.0), (base + 3600.0, base + 7200.0), (base + 9500.0, base + 12000.0)]
        S_iv = [(base + 1200.0, base + 4000.0), (base + 9800.0, base + 11000.0)]
        m = score_c2_pair(S_iv, M, t_pre, t_sys, fd, 50.0)
        m["p"] = p
        fc = _build_triple_circle(M, t_pre, t_sys, fd, S_iv)
        models.append({"p": p, "pair_key": f"k{i}", "fc": fc, "S_iv": S_iv, "obs": m, "observable": True})
    verify_c2_models(models)
    sc = run_c2_dual_random(models, 200, 99)
    assert sc["pair"]["obs_hits_pre"] == 8 and sc["pair"]["obs_hits_sys"] == 8
    print("HETERO C2 UNIT SELF-TEST PASSED", flush=True)

    # End-to-end synthetic directory test via run_pipeline (with subprocess-free direct call)
    import tempfile
    with tempfile.TemporaryDirectory(prefix="hc2_st_") as td:
        root = Path(td)
        rep_run, pd_run, rep_cache, pd_cache = root / "r_run", root / "p_run", root / "r_c", root / "p_c"
        (rep_run / "folds").mkdir(parents=True)
        (pd_run / "folds").mkdir(parents=True)
        pair_lists = {}
        for p in ("chbA", "chbB"):
            b0 = 1700000000.0 + (ord(p[-1]) - ord("A")) * 1000000.0
            r_l = [[b0 + j * 5 * 3600.0, b0 + j * 5 * 3600.0 + 120.0] for j in range(4)]
            p_l = [list(iv) for iv in r_l]
            # one close pair merged differently so matcher rejects it
            s_a = b0 + 40 * 3600.0
            r_l.append([s_a, s_a + 100.0])
            r_l.append([s_a + 1200.0, s_a + 1300.0])
            p_l.append([s_a, s_a + 1300.0])
            pair_lists[p] = (r_l, p_l)
            for meta_root, ev_l in ((rep_cache, r_l), (pd_cache, p_l)):
                d = meta_root / p
                d.mkdir(parents=True)
                (d / "meta.json").write_text(json.dumps({
                    "patient": p, "unit": "uV", "storage_dtype": "float16",
                    "files": [{"file": "f.edf", "abs_start": ev_l[0][0] - 7200.0, "n_samples": int(70 * 3600 * 256)}],
                    "all_global_seizures_abs": ev_l, "evaluable_seizures_abs": ev_l,
                }), encoding="utf-8")
            for k, (s, e) in enumerate(r_l):
                ts = np.arange(s - 5400.0, s + 5400.0, 15.0)
                n = len(ts)
                hi = ((ts > s - 1800.0) & (ts < s - 600.0)).astype(float)
                pm = np.clip(0.05 + 0.85 * hi, 0.01, 0.99)
                npz_p = rep_run / "folds" / f"{p}_k{k:03d}.npz"
                np.savez(npz_p, times=ts, t_start=ts - 15.0, seg_id=np.zeros(n, dtype=np.int64), step_sec=15.0, win_sec=15.0,
                         pred_mc1=pm, pred_eval=pm, pred_mcd=pm, onset=s, end=e, heldout=k)
                (rep_run / "folds" / f"{p}_k{k:03d}.json").write_text(json.dumps({"patient": p, "heldout": k, "npz": str(npz_p)}), encoding="utf-8")
            for k, (s, e) in enumerate(p_l):
                ts = np.arange(s - 5400.0, s + 5400.0, 2.0)
                n = len(ts)
                ict = ((ts >= s) & (ts < e)).astype(float)
                det = np.zeros((n, 11))
                det[:, 0] = 1.0 - 0.8 * ict
                det[:, 5] = 0.1 + 0.8 * ict
                npz_p = pd_run / "folds" / f"pd_{k}_{int(s)}.npz"
                np.savez(npz_p, pred=np.full(n, 0.2), det=det, times=ts, t_start=ts - 2.0, seg_id=np.zeros(n, dtype=np.int64),
                         pred_label=np.zeros(n, dtype=np.int8), det_cat=np.zeros(n, dtype=np.int8), onset=s, end=e, heldout=k, step_sec=2.0)
                (pd_run / "folds" / f"pd_{k}_{int(s)}.json").write_text(json.dumps({"patient": p, "heldout": k, "npz": str(npz_p)}), encoding="utf-8")
        (rep_run / "summary.json").write_text(json.dumps({
            "total_folds": 12, "allow_partial": False,
            "label_config": {"sph_sec": 300.0, "sop_sec": 1800.0, "sih_sec": 14400.0},
            "k_of_n": [8, 10], "refractory_sec": 1800.0, "mmcd_D": 2,
        }), encoding="utf-8")
        (pd_run / "summary.json").write_text(json.dumps({"total_folds": 10, "allow_partial_pilot_flag": False}), encoding="utf-8")
        ns = argparse.Namespace(rep_run_dir=str(rep_run), pd_run_dir=str(pd_run), rep_cache=str(rep_cache), pd_cache=str(pd_cache),
                                out=str(root / "out"), n_rep=100, seed=5, expect_pairs=8, strict_formal_totals=False)
        run_pipeline(ns)
        j = json.loads((root / "out/hetero_c2_summary.json").read_text(encoding="utf-8"))
        assert j["n_strict_pairs"] == 8 and len(j["jobs"]) == 24
        assert (root / "out/hetero_c2_review.zip").exists()
    print("HETERO C2 E2E SELF-TEST PASSED", flush=True)


from contextlib import contextmanager


@contextmanager
def tempfile_directory():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        yield td


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep-run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "main_v4"))
    ap.add_argument("--pd-run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p05_pdnet" / "main_classbal_eq9"))
    ap.add_argument("--rep-cache", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "repnet"))
    ap.add_argument("--pd-cache", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "pdnet"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "hetero_c2_eval_20261230"))
    ap.add_argument("--n-rep", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--expect-pairs", type=int, default=75)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        args.strict_formal_totals = False
        with isolated_review_env():
            _self_test()
        return
    args.strict_formal_totals = True
    run_pipeline(args)


if __name__ == "__main__":
    main()
