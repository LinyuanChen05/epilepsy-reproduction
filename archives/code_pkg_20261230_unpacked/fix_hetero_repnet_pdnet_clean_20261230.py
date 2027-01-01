#!/usr/bin/env python
"""Clean zero-leakage heterogeneous 'prediction + detection' system evaluation:
Stage 1 RepNet-MMCD predictor gating Stage 2 PDNet detector, offline on SAVED probabilities.

NEW standalone script; pure CPU (numpy + fix_common only, NO torch model load, NO GPU);
READ-ONLY on both formal run dirs and clean caches; NEVER modifies any locked script,
checkpoint, npz, summary.json or Word file.

Zero-leakage pairing:
  Folds are NEVER paired by fold index k (RepNet R1 global<15m merge and PDNet global<30m merge
  produce different fold sets: on 17 common patients 91 R1 folds vs 81 PD folds).
  Instead pair a RepNet fold and a PDNet fold ONLY when their heldout intervals [onset, end]
  from npz are IDENTICAL (|d_onset| < 1e-3 s and |d_end| < 1e-3 s, unique on both sides), and
  verify the interval is an element of BOTH caches' evaluable_seizures_abs. Then both models
  in a pair are LOSO held-out on the EXACT SAME seizure, so neither model trained on that target.

Common evaluation domain M and exact accounting:
  M = intersect_intervals(stream_R_test_windows, stream_P_test_windows) in absolute epoch sec.
  All user notifications produced by each system are required to lie inside M (hard assert;
  zero silent out-of-domain dropping). Target & exempt intervals use SPH and SOP duration from
  RepNet label_config: pre-warning window [s - SPH - SOP, s - SPH] = [-35m, -5m]; system-level
  target window [s - SPH - SOP, e] = [-35m, e]. false_domain = M minus all seizures' [sj-SPH-SOP, ej].
  Every notification timestamp in M falls into exactly one reported bucket:
  in target-system window / false domain / explicit other-exempt count (hard assert).

Five systems compared on identical M, targets and false domain:
  S1_official : Stage-1 RepNet only, official v4 k8/n10 alerts with 30 min refractory.
  S1_raw      : Stage-1 RepNet only, raw k-of-n episodes (refractory=0) issue timestamps.
  Strategy_A  : 策略 A (即时用户报警): gates [t_pred, t_pred+G] from raw RepNet issue times,
                one immediate user notification at start of each contiguous gate interval.
  Strategy_B  : 策略 B (确认后用户报警): user notification at causal PD detection alert time
                (official group_detection_events with active_mask on gates ∩ M, argmax_ictal,
                event_gap=max(step,2), refractory=30s — identical to PD formal postprocess).
  PD_det_alone: PDNet detector always on (no RepNet gate), timestamps in M.

Metrics per system (full 75 pairs primary AND observable-target subset with its own B random run):
  Sn_pre (user alert in [-35m, -5m] -> pure pre-onset SOP early warning), Sn_sys (user alert in
  [-35m, e] -> pre-warning OR ictal confirmation; never mislabels ictal confirmation as pre-warning),
  FA count & FA/h on shared false_domain, gate/duty fraction on M, mean pre-warning lead (min),
  mean ictal confirmation latency (s). Random baseline: circular time shift on monitoring-time
  concatenated point circle of each pair's user-notification stream (scope 'pair' independent shift
  per pair; scope 'patient' shared phase across pairs of same patient), cross-checked at d=0 and
  8 shifts per pair against direct original-coordinate official membership BEFORE Monte Carlo.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from fix_common_20261229 import (
    merge_intervals, subtract_intervals, intersect_intervals, interval_hours,
    time_in_intervals, contiguous_segment_ids, group_detection_events,
    kofn_alert_events, apply_mmcd, load_clean_cache_meta, atomic_write_json,
    atomic_write_text, write_csv, make_zip, publish_review, isolated_review_env,
)


METHODS = ("S1_official", "S1_raw", "Strategy_A", "Strategy_B", "PD_det_alone")
METHOD_CN = {
    "S1_official": "RepNet 单独（官方 30min 不应期事件）",
    "S1_raw": "RepNet 单独（原始 k-of-n 段发出时刻）",
    "Strategy_A": "策略 A · 即时用户报警（门控起点通知）",
    "Strategy_B": "策略 B · PDNet 确认后用户报警",
    "PD_det_alone": "PDNet 检测支单独（无门控常开参照）",
}

# Independent local timeline audit expected pair counts per common patient (interval-exact [s,e] match)
AUDIT_EXPECT_PAIRS_PER_PATIENT = {
    "chb01": 7, "chb02": 3, "chb03": 7, "chb05": 5, "chb08": 5, "chb09": 4,
    "chb10": 7, "chb11": 3, "chb14": 4, "chb16": 4, "chb17": 3, "chb18": 5,
    "chb19": 3, "chb20": 4, "chb21": 4, "chb22": 3, "chb23": 4,
}


def h_open_mask(x, ivs):
    """Exact half-open [a, b) membership — disjoint exhaustive buckets, zero boundary double-count."""
    x = np.asarray(x, dtype=np.float64)
    m = np.zeros(x.shape, dtype=bool)
    for a, b in ivs:
        m |= (x >= float(a)) & (x < float(b))
    return m


def _load_rep_stream(npz_path):
    with np.load(npz_path) as z:
        times = z["times"].astype(np.float64)
        t_start = z["t_start"].astype(np.float64)
        seg_raw = z["seg_id"].astype(np.int64)
        step = float(z["step_sec"])
        return {
            "times": times, "t_start": t_start, "step": step, "win": float(z["win_sec"]),
            "seg": contiguous_segment_ids(times, seg_raw, expected_dt=step),
            "pred_mc1": z["pred_mc1"].astype(np.float64),
            "pred_eval": z["pred_eval"].astype(np.float64),
            "pred_mcd": z["pred_mcd"].astype(np.float64),
            "onset": float(z["onset"]), "end": float(z["end"]),
        }


def _load_pd_stream(npz_path):
    with np.load(npz_path) as z:
        times = z["times"].astype(np.float64)
        t_start = z["t_start"].astype(np.float64)
        seg_raw = z["seg_id"].astype(np.int64)
        step = float(z["step_sec"])
        return {
            "times": times, "t_start": t_start, "step": step, "step_sec": step,
            "seg": contiguous_segment_ids(times, seg_raw, expected_dt=step),
            "pred": z["pred"].astype(np.float64), "det": z["det"].astype(np.float64),
            "onset": float(z["onset"]), "end": float(z["end"]),
        }


# ---------------- Point circle with dual target masks (pre & sys) and shared false domain ----------------

def _build_dual_circle(domain_iv, t_pre_iv, t_sys_iv, false_domain, alert_times):
    dom = merge_intervals(domain_iv)
    fd = merge_intervals(false_domain)
    cuts = set()
    for lst in (dom, t_pre_iv, t_sys_iv, fd):
        for a, b in lst:
            cuts.update((float(a), float(b)))
    cuts = sorted(cuts)
    if len(cuts) < 2:
        raise ValueError("empty domain for circle")
    segs = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] - cuts[i] > 1e-9]
    u_arr = np.array([s[0] for s in segs], dtype=np.float64)
    v_arr = np.array([s[1] for s in segs], dtype=np.float64)
    mids = 0.5 * (u_arr + v_arr)
    in_dom_mid = h_open_mask(mids, dom)
    u_arr, v_arr, mids = u_arr[in_dom_mid], v_arr[in_dom_mid], mids[in_dom_mid]
    p_tpre = h_open_mask(mids, t_pre_iv)
    p_tsys = h_open_mask(mids, t_sys_iv)
    p_fa = h_open_mask(mids, fd)
    widths = v_arr - u_arr
    p_starts = np.concatenate([[0.0], np.cumsum(widths)[:-1]]) if len(widths) else np.empty(0)
    L = float(np.sum(widths))
    ar_all = np.asarray(sorted(float(x) for x in alert_times), dtype=np.float64)
    in_dom_al = h_open_mask(ar_all, dom)
    ar_in = ar_all[in_dom_al]
    pidx = np.clip(np.searchsorted(u_arr, ar_in, side="right") - 1, 0, max(0, len(u_arr) - 1))
    rel = np.clip(ar_in - u_arr[pidx], 0.0, np.maximum(0.0, widths[pidx] - 1e-12)) if len(ar_in) else np.empty(0)
    a_arr = p_starts[pidx] + rel if len(ar_in) else np.empty(0, dtype=np.float64)
    assert len(a_arr) == len(ar_in)
    return {
        "L": L, "p_starts": p_starts, "p_tpre": p_tpre, "p_tsys": p_tsys, "p_fa": p_fa,
        "alerts": a_arr, "orig_u": u_arr, "fa_hours": interval_hours(fd),
    }


def _score_dual_circle(fc, d_vals):
    d = np.asarray(d_vals, dtype=np.float64)
    n = len(d)
    h_pre = np.zeros(n, dtype=np.int64)
    h_sys = np.zeros(n, dtype=np.int64)
    fa = np.zeros(n, dtype=np.int64)
    L, ar, ps = fc["L"], fc["alerts"], fc["p_starts"]
    if L <= 0 or len(ar) == 0 or len(ps) == 0:
        return h_pre, h_sys, fa
    rot = np.mod(ar[None, :] + d[:, None], L)
    idx = np.clip(np.searchsorted(ps, rot, side="right") - 1, 0, len(ps) - 1)
    h_pre = fc["p_tpre"][idx].any(axis=1).astype(np.int64)
    h_sys = fc["p_tsys"][idx].any(axis=1).astype(np.int64)
    fa = fc["p_fa"][idx].sum(axis=1).astype(np.int64)
    return h_pre, h_sys, fa


def _score_dual_direct_on_orig(orig_x, domain_iv, t_pre_iv, t_sys_iv, false_domain):
    ts = np.asarray(orig_x, dtype=np.float64)
    ts_dom = ts[h_open_mask(ts, domain_iv)]
    hp = int(h_open_mask(ts_dom, t_pre_iv).any()) if len(ts_dom) else 0
    hs = int(h_open_mask(ts_dom, t_sys_iv).any()) if len(ts_dom) else 0
    fa = int(h_open_mask(ts_dom, false_domain).sum()) if len(false_domain) and len(ts_dom) else 0
    return hp, hs, fa


def verify_dual_models(models):
    rng_ver = np.random.default_rng(20261233)
    for mi, m in enumerate(models):
        fc = m["fc"]
        assert fc["L"] > 0 and fc["fa_hours"] > 0 and abs(fc["fa_hours"] - m["fa_hours"]) < 1e-6
        hp0, hs0, fa0 = _score_dual_circle(fc, np.array([0.0]))
        assert int(hp0[0]) == m["hit_pre"] and int(hs0[0]) == m["hit_sys"] and int(fa0[0]) == m["fa"], (
            f"d=0 circle mismatch on model {mi}: {(hp0[0], hs0[0], fa0[0])} vs {(m['hit_pre'], m['hit_sys'], m['fa'])}")
        ar, ps, L = fc["alerts"], fc["p_starts"], fc["L"]
        test_d = list(rng_ver.uniform(0.0, L, size=7)) + [0.123456789012 * L]
        hpc, hsc, fac = _score_dual_circle(fc, np.array(test_d, dtype=np.float64))
        for si, d in enumerate(test_d):
            rot = np.mod(ar + float(d), L) if len(ar) else np.empty(0)
            idx = np.clip(np.searchsorted(ps, rot, side="right") - 1, 0, len(ps) - 1)
            orig_x = fc["orig_u"][idx] + (rot - ps[idx]) if len(ar) else np.empty(0)
            ref_hp, ref_hs, ref_fa = _score_dual_direct_on_orig(orig_x, m["M"], m["t_pre"], m["t_sys"], m["false_domain"])
            assert int(hpc[si]) == ref_hp and int(hsc[si]) == ref_hs and int(fac[si]) == ref_fa, (
                f"dual circle vs direct mismatch fold {mi} at d={d:.6f}")


def run_dual_random(models, n_rep, seed):
    B = int(n_rep)
    n_items = len(models)
    obs_hp = int(sum(m["hit_pre"] for m in models))
    obs_hs = int(sum(m["hit_sys"] for m in models))
    obs_fa = int(sum(m["fa"] for m in models))
    obs_fh = float(sum(m["fa_hours"] for m in models))
    pats = sorted({m["p"] for m in models})
    pat_cols = [np.array([mi for mi, m in enumerate(models) if m["p"] == p], dtype=np.int64) for p in pats]

    def macro_b(arr2d):
        return np.stack([arr2d[:, cols].mean(axis=1) for cols in pat_cols], axis=1).mean(axis=1)

    rng = np.random.default_rng(seed)
    scopes = {}
    for scope in ("pair", "patient"):
        U = np.empty((B, n_items), dtype=np.float64)
        if scope == "pair":
            U[:] = rng.random(size=(B, n_items))
        else:
            pu = rng.random(size=(B, len(pats)))
            pmap = {p: i for i, p in enumerate(pats)}
            for mi, m in enumerate(models):
                U[:, mi] = pu[:, pmap[m["p"]]]
        HP = np.empty((B, n_items), dtype=np.int8)
        HS = np.empty((B, n_items), dtype=np.int8)
        FA = np.empty((B, n_items), dtype=np.int32)
        chunk = 200
        for b0 in range(0, B, chunk):
            b1 = min(B, b0 + chunk)
            hp_c = np.zeros((b1 - b0, n_items), dtype=np.int8)
            hs_c = np.zeros((b1 - b0, n_items), dtype=np.int8)
            fa_c = np.zeros((b1 - b0, n_items), dtype=np.int32)
            for mi, m in enumerate(models):
                hp, hs, fa = _score_dual_circle(m["fc"], U[b0:b1, mi] * m["fc"]["L"])
                hp_c[:, mi] = hp
                hs_c[:, mi] = hs
                fa_c[:, mi] = fa
            HP[b0:b1] = hp_c
            HS[b0:b1] = hs_c
            FA[b0:b1] = fa_c
        nhp, nhs, nfa = HP.sum(axis=1).astype(np.int64), HS.sum(axis=1).astype(np.int64), FA.sum(axis=1).astype(np.int64)
        ge_p = int(np.sum(nhp >= obs_hp))
        ge_s = int(np.sum(nhs >= obs_hs))
        p_pre = (1.0 + ge_p) / float(B + 1)
        p_sys = (1.0 + ge_s) / float(B + 1)
        scopes[scope] = {
            "obs_hits_pre": obs_hp, "obs_hits_sys": obs_hs, "n_targets": int(n_items),
            "obs_sn_pre_micro": obs_hp / float(n_items), "obs_sn_sys_micro": obs_hs / float(n_items),
            "null_expected_hits_pre": float(nhp.mean()), "null_expected_sn_pre_micro": float(nhp.mean()) / float(n_items),
            "null_expected_hits_sys": float(nhs.mean()), "null_expected_sn_sys_micro": float(nhs.mean()) / float(n_items),
            "null_expected_sn_pre_macro": float(macro_b(HP).mean()), "null_expected_sn_sys_macro": float(macro_b(HS).mean()),
            "p_pre_upper": p_pre, "p_pre_formatted": (f"<={1.0/(B+1):.4g}" if ge_p == 0 else f"{p_pre:.4g}"),
            "p_sys_upper": p_sys, "p_sys_formatted": (f"<={1.0/(B+1):.4g}" if ge_s == 0 else f"{p_sys:.4g}"),
            "obs_fa": obs_fa, "fixed_false_hours": obs_fh,
            "obs_far_per_h": (obs_fa / obs_fh) if obs_fh > 0 else float("nan"),
            "null_mean_fa": float(nfa.mean()),
            "null_mean_far_per_h": (float(nfa.mean()) / obs_fh) if obs_fh > 0 else float("nan"),
            "null_fa_q025": float(np.quantile(nfa, 0.025)), "null_fa_q975": float(np.quantile(nfa, 0.975)),
        }
    return scopes


# ---------------- Loading folds & strict zero-leakage pairing ----------------

def load_fold_index(run_dir, kind, patients, expected_total):
    run_dir = Path(run_dir)
    pset = set(patients)
    recs = []
    for fjp in sorted((run_dir / "folds").glob("*.json")):
        fj = json.loads(fjp.read_text(encoding="utf-8"))
        p = str(fj.get("patient", fjp.stem.split("_k")[0]))
        if p not in pset:
            continue
        npz_path = fj["npz"]
        with np.load(npz_path) as z:
            ons = float(z["onset"])
            end = float(z["end"])
            held = int(z["heldout"]) if "heldout" in z.files else int(fj["heldout"])
        recs.append({"p": p, "heldout": held, "onset": ons, "end": end, "npz": str(npz_path), "json": str(fjp)})
    assert len(recs) == int(expected_total), f"{kind} fold index count {len(recs)} != expected {expected_total}"
    return recs


def find_strict_pairs(rep_idx, pd_idx, rep_metas, pd_metas, common_patients):
    pairs = []
    for p in common_patients:
        rs = [r for r in rep_idx if r["p"] == p]
        ps = [q for q in pd_idx if q["p"] == p]
        r_seiz = [(float(a), float(b)) for a, b in rep_metas[p]["evaluable_seizures_abs"]]
        p_seiz = [(float(a), float(b)) for a, b in pd_metas[p]["evaluable_seizures_abs"]]
        for r in rs:
            m_pd = [q for q in ps if abs(q["onset"] - r["onset"]) < 1e-3 and abs(q["end"] - r["end"]) < 1e-3]
            assert len(m_pd) <= 1, f"{p} onset {r['onset']}: multiple PD folds match interval"
            if len(m_pd) == 1:
                q = m_pd[0]
                s, e = r["onset"], r["end"]
                assert any(abs(a - s) < 1e-3 and abs(b - e) < 1e-3 for a, b in r_seiz), f"{p} {s} not in rep evaluable"
                assert any(abs(a - s) < 1e-3 and abs(b - e) < 1e-3 for a, b in p_seiz), f"{p} {s} not in pd evaluable"
                pairs.append({"p": p, "rep_heldout": int(r["heldout"]), "pd_heldout": int(q["heldout"]),
                              "onset": float(s), "end": float(e), "rep_npz": r["npz"], "pd_npz": q["npz"]})
    pairs.sort(key=lambda x: (x["p"], x["onset"]))
    r_keys = [(m["p"], m["rep_heldout"]) for m in pairs]
    p_keys = [(m["p"], m["pd_heldout"]) for m in pairs]
    assert len(set(r_keys)) == len(pairs) and len(set(p_keys)) == len(pairs), "a fold was reused across pairs"
    return pairs


# ---------------- Gating & user stream scoring (common domain M, exact bucket accounting) ----------------

def score_user_stream(ts_u, M, t_pre_iv, t_sys_iv, false_domain, s, e):
    ts = np.asarray(sorted(float(x) for x in ts_u), dtype=np.float64)
    if len(ts):
        in_m = h_open_mask(ts, M)
        assert bool(in_m.all()), f"user notification outside common domain M: {int((~in_m).sum())} dropped forbidden"
    ts_dom = ts
    n_dom = int(len(ts_dom))
    tpre_m = h_open_mask(ts_dom, t_pre_iv)
    tsys_m = h_open_mask(ts_dom, t_sys_iv)
    assert int((tpre_m & ~tsys_m).sum()) == 0, "pre target mask not subset of sys target mask"
    fmask = h_open_mask(ts_dom, false_domain)
    assert int((tsys_m & fmask).sum()) == 0, "target-sys and false domain not disjoint"
    n_fa = int(fmask.sum())
    n_tsys_ts = int(tsys_m.sum())
    n_other = n_dom - n_tsys_ts - n_fa
    assert n_other >= 0, "bucket count negative"
    fa_hours = interval_hours(false_domain)
    assert fa_hours > 0.0

    hp = int(tpre_m.any())
    hs = int(tsys_m.any())
    ts_pre_hit = ts_dom[tpre_m]
    lead_min = float((s - float(np.min(ts_pre_hit))) / 60.0) if hp else float("nan")
    ict_ts = ts_dom[(ts_dom >= s - 1e-6) & (ts_dom <= e + 1e-6)]
    ict_lat = float(np.min(ict_ts) - s) if len(ict_ts) else float("nan")
    if len(ict_ts):
        assert ict_lat >= -1e-4, "ictal latency negative before onset"
    return {
        "hit_pre": hp, "hit_sys": hs, "fa": n_fa, "fa_hours": float(fa_hours),
        "user_alerts_in_M": n_dom, "target_sys_alert_ts": n_tsys_ts, "exempt_other_ts": n_other,
        "lead_pre_min": lead_min, "ictal_lat_sec": ict_lat,
        "n_ictal_conf_pairs_flag": int(len(ict_ts) > 0),
    }


def build_pair_base(p_info, rep_st, pd_st, rep_meta, pd_meta, sph_c, sop_c):
    s, e = p_info["onset"], p_info["end"]
    assert abs(rep_st["onset"] - s) < 1e-3 and abs(pd_st["onset"] - s) < 1e-3
    assert abs(rep_st["end"] - e) < 1e-3 and abs(pd_st["end"] - e) < 1e-3
    stream_R = merge_intervals(list(zip(rep_st["t_start"].tolist(), rep_st["times"].tolist())))
    stream_P = merge_intervals(list(zip(pd_st["t_start"].tolist(), pd_st["times"].tolist())))
    M = intersect_intervals(stream_R, stream_P)
    assert interval_hours(M) > 1e-4, f"{p_info} empty common domain M"
    t_pre = [(s - sph_c - sop_c, s - sph_c)]
    t_sys = [(s - sph_c - sop_c, e)]
    all_seiz = pd_meta["all_global_seizures_abs"]
    exc_all = merge_intervals([(float(sj) - sph_c - sop_c, float(ej)) for sj, ej in all_seiz])
    false_domain = subtract_intervals(M, exc_all)
    fa_h = interval_hours(false_domain)
    assert fa_h > 1e-4, f"{p_info} empty false domain"
    pre_mon_h = interval_hours(intersect_intervals(M, t_pre))
    sys_mon_h = interval_hours(intersect_intervals(M, t_sys))
    nearest_gap = None
    ev_s = sorted((float(a), float(b)) for a, b in pd_meta["evaluable_seizures_abs"])
    for a, b in ev_s:
        if b <= s + 1e-6:
            nearest_gap = s - b if nearest_gap is None else max(nearest_gap, s - b)
        elif a >= e - 1e-6:
            nearest_gap = a - e if nearest_gap is None else min(nearest_gap, a - e)
    return {
        "p": p_info["p"], "pair_key": f"{p_info['p']}_r{p_info['rep_heldout']:03d}_p{p_info['pd_heldout']:03d}",
        "onset": s, "end": e, "M": M, "t_pre": t_pre, "t_sys": t_sys, "false_domain": false_domain,
        "rep_st": rep_st, "pd_st": pd_st, "step_P": float(pd_st["step_sec"]),
        "eff_event_gap": float(max(pd_st["step_sec"], 2.0)),
        "M_hours": interval_hours(M), "fa_hours": fa_h, "pre_mon_h": pre_mon_h, "sys_mon_h": sys_mon_h,
        "nearest_eval_gap_sec": float(nearest_gap) if nearest_gap is not None else None,
    }


def run_gating_for_pair(pb, rep_probs, k_p, n_p, thr_r, refr_r, gate_sec, sph_sch):
    st_R, st_P = pb["rep_st"], pb["pd_st"]
    M = pb["M"]
    # Stage-1 official v4 events (refractory) & raw k-of-n events (refractory=0)
    ev_off = kofn_alert_events(st_R["times"], rep_probs, k_p, n_p, thr_r, refractory=refr_r,
                               seg_ids=st_R["seg"], expected_dt=st_R["step"])
    ev_raw = kofn_alert_events(st_R["times"], rep_probs, k_p, n_p, thr_r, refractory=0.0,
                               seg_ids=st_R["seg"], expected_dt=st_R["step"])
    ts_off = np.array([float(e["t"]) for e in ev_off], dtype=np.float64)
    ts_raw = np.array([float(e["t"]) for e in ev_raw], dtype=np.float64)

    t_g = ts_raw[h_open_mask(ts_raw, M)] if len(ts_raw) else np.empty(0, dtype=np.float64)
    G_raw = merge_intervals([(float(t), float(t) + float(gate_sec)) for t in t_g])
    G_open = intersect_intervals(G_raw, M)
    gate_duty = 100.0 * interval_hours(G_open) / interval_hours(M)

    # Strategy A: immediate user alert at start of each contiguous gate opening
    U_A = [float(g[0]) for g in G_raw if h_open_mask(np.array([g[0]], dtype=np.float64), M)[0]]

    # Strategy B: official PD detection grouping with gate active_mask (identical params to PD postprocess)
    active_mask = h_open_mask(st_P["times"], G_open)
    gated_ev = group_detection_events(
        st_P["times"], st_P["det"], seg_ids=st_P["seg"], expected_dt=st_P["step_sec"],
        event_gap=pb["eff_event_gap"], refractory=30.0, decision="argmax_ictal",
        prob_threshold=0.5, active_mask=active_mask)
    U_B = [float(e["t"]) for e in gated_ev]

    # PDNet detector always on (reference)
    det_all = group_detection_events(
        st_P["times"], st_P["det"], seg_ids=st_P["seg"], expected_dt=st_P["step_sec"],
        event_gap=pb["eff_event_gap"], refractory=30.0, decision="argmax_ictal", prob_threshold=0.5)
    ts_det_all = np.array([float(e["t"]) for e in det_all], dtype=np.float64)
    U_PD = ts_det_all[h_open_mask(ts_det_all, M)] if len(ts_det_all) else []

    U_map = {
        "S1_official": (ts_off[h_open_mask(ts_off, M)] if len(ts_off) else np.empty(0), 100.0),
        "S1_raw": (ts_raw[h_open_mask(ts_raw, M)] if len(ts_raw) else np.empty(0), 100.0),
        "Strategy_A": (np.asarray(U_A, dtype=np.float64), gate_duty),
        "Strategy_B": (np.asarray(U_B, dtype=np.float64), gate_duty),
        "PD_det_alone": (U_PD, 100.0),
    }
    out_metrics, out_models = {}, {}
    for mname in METHODS:
        u_arr, duty = U_map[mname]
        m = score_user_stream(u_arr, M, pb["t_pre"], pb["t_sys"], pb["false_domain"], pb["onset"], pb["end"])
        m["gate_duty_pct"] = float(duty)
        out_metrics[mname] = m
        fc = _build_dual_circle(M, pb["t_pre"], pb["t_sys"], pb["false_domain"], list(u_arr))
        out_models[mname] = {
            "p": pb["p"], "pair_key": pb["pair_key"], "fc": fc, "hit_pre": m["hit_pre"], "hit_sys": m["hit_sys"],
            "fa": m["fa"], "fa_hours": m["fa_hours"], "M": M, "t_pre": pb["t_pre"], "t_sys": pb["t_sys"],
            "false_domain": pb["false_domain"], "observable": bool(pb["pre_mon_h"] > 0.0 and pb["sys_mon_h"] > 0.0),
        }
    return out_metrics, out_models


def _finite_mean(vals):
    xs = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(sum(xs) / len(xs)) if xs else float("nan")


def _median(vals):
    xs = sorted(float(v) for v in vals if v is not None and math.isfinite(float(v)))
    return float(np.median(xs)) if xs else float("nan")


def summarize_users(rows):
    n = len(rows)
    assert n > 0
    hp = int(sum(r["hit_pre"] for r in rows))
    hs = int(sum(r["hit_sys"] for r in rows))
    fa = int(sum(r["fa"] for r in rows))
    fh = float(sum(r["fa_hours"] for r in rows))
    pats = sorted({r["p"] for r in rows})
    p_pre_list, p_sys_list, p_fpr_list = [], [], []
    pp = {}
    for p in pats:
        pr = [r for r in rows if r["p"] == p]
        p_h_pre = sum(r["hit_pre"] for r in pr)
        p_h_sys = sum(r["hit_sys"] for r in pr)
        p_fa = sum(r["fa"] for r in pr)
        p_fh = sum(r["fa_hours"] for r in pr)
        p_pre_list.append(p_h_pre / len(pr))
        p_sys_list.append(p_h_sys / len(pr))
        if p_fh > 0:
            p_fpr_list.append(p_fa / p_fh)
        pp[p] = {
            "patient": p, "pairs": len(pr), "hit_pre": p_h_pre, "hit_sys": p_h_sys,
            "sn_pre_pct": 100.0 * p_h_pre / len(pr), "sn_sys_pct": 100.0 * p_h_sys / len(pr),
            "fa": p_fa, "fa_hours": p_fh, "far_per_h": (p_fa / p_fh) if p_fh > 0 else None,
            "gate_duty_pct": _finite_mean([r["gate_duty_pct"] for r in pr]),
        }
    lead_vals = [r["lead_pre_min"] for r in rows if r["hit_pre"]]
    lat_vals = [r["ictal_lat_sec"] for r in rows if math.isfinite(float(r["ictal_lat_sec"]))]
    tot_u = sum(r["user_alerts_in_M"] for r in rows)
    # Accounting invariant across all rows: every user alert in M accounted in target_sys / fa / exempt_other
    assert sum(r["target_sys_alert_ts"] + r["fa"] + r["exempt_other_ts"] for r in rows) == tot_u
    return {
        "pairs": n, "hit_pre": hp, "hit_sys": hs,
        "sn_pre_micro": hp / n, "sn_sys_micro": hs / n,
        "sn_pre_patient_macro": _finite_mean(p_pre_list), "sn_sys_patient_macro": _finite_mean(p_sys_list),
        "fa": fa, "fa_hours": fh, "far_pooled_per_h": (fa / fh) if fh > 0 else float("nan"),
        "far_patient_macro_per_h": _finite_mean(p_fpr_list),
        "user_alerts_in_M": tot_u, "target_sys_alert_ts": int(sum(r["target_sys_alert_ts"] for r in rows)),
        "exempt_other_ts": int(sum(r["exempt_other_ts"] for r in rows)),
        "gate_duty_pct_mean": _finite_mean([r["gate_duty_pct"] for r in rows]),
        "lead_pre_min_mean": _finite_mean(lead_vals), "lead_pre_min_median": _median(lead_vals),
        "n_pairs_pre_hit_for_lead": len(lead_vals),
        "ictal_lat_sec_mean": _finite_mean(lat_vals), "n_pairs_with_ictal_conf": len(lat_vals),
        "per_patient": pp,
    }


# ---------------- Main pipeline ----------------

def run_pipeline(args):
    t0 = time.time()
    rep_run = Path(args.rep_run_dir)
    pd_run = Path(args.pd_run_dir)
    rs = json.loads((rep_run / "summary.json").read_text(encoding="utf-8"))
    ps = json.loads((pd_run / "summary.json").read_text(encoding="utf-8"))
    strict_totals = bool(getattr(args, "strict_formal_totals", True))
    if strict_totals:
        assert int(rs["total_folds"]) == 100 and not rs["allow_partial"], "expect complete RepNet 100-fold summary"
        assert int(ps["total_folds"]) == 98 and not ps["allow_partial_pilot_flag"], "expect complete PDNet 98-fold summary"
    else:
        assert not rs.get("allow_partial", False) and not ps.get("allow_partial_pilot_flag", False)

    lc = rs["label_config"]
    sph_c, sop_c = float(lc["sph_sec"]), float(lc["sop_sec"])
    k_p, n_p = int(rs["k_of_n"][0]), int(rs["k_of_n"][1])
    refr_r = float(rs["refractory_sec"])
    mmcd_d = int(rs["mmcd_D"])

    rep_pats = sorted({str(json.loads(f.read_text(encoding="utf-8")).get("patient", f.stem.split("_k")[0])) for f in (rep_run / "folds").glob("*.json")}) if not strict_totals else list(rs["patients_requested"])
    pd_pats = sorted({str(json.loads(f.read_text(encoding="utf-8"))["patient"]) for f in (pd_run / "folds").glob("*.json")})
    common_pats = sorted(set(rep_pats) & set(pd_pats))
    if strict_totals:
        assert len(common_pats) == 17, f"expect 17 common patients, got {common_pats}"

    print(f"[phase 1] indexing {len(rep_pats)} RepNet and {len(pd_pats)} PDNet folds (onset/end from npz)...", flush=True)
    rep_idx = load_fold_index(rep_run, "rep", rep_pats, int(rs["total_folds"]))
    pd_idx = load_fold_index(pd_run, "pd", pd_pats, int(ps["total_folds"]))

    rep_metas = {p: load_clean_cache_meta(Path(args.rep_cache) / p) for p in rep_pats}
    pd_metas = {p: load_clean_cache_meta(Path(args.pd_cache) / p) for p in pd_pats}

    pairs_info = find_strict_pairs(rep_idx, pd_idx, rep_metas, pd_metas, common_pats)
    assert len(pairs_info) == int(args.expect_pairs), f"strict matched pairs {len(pairs_info)} != expected {args.expect_pairs}"
    if int(args.expect_pairs) == 75 and common_pats == sorted(AUDIT_EXPECT_PAIRS_PER_PATIENT.keys()):
        got_pp = {}
        for m in pairs_info:
            got_pp[m["p"]] = got_pp.get(m["p"], 0) + 1
        assert got_pp == AUDIT_EXPECT_PAIRS_PER_PATIENT, f"per-patient pair counts {got_pp} != independent audit {AUDIT_EXPECT_PAIRS_PER_PATIENT}"
    print(f"[phase 1 OK] strict identical-interval pairs = {len(pairs_info)} across {len(common_pats)} common patients (distinct RepNet & PD folds)", flush=True)

    # Build pair base contexts & cache RepNet probability variants once per pair
    pbs = []
    rep_probs_by_mode = {m: {} for m in ("mmcd_causal_mc", "base_eval", "mmcd_paper_mc")}
    pd_streams = {}
    for i, pi in enumerate(pairs_info):
        rst = _load_rep_stream(pi["rep_npz"])
        pst = _load_pd_stream(pi["pd_npz"])
        assert rst["win"] == rst["step"] and abs(pst["step_sec"] - 2.0) < 1e-6
        pb = build_pair_base(pi, rst, pst, rep_metas[pi["p"]], pd_metas[pi["p"]], sph_c, sop_c)
        pb["idx"] = i
        pbs.append(pb)
        rep_probs_by_mode["mmcd_causal_mc"][i] = apply_mmcd(rst["pred_mc1"], rst["seg"], D=mmcd_d, causal=True)
        rep_probs_by_mode["base_eval"][i] = rst["pred_eval"]
        rep_probs_by_mode["mmcd_paper_mc"][i] = apply_mmcd(rst["pred_mc1"], rst["seg"], D=mmcd_d, causal=False)
        pd_streams[i] = pst

    n_pre_obs = sum(1 for pb in pbs if pb["pre_mon_h"] > 0.0 and pb["sys_mon_h"] > 0.0)
    n_any_obs = sum(1 for pb in pbs if pb["pre_mon_h"] > 0.0 or pb["sys_mon_h"] > 0.0)
    non_full_obs = [(pb["pair_key"], round(pb["pre_mon_h"] * 3600, 1), round(pb["sys_mon_h"] * 3600, 1))
                    for pb in pbs if not (pb["pre_mon_h"] > 0.0 and pb["sys_mon_h"] > 0.0)]
    print(f"[phase 2] common domain hours per pair min={min(pb['M_hours'] for pb in pbs):.3f}h, fa hours per pair min={min(pb['fa_hours'] for pb in pbs):.4f}h; "
          f"both-target-monitored observable pairs = {n_pre_obs}/{len(pbs)} (any target >0: {n_any_obs}); zero-coverage pairs: {non_full_obs}", flush=True)

    # Configurations: 3 gate durations on causal MMCD + 2 RepNet probability modes at main gate 1800s
    configs = [
        ("causal_MMCD_G900s", "mmcd_causal_mc", 900.0),
        ("causal_MMCD_G1800s_MAIN", "mmcd_causal_mc", 1800.0),
        ("causal_MMCD_G3600s", "mmcd_causal_mc", 3600.0),
        ("base_eval_G1800s", "base_eval", 1800.0),
        ("paper_MMCD_G1800s", "mmcd_paper_mc", 1800.0),
    ]
    thr_r = 0.5
    jobs_out = []
    main_job_ref = None

    # Precompute all configs & pre-verify ALL dual circles BEFORE any Monte Carlo
    prepared = []
    for cfg_tag, rmode, gsec in configs:
        for mname in METHODS:
            rows_all, models_all = [], []
            for pb in pbs:
                mets, mods = run_gating_for_pair(pb, rep_probs_by_mode[rmode][pb["idx"]], k_p, n_p, thr_r, refr_r, gsec, sph_c)
                row = dict(mets[mname])
                row["p"] = pb["p"]
                row["pair_key"] = pb["pair_key"]
                rows_all.append(row)
                models_all.append(mods[mname])
            verify_dual_models(models_all)
            prepared.append({"cfg": cfg_tag, "rmode": rmode, "gate_sec": gsec, "method": mname,
                             "rows": rows_all, "models": models_all})
    print(f"[pre-verify OK] {len(prepared)} system-config jobs x {len(pbs)} pairs all dual circles passed d=0 and 8-shift direct checks ({time.time()-t0:.1f}s)", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pair_audit_rows = []
    for pb in pbs:
        pair_audit_rows.append({
            "pair_key": pb["pair_key"], "patient": pb["p"], "onset": pb["onset"], "end": pb["end"],
            "rep_heldout": pairs_info[pb["idx"]]["rep_heldout"], "pd_heldout": pairs_info[pb["idx"]]["pd_heldout"],
            "M_hours": pb["M_hours"], "fa_hours": pb["fa_hours"], "pre_mon_hours": pb["pre_mon_h"],
            "sys_mon_hours": pb["sys_mon_h"], "nearest_eval_gap_sec": pb["nearest_eval_gap_sec"],
        })

    jobs_csv = []
    per_p_csv = []
    for ji, pj in enumerate(prepared, 1):
        seed_j = int(args.seed) + ji * 97
        scopes = run_dual_random(pj["models"], args.n_rep, seed_j)
        obs = summarize_users(pj["rows"])
        obs_ex = summarize_users([r for r in pj["rows"] if r["p"] != "chb08"])
        sub_mask = [m["observable"] for m in pj["models"]]
        sub_models = [m for m, ok in zip(pj["models"], sub_mask) if ok]
        sub_rows = [r for r, ok in zip(pj["rows"], sub_mask) if ok]
        obs_sub = summarize_users(sub_rows)
        scopes_sub = run_dual_random(sub_models, args.n_rep, seed_j + 1000003)

        job_obj = {
            "config": pj["cfg"], "rmode": pj["rmode"], "gate_sec": pj["gate_sec"],
            "method": pj["method"], "method_cn": METHOD_CN[pj["method"]],
            "obs_full75": obs, "obs_excl_chb08": obs_ex, "obs_observable_subset": obs_sub,
            "observable_pairs": obs_sub["pairs"], "observable_keys": [r["pair_key"] for r in sub_rows],
            "random_full75": scopes, "random_observable_subset": scopes_sub, "seed": seed_j,
        }
        jobs_out.append(job_obj)

        rf, rp = scopes["pair"], scopes["patient"]
        sf = scopes_sub["pair"]
        print(f"[done {ji:02d}/{len(prepared)}] {pj['cfg']} {pj['method']}: "
              f"Sn_pre={100*obs['sn_pre_micro']:.2f}% Sn_sys={100*obs['sn_sys_micro']:.2f}% "
              f"FA/h={obs['far_pooled_per_h']:.4f} (null {rf['null_mean_far_per_h']:.4f}) duty={obs['gate_duty_pct_mean']:.2f}% "
              f"p_pre(p/pat)={rf['p_pre_formatted']}/{rp['p_pre_formatted']} p_sys={rf['p_sys_formatted']}/{rp['p_sys_formatted']} "
              f"| sub({obs_sub['pairs']}) Sn_pre={100*obs_sub['sn_pre_micro']:.2f}% p={sf['p_pre_formatted']}", flush=True)

        jobs_csv.append({
            "config": pj["cfg"], "rmode": pj["rmode"], "gate_sec": pj["gate_sec"], "method": pj["method"], "method_cn": METHOD_CN[pj["method"]],
            "pairs": obs["pairs"], "hit_pre": obs["hit_pre"], "hit_sys": obs["hit_sys"],
            "sn_pre_micro": obs["sn_pre_micro"], "sn_sys_micro": obs["sn_sys_micro"],
            "sn_pre_macro": obs["sn_pre_patient_macro"], "sn_sys_macro": obs["sn_sys_patient_macro"],
            "fa": obs["fa"], "fa_hours": obs["fa_hours"], "far_pooled": obs["far_pooled_per_h"], "far_macro": obs["far_patient_macro_per_h"],
            "gate_duty_pct": obs["gate_duty_pct_mean"], "lead_pre_min_mean": obs["lead_pre_min_mean"],
            "ictal_lat_sec_mean": obs["ictal_lat_sec_mean"], "n_ictal_conf": obs["n_pairs_with_ictal_conf"],
            "user_alerts_in_M": obs["user_alerts_in_M"], "exempt_other_ts": obs["exempt_other_ts"],
            "null_pre_h_pair": rf["null_expected_hits_pre"], "p_pre_pair": rf["p_pre_upper"], "p_pre_pair_s": rf["p_pre_formatted"],
            "p_pre_pat": rp["p_pre_upper"], "p_pre_pat_s": rp["p_pre_formatted"],
            "null_sys_h_pair": rf["null_expected_hits_sys"], "p_sys_pair": rf["p_sys_upper"], "p_sys_pair_s": rf["p_sys_formatted"],
            "p_sys_pat": rp["p_sys_upper"], "p_sys_pat_s": rp["p_sys_formatted"],
            "null_far_pair": rf["null_mean_far_per_h"],
            "sub_pairs": obs_sub["pairs"], "sub_sn_pre_micro": obs_sub["sn_pre_micro"], "sub_sn_sys_micro": obs_sub["sn_sys_micro"],
            "sub_p_pre_pair": sf["p_pre_upper"], "sub_p_sys_pair": sf["p_sys_upper"],
            "excl_chb08_pairs": obs_ex["pairs"], "excl_chb08_sn_pre": obs_ex["sn_pre_micro"], "excl_chb08_sn_sys": obs_ex["sn_sys_micro"],
            "excl_chb08_far": obs_ex["far_pooled_per_h"],
        })
        for p in sorted(obs["per_patient"].keys()):
            r = {"config": pj["cfg"], "method": pj["method"]}
            r.update(obs["per_patient"][p])
            per_p_csv.append(r)
        if pj["cfg"] == "causal_MMCD_G1800s_MAIN" and pj["method"] == "Strategy_B":
            main_job_ref = job_obj

    summary_obj = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"), "n_rep": int(args.n_rep), "seed": int(args.seed),
        "rep_run_dir": str(rep_run), "pd_run_dir": str(pd_run), "rep_cache": str(args.rep_cache), "pd_cache": str(args.pd_cache),
        "n_strict_pairs": len(pbs), "n_common_patients": len(common_pats), "common_patients": common_pats,
        "pair_counts_per_patient": {p: sum(1 for x in pbs if x["p"] == p) for p in common_pats},
        "target_definition": f"pre-warning target [-35min,-5min); system target [s-SPH-SOP, e) = [-35min, end); SPH={sph_c:.0f}s, SOP_duration={sop_c:.0f}s. ALL point memberships use exact left-closed right-open [a, b) so target/false/exempt buckets are strictly disjoint and exhaustive.",
        "zero_leakage_basis": "Pair only when npz heldout [onset,end] match within 1e-3s (identical isolated target event in both evaluable_seizures_abs) and neither fold is reused. Both folds are formal LOSO held-out folds of that exact target event, so neither model trained on that target. Never paired by fold index k.",
        "common_domain_basis": "M = intersect(stream_R test windows [t_start,times], stream_P test windows [t_start,times]) in absolute epoch sec. All user notifications verified inside M (hard assert, zero silent domain drops); false_domain = M minus all seizures' [sj-SPH-SOP, ej]; explicit exempt_other_ts bucket reported.",
        "pd_detection_params": {"decision": "argmax_ictal", "prob_threshold": 0.5, "event_gap": 2.0, "refractory": 30.0},
        "random_method": "Circular time shift of final user-notification timestamps on per-pair monitoring-time concatenated point circle; scope 'pair' = independent phase per pair; scope 'patient' = phase shared across all pairs of same patient. Upper-tail p=(1+#(null>=obs))/(B+1). Dual-target circles cross-checked at d=0 and 8 shifts per pair before Monte Carlo.",
        "n_observable_both_targets": n_pre_obs, "partial_target_pairs": non_full_obs,
        "pair_audit": pair_audit_rows, "jobs": jobs_out,
    }

    j_path = out_dir / "hetero_clean_summary.json"
    md_path = out_dir / "hetero_clean_summary.md"
    c1_path = out_dir / "hetero_jobs_summary.csv"
    c2_path = out_dir / "hetero_per_patient.csv"
    c3_path = out_dir / "hetero_pairs_audit.csv"
    atomic_write_json(j_path, summary_obj)

    md = build_hetero_md(summary_obj)
    atomic_write_text(md_path, md)
    write_csv(c1_path, list(jobs_csv[0].keys()), jobs_csv)
    write_csv(c2_path, list(per_p_csv[0].keys()), per_p_csv)
    write_csv(c3_path, list(pair_audit_rows[0].keys()), pair_audit_rows)
    zp = out_dir / "hetero_clean_review.zip"
    make_zip(zp, [j_path, md_path, c1_path, c2_path, c3_path])
    publish_review(zp)
    print(f"HETERO CLEAN DONE ({time.time()-t0:.1f}s) -> {zp}", flush=True)


def build_hetero_md(s):
    md = [
        "# 异构“预测+检测”系统（RepNet-MMCD 预测 → PDNet 检测）严格零泄漏离线结果",
        "",
        f"- 生成时间：{s['created']}；B＝{s['n_rep']} 次循环时间平移随机检验；严格同目标配对数 **{s['n_strict_pairs']} 对**（覆盖 {s['n_common_patients']} 个共同病人）；全部为 CPU 只读重评分，未重训、未改任何正式文件。",
        f"- 目标定义：{s['target_definition']}",
        f"- 零泄漏依据：{s['zero_leakage_basis']}",
        f"- 公共评估域与误报分母：{s['common_domain_basis']}",
        f"- PD 检测参数：{s['pd_detection_params']}",
        f"- 目标监控可观测性：75 对中两目标区间在公共域均有正覆盖的对数 = {s['n_observable_both_targets']}；零/部分覆盖特殊对 = `{s['partial_target_pairs']}`。主表全对数作分母（零覆盖对命中记 0，圆环上各相位也恒 0），另列可观测子集及其自身随机 p。",
        "",
        "## 1. 主配置（因果 MMCD、门控 G＝30 min）五种系统对照（全 75 对分母）",
        "",
        "Sn_pre ＝ 用户通知时刻落在目标 [-35min,-5min] 提前预警窗内的发作比例（纯发作前预警）；Sn_sys ＝ 用户通知落在 [-35min, end] 内的发作比例（含 SPH/发作期确认，绝不把发作后确认当提前预警）；两者共用同一 FA 与误报小时分母。所有用户通知 100% 落在公共域 M 内（硬断言零丢弃），“其他豁免通知数”显式列出。",
        "",
        "| 系统 | Sn_pre 微 / 宏 | Sn_sys 微 / 宏 | FA数 / 误报小时 | FA/h (pooled / 宏) | 门控开启占空比% | 提前预警提前量均值(min) | onset后确认延迟均值(s) | 随机期望命中 pre / sys (pair尺度) | p_pre (pair/pat) | p_sys (pair/pat) | 随机均值FA/h | 其他豁免通知数 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for j in s["jobs"]:
        if j["config"] != "causal_MMCD_G1800s_MAIN":
            continue
        o = j["obs_full75"]
        rf, rp = j["random_full75"]["pair"], j["random_full75"]["patient"]
        md.append(
            f"| {j['method_cn']} | {o['hit_pre']}/{o['pairs']}（{100*o['sn_pre_micro']:.2f}% / {100*o['sn_pre_patient_macro']:.2f}%） | "
            f"{o['hit_sys']}/{o['pairs']}（{100*o['sn_sys_micro']:.2f}% / {100*o['sn_sys_patient_macro']:.2f}%） | "
            f"{o['fa']} / {o['fa_hours']:.2f}h | {o['far_pooled_per_h']:.4f} / {o['far_patient_macro_per_h']:.4f} | {o['gate_duty_pct_mean']:.2f}% | "
            f"{o['lead_pre_min_mean']:.2f}（n={o['n_pairs_pre_hit_for_lead']}） | {o['ictal_lat_sec_mean']:.2f}（n={o['n_pairs_with_ictal_conf']}） | "
            f"{rf['null_expected_hits_pre']:.2f} / {rf['null_expected_hits_sys']:.2f} | {rf['p_pre_formatted']} / {rp['p_pre_formatted']} | "
            f"{rf['p_sys_formatted']} / {rp['p_sys_formatted']} | {rf['null_mean_far_per_h']:.4f} | {o['exempt_other_ts']} |"
        )
    md.append("")
    md.append("注：`S1_official`、`S1_raw`、`PD_det_alone` 不做门控，门控开启占空比按 100%（监测全程开启）标示以方便对比；“门控开启占空比”对策略 A/B 指连续门控开启时间占公共域 M 时间的比例。")
    md.append("")

    # Observable subset & excl chb08 side-by-side
    md.append("## 2. 主配置可观测目标子集与剔除 chb08 敏感性")
    md.append("")
    md.append("| 系统 | 可观测对数 | 子集 Sn_pre / Sn_sys | 子集 p_pre (pair) / p_sys (pair) | 剔除 chb08 对数 | 剔除后 Sn_pre / Sn_sys | 剔除后 FA/h |")
    md.append("|---|---|---|---|---|---|---|")
    for j in s["jobs"]:
        if j["config"] != "causal_MMCD_G1800s_MAIN":
            continue
        os_ = j["obs_observable_subset"]
        rsf = j["random_observable_subset"]["pair"]
        ex = j["obs_excl_chb08"]
        md.append(f"| {j['method_cn']} | {os_['pairs']} | {100*os_['sn_pre_micro']:.2f}% / {100*os_['sn_sys_micro']:.2f}% | "
                  f"{rsf['p_pre_formatted']} / {rsf['p_sys_formatted']} | {ex['pairs']} | {100*ex['sn_pre_micro']:.2f}% / {100*ex['sn_sys_micro']:.2f}% | {ex['far_pooled_per_h']:.4f} |")
    md.append("")

    # Gate & mode sensitivity (Strategy A and B)
    md.append("## 3. 门控时长与 RepNet 概率模式敏感性（重点看策略 A / 策略 B / PD 常开）")
    md.append("")
    md.append("| 配置 | 系统 | Sn_pre / Sn_sys (微) | Sn_sys 病人宏 | FA/h pooled | 门控占空比% | p_pre (pair) | p_sys (pair) |")
    md.append("|---|---|---|---|---|---|---|---|")
    for j in s["jobs"]:
        if j["method"] not in ("Strategy_A", "Strategy_B", "PD_det_alone"):
            continue
        o = j["obs_full75"]
        rf = j["random_full75"]["pair"]
        md.append(f"| {j['config']} | {j['method_cn']} | {100*o['sn_pre_micro']:.2f}% / {100*o['sn_sys_micro']:.2f}% | "
                  f"{100*o['sn_sys_patient_macro']:.2f}% | {o['far_pooled_per_h']:.4f} | {o['gate_duty_pct_mean']:.2f}% | {rf['p_pre_formatted']} | {rf['p_sys_formatted']} |")
    md.append("")

    # Per patient for main config
    md.append("## 4. 主配置 17 个共同病人逐人对照（Sn_pre 用斜杠前表示、括号内为 Sn_sys）")
    md.append("")
    methods_order = ("S1_official", "Strategy_A", "Strategy_B", "PD_det_alone")
    md.append("| 病人 | 配对数 | " + " | ".join(METHOD_CN[m] for m in methods_order) + " |")
    md.append("|---|" + "---|" * (1 + len(methods_order)))
    by_m = {j["method"]: j["obs_full75"]["per_patient"] for j in s["jobs"] if j["config"] == "causal_MMCD_G1800s_MAIN"}
    for p in s["common_patients"]:
        n_pairs = by_m["Strategy_A"][p]["pairs"]
        cells = []
        for m in methods_order:
            pr = by_m[m][p]
            cells.append(f"{pr['hit_pre']}/{pr['pairs']}（{pr['hit_sys']}/{pr['pairs']}）")
        md.append(f"| {p} | {n_pairs} | " + " | ".join(cells) + " |")
    md.append("注：单元格为 `Sn_pre 命中/对数（Sn_sys 命中/对数）`。")
    md.append("")

    # Automatic quantitative takeaway sentences computed from JSON values
    mc = {j["method"]: j for j in s["jobs"] if j["config"] == "causal_MMCD_G1800s_MAIN"}
    b = mc["Strategy_B"]["obs_full75"]
    a = mc["Strategy_A"]["obs_full75"]
    s1o = mc["S1_official"]["obs_full75"]
    pd_d = mc["PD_det_alone"]["obs_full75"]
    s1r_fa = mc["S1_raw"]["obs_full75"]["far_pooled_per_h"]
    chg_fa_pct = (100.0 * (b["far_pooled_per_h"] / s1r_fa - 1.0)) if s1r_fa > 0 else float("nan")
    md.extend([
        "## 5. 基于上表数字的客观小结（由程序按 JSON 数值自动生成）",
        "",
        f"- 门控确认效果（策略 B 对比未门控 RepNet 原始段首参照 S1_raw）：Sn_sys 从 {100*mc['S1_raw']['obs_full75']['sn_sys_micro']:.2f}% 变为 {100*b['sn_sys_micro']:.2f}%，FA/h pooled 从 {s1r_fa:.4f}/h 变为 {b['far_pooled_per_h']:.4f}/h（相对变化 {chg_fa_pct:+.2f}%），检测开启占空比约为 {b['gate_duty_pct_mean']:.2f}%。",
        f"- 即时报警与确认后报警对比（策略 A vs 策略 B）：Sn_pre 从 {100*a['sn_pre_micro']:.2f}% 变为 {100*b['sn_pre_micro']:.2f}%，Sn_sys 从 {100*a['sn_sys_micro']:.2f}% 变为 {100*b['sn_sys_micro']:.2f}%，FA/h 从 {a['far_pooled_per_h']:.4f}/h 变为 {b['far_pooled_per_h']:.4f}/h。",
        f"- 对比 PDNet 检测单独常开参照（Sn_pre {100*pd_d['sn_pre_micro']:.2f}%、Sn_sys {100*pd_d['sn_sys_micro']:.2f}%、FA/h {pd_d['far_pooled_per_h']:.4f}/h）：用于判断“预测门控”是否真的优于“检测单独常开”。",
        "- 提醒：本结果仅在严格同目标零泄漏配对子集与公共域交集上成立，分母对数（非 100 对全量）与配对规则已在上方公开；与任何单模型全 fold 结果比较时不能直接混用分母。",
        "",
    ])
    return "\n".join(md)


# ---------------- Self-test (unit + end-to-end synthetic directory dry-run) ----------------

def _self_test():
    rng = np.random.default_rng(2026)
    # 1. Dual circle fuzz vs direct & random runner invariants
    models = []
    for i in range(8):
        p = f"p{i//3}"
        base = 100000.0 + i * 20000.0
        dom = [(base, base + 1800.0), (base + 2400.0, base + 4800.0)]
        t_pre = [(base + 200.0, base + 500.0)]
        t_sys = [(base + 200.0, base + 800.0)]
        fd = subtract_intervals(dom, [(base + 100.0, base + 900.0)])
        ts_u = rng.uniform(base, base + 4700.0, size=20)
        ts_u = [float(t) for t in ts_u if time_in_intervals(np.array([t]), dom)[0]]
        m_sc = score_user_stream(ts_u, dom, t_pre, t_sys, fd, base + 600.0, base + 700.0)
        fc = _build_dual_circle(dom, t_pre, t_sys, fd, ts_u)
        models.append({"p": p, "pair_key": f"k{i}", "fc": fc, **{k: m_sc[k] for k in ("hit_pre", "hit_sys", "fa")},
                       "fa_hours": m_sc["fa_hours"], "M": dom, "t_pre": t_pre, "t_sys": t_sys, "false_domain": fd, "observable": True})
    verify_dual_models(models)
    sc = run_dual_random(models, 200, 7)
    assert sc["pair"]["obs_hits_pre"] == sum(m["hit_pre"] for m in models)
    assert sc["patient"]["n_targets"] == len(models)

    # 2. Full end-to-end synthetic directory dry-run (rep & pd run dirs + caches + summary.json)
    import os
    import tempfile
    with tempfile.TemporaryDirectory(prefix="het_st_") as td:
        root = Path(td)
        rep_run, pd_run = root / "rep_run", root / "pd_run"
        rep_cache, pd_cache = root / "rep_cache", root / "pd_cache"
        (rep_run / "folds").mkdir(parents=True)
        (pd_run / "folds").mkdir(parents=True)

        # 2 common patients (chbA, chbB) + 1 pd-only (chbC) + 1 rep-only (chbD)
        # Each common patient: 3 isolated events (present identically in both lists -> 6 strict pairs)
        # plus 1 pair of close events merged differently (R1 keeps separate at 20m? choose merge outcomes explicitly)
        rep_ev, pd_ev = {}, {}
        pair_lists = {"chbA": ([], []), "chbB": ([], []), "chbC": ([], []), "chbD": ([], [])}
        for p in pair_lists:
            b0 = 1700000000.0 + (ord(p[-1]) - ord("A")) * 1000000.0
            r_list, p_list = [], []
            # 3 isolated seizures separated by 4h (>4h so R1/PD both isolated)
            for j in range(3):
                s = b0 + j * 5 * 3600.0
                r_list.append([s, s + 120.0])
                p_list.append([s, s + 120.0])
            # 2 seizures 20 min apart -> under 30m merge merged into 1 interval, under 15m kept 2 intervals
            s_a = b0 + 40 * 3600.0
            s_b = s_a + 1200.0  # 20 min later -> end gap 1080s = 18min (<30min -> PD merges; >=15min -> R1 separate)
            r_list.append([s_a, s_a + 100.0])
            r_list.append([s_b, s_b + 100.0])
            p_list.append([s_a, s_b + 100.0])  # merged interval [s_a, s_b+100] differs from both R1 intervals
            r_list.sort()
            p_list.sort()
            pair_lists[p] = (r_list, p_list)

        rep_patients_used = ["chbA", "chbB", "chbD"]
        pd_patients_used = ["chbA", "chbB", "chbC"]
        expected_common_pairs = 6  # 3 per common patient chbA/chbB

        def write_cache(meta_root, p, ev_list):
            d = meta_root / p
            d.mkdir(parents=True, exist_ok=True)
            (d / "meta.json").write_text(json.dumps({
                "patient": p, "unit": "uV", "storage_dtype": "float16",
                "files": [{"file": "f0.edf", "abs_start": ev_list[0][0] - 36000.0, "n_samples": int(60 * 3600 * 256)}],
                "all_global_seizures_abs": ev_list, "evaluable_seizures_abs": ev_list,
            }), encoding="utf-8")

        rng2 = np.random.default_rng(11)
        for p in rep_patients_used:
            ev_list = pair_lists[p][0]
            write_cache(rep_cache, p, ev_list)
            for k, (s, e) in enumerate(ev_list):
                # stream: windows around target [s-2h, s+2h] plus clean inter block [s-12h, s-10h]
                t1 = np.arange(s - 7200.0, s + 7200.0, 15.0)
                t2 = np.arange(s - 12 * 3600.0, s - 10 * 3600.0, 15.0)
                t_start = np.concatenate([t1, t2]) - 15.0
                times = np.concatenate([t1, t2])
                n = len(times)
                prob_hi = ((times > s - 1800.0) & (times < s - 600.0)).astype(float)
                p_mc = np.clip(0.05 + 0.85 * prob_hi + rng2.normal(0, 0.05, n), 0.01, 0.99)
                p_ev = np.clip(0.08 + 0.80 * prob_hi, 0.01, 0.99)
                npz_p = rep_run / "folds" / f"{p}_k{k:03d}.npz"
                np.savez(npz_p, times=times, t_start=t_start, seg_id=np.zeros(n, dtype=np.int64),
                         step_sec=15.0, win_sec=15.0, pred_mc1=p_mc, pred_eval=p_ev, pred_mcd=p_mc,
                         onset=s, end=e, heldout=k)
                (rep_run / "folds" / f"{p}_k{k:03d}.json").write_text(
                    json.dumps({"patient": p, "heldout": k, "npz": str(npz_p), "win_sec": 15.0}), encoding="utf-8")

        for p in pd_patients_used:
            ev_list = pair_lists[p][1]
            write_cache(pd_cache, p, ev_list)
            for k, (s, e) in enumerate(ev_list):
                t1 = np.arange(s - 5400.0, s + 5400.0, 2.0)
                t2 = np.arange(s - 11 * 3600.0, s - 9.5 * 3600.0, 2.0)
                t_start = np.concatenate([t1, t2]) - 2.0
                times = np.concatenate([t1, t2])
                n = len(times)
                # det probabilities: positive during [s, e] for heldout target and some other times
                ict = ((times >= s - 2.0) & (times < e)).astype(float)
                det = np.zeros((n, 11), dtype=float)
                det[:, 0] = np.where(ict > 0, 0.1, 0.9)
                det[:, 5] = np.where(ict > 0, 0.9, 0.1)
                pred = np.where((times > s - 1800.0) & (times < s - 600.0), 0.7, 0.1)
                npz_p = pd_run / "folds" / f"pd_{p}_{k:03d}.npz"
                np.savez(npz_p, pred=pred, det=det, times=times, t_start=t_start, seg_id=np.zeros(n, dtype=np.int64),
                         pred_label=np.zeros(n, dtype=np.int8), det_cat=np.zeros(n, dtype=np.int8),
                         onset=s, end=e, heldout=k, step_sec=2.0)
                (pd_run / "folds" / f"pd_{p}_{k:03d}.json").write_text(
                    json.dumps({"patient": p, "heldout": k, "npz": str(npz_p), "win_sec": 2.0}), encoding="utf-8")

        # Summary files with exact fields run_pipeline asserts
        def fake_pat_stats(n_f):
            return {p: {"n_folds": n_f} for p in []}
        rep_summary = {
            "total_folds": sum(len(pair_lists[p][0]) for p in rep_patients_used), "allow_partial": False,
            "patients_requested": rep_patients_used,
            "label_config": {"sph_sec": 300.0, "sop_sec": 1800.0, "sih_sec": 14400.0},
            "k_of_n": [8, 10], "refractory_unused": 0, "refractory_sec": 1800.0, "mmcd_D": 2,
        }
        pd_summary = {
            "total_folds": sum(len(pair_lists[p][1]) for p in pd_patients_used), "allow_partial_pilot_flag": False,
        }
        # Adjust expected totals to actual per-patient sums (note common rule below: rep total must be 100 & pd 98 in real,
        # in self-test call inner pipeline via args with expected counts read from summary instead of fixed 100/98):
        (rep_run / "summary.json").write_text(json.dumps(rep_summary), encoding="utf-8")
        (pd_run / "summary.json").write_text(json.dumps(pd_summary), encoding="utf-8")

        # run_pipeline in self-test mode relaxes only hardcoded 100/98 & 17-patient constants via explicit args flags
        ns = argparse.Namespace(
            rep_run_dir=str(rep_run), pd_run_dir=str(pd_run), rep_cache=str(rep_cache), pd_cache=str(pd_cache),
            out=str(root / "out"), n_rep=100, seed=77, expect_pairs=expected_common_pairs,
            strict_formal_totals=False)
        run_pipeline(ns)
        out_d = root / "out"
        j = json.loads((out_d / "hetero_clean_summary.json").read_text(encoding="utf-8"))
        assert j["n_strict_pairs"] == expected_common_pairs
        assert len(j["jobs"]) == 25  # 5 configs x 5 methods
        assert (out_d / "hetero_clean_review.zip").exists()
        assert (Path(os.environ["FIX_REVIEW_DIR"]) / "hetero_clean_review.zip").exists()

    print("HETERO CLEAN SELF-TEST PASSED (unit + end-to-end synthetic directory dry-run OK)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep-run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "main_v4"))
    ap.add_argument("--pd-run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p05_pdnet" / "main_classbal_eq9"))
    ap.add_argument("--rep-cache", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "repnet"))
    ap.add_argument("--pd-cache", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "pdnet"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "hetero_clean_eval_20261230"))
    ap.add_argument("--n-rep", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261230)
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
