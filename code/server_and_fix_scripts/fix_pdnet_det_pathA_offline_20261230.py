#!/usr/bin/env python
"""PDNet Detector-alone 途径 A 离线重评分与 OOF 阈值/判据评估（纯 CPU、只读已保存概率）。

NEW standalone script; never modifies locked scripts, formal run outputs, or caches.
Pipeline guards:
  1. Hard tie-out of formal baseline (argmax_ictal, event_gap=2s, refractory=30s) to formal
     summary.json (8 fields) and per_patient_summary.csv (20 patients x sn/far/lat) before
     any new scan.
  2. Every (config, fold) official eval_detection_events result cross-checked against an
     independent numpy interval-mask implementation.
  3. All Monte Carlo circle models for ALL jobs (45 fixed + 18 OOF) are brute-force verified
     against official eval_detection_events BEFORE any random replicate is drawn.
  4. OOF selection receives only other folds' records (physical dictionary filtering, target
     fold record physically absent; self-test perturbs target fold records to prove invariance).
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

PINNED_MODULES = {
    "fix_common_20261229.py": "3598b99eeb740f69590a0a1f6a48e240a3ce8d8af56379dd3c7f606e004aeb2c",
    "fix_offline_metrics_20261229.py": "40f0f192e9d2cf43e11d073c22bb686253258b01a8c567c036ffde82cbfa862b",
    "fix_pdnet_exact_random_20261229.py": "948b52e065181eb24c59a718ace37c572886d2d0c087428c7feb4c2d18d91c81",
}


def verify_pinned_modules():
    for fn, h in PINNED_MODULES.items():
        p = HERE / fn
        if not p.is_file():
            raise RuntimeError(f"missing pinned module {p}")
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != h:
            raise RuntimeError(f"pinned module SHA256 mismatch {fn}: got {got} expected {h}")


verify_pinned_modules()

import torch
assert not torch.cuda.is_available() and not torch.cuda.is_initialized(), "This script must run strictly on CPU (CUDA hidden)."

from fix_common_20261229 import (
    PDNET_PATIENTS, contiguous_segment_ids, domain_intervals_from_mask, subtract_intervals,
    intersect_intervals, interval_hours, time_in_intervals, group_detection_events,
    detection_class_positive, eval_detection_events, load_clean_cache_meta,
    atomic_write_json, atomic_write_text, write_csv, make_zip, publish_review,
    isolated_review_env,
)
from fix_pdnet_exact_random_20261229 import (
    build_fold_circle, verify_circle_against_official, score_fold_circle,
    run_random_for_models,
)
from pathlib import Path as _P
assert _P(os.path.realpath(__import__("fix_common_20261229").__file__)) == _P(os.path.realpath(HERE / "fix_common_20261229.py")), "fix_common imported from unexpected path"


def build_fixed_configs():
    cfgs = []
    for refr in (0.0, 10.0, 30.0):
        cfgs.append({"ci": len(cfgs), "decision": "argmax_ictal", "thr": 0.5, "refractory": float(refr)})
    for dec in ("sum_ictal_prob", "max_ictal_prob"):
        for thr in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
            for refr in (0.0, 10.0, 30.0):
                cfgs.append({"ci": len(cfgs), "decision": dec, "thr": float(round(thr, 2)), "refractory": float(refr)})
    assert len(cfgs) == 45
    return cfgs


FIXED_CONFIGS = build_fixed_configs()
BASE_CI = next(i for i, c in enumerate(FIXED_CONFIGS)
               if c["decision"] == "argmax_ictal" and c["refractory"] == 30.0)
assert BASE_CI == 2


def cfg_label(c):
    if c["decision"] == "argmax_ictal":
        return f"argmax_ictal(忽略θ)/refr{int(c['refractory'])}s"
    return f"{c['decision']}/θ={c['thr']:.2f}/refr{int(c['refractory'])}s"


def cfg_short_key(c):
    return f"{c['decision']}_th{c['thr']:.2f}_refr{int(c['refractory'])}"


def load_fold_stream_local(npz_path):
    z = np.load(npz_path)
    times = z["times"].astype(np.float64)
    seg_raw = z["seg_id"].astype(np.int64)
    step_sec = float(z["step_sec"])
    seg = contiguous_segment_ids(times, seg_raw, expected_dt=step_sec)
    det = z["det"].astype(np.float64)
    assert det.shape == (len(times), 11), (det.shape, len(times))
    return {
        "times": times, "seg": seg, "seg_raw": seg_raw, "det": det,
        "onset": float(z["onset"]), "end": float(z["end"]), "step_sec": step_sec,
    }


def official_det_eval(st, dom, all_seiz, event_gap, refractory, decision, prob_threshold):
    ev = group_detection_events(
        st["times"], st["det"], seg_ids=st["seg"], expected_dt=st["step_sec"],
        event_gap=float(event_gap), refractory=float(refractory),
        decision=decision, prob_threshold=float(prob_threshold),
    )
    for e in ev:
        assert e["t"] <= e["t_end"] + 1e-9
    r = eval_detection_events(ev, dom, [(st["onset"], st["end"])], all_seiz, max_latency_sec=None)
    ts = np.array([float(e["t_alert"] if "t_alert" in e else e["t"]) for e in ev], dtype=np.float64)
    # Independent numpy interval-mask implementation (no binary search helper).
    def in_iv(x, ivs):
        m = np.zeros(x.shape, dtype=bool)
        for a, b in ivs:
            m |= (x >= float(a) - 1e-6) & (x <= float(b) + 1e-6)
        return m
    in_dom = in_iv(ts, dom) if len(ts) else np.zeros(0, dtype=bool)
    ts_dom = ts[in_dom]
    sel = (ts_dom >= st["onset"] - 1e-6) & (ts_dom <= st["end"] + 1e-6)
    hit_ind = bool(sel.any())
    lat_ind = float(ts_dom[sel].min() - st["onset"]) if hit_ind else float("nan")
    false_dom = subtract_intervals(dom, all_seiz)
    fa_ind = int(in_iv(ts_dom, false_dom).sum()) if len(ts_dom) else 0
    fh_ind = interval_hours(false_dom)
    off_hit = bool(r["successes"][0]) if r["successes"] else False
    off_lat = float(r["latencies"][0]) if (r["latencies"] and off_hit) else float("nan")
    assert hit_ind == off_hit, ("independent hit mismatch", hit_ind, off_hit)
    assert fa_ind == int(r["false_events"]), ("independent FA mismatch", fa_ind, r["false_events"])
    assert abs(fh_ind - float(r["false_hours"])) < 1e-9
    assert (math.isnan(lat_ind) and math.isnan(off_lat)) or abs(lat_ind - off_lat) < 1e-9
    return ts, {
        "hit": off_hit, "latency": off_lat,
        "fa": int(r["false_events"]), "fh": float(r["false_hours"]),
        "n_ev": int(len(ev)), "n_ev_not_in_dom": int(len(ts) - len(ts_dom)),
    }


def aggregate_det(records):
    by_p = {}
    for r in records:
        by_p.setdefault(r["p"], []).append(r)
    p_recs = {}
    for p, fms in by_p.items():
        n = len(fms)
        hits = sum(1 for m in fms if m["hit"])
        fa = sum(m["fa"] for m in fms)
        fh = sum(m["fh"] for m in fms)
        lats = [m["latency"] for m in fms if m["hit"] and not math.isnan(m["latency"])]
        p_recs[p] = {
            "sn": hits / float(n), "hits": hits, "n": n,
            "far": (fa / fh) if fh > 0 else float("nan"), "fa": fa, "fh": fh,
            "latency": float(np.mean(lats)) if lats else float("nan"),
        }
    vals = list(p_recs.values())
    n_tot = sum(r["n"] for r in vals)
    hits_tot = sum(r["hits"] for r in vals)
    fa_tot = sum(r["fa"] for r in vals)
    fh_tot = sum(r["fh"] for r in vals)
    lats_p = [r["latency"] for r in vals if not math.isnan(r["latency"])]
    lats_f = [r["latency"] for r in records if r["hit"] and not math.isnan(r["latency"])]
    return {
        "sn_patient_macro": float(np.mean([r["sn"] for r in vals])),
        "sn_fold_micro": hits_tot / float(n_tot) if n_tot else float("nan"),
        "far_patient_macro": float(np.nanmean([r["far"] for r in vals])),
        "far_pooled": fa_tot / fh_tot if fh_tot > 0 else float("nan"),
        "latency_patient_macro": float(np.mean(lats_p)) if lats_p else float("nan"),
        "latency_fold_mean": float(np.mean(lats_f)) if lats_f else float("nan"),
        "latency_fold_median": float(np.median(lats_f)) if lats_f else float("nan"),
        "total_false_events": int(fa_tot), "total_false_hours": float(fh_tot),
        "hits": int(hits_tot), "n_folds": int(n_tot), "n_patients": int(len(vals)),
        "per_patient": p_recs,
    }


def classify_baseline_fold(st, dom, all_seiz, ev_base, r_base):
    times, det = st["times"], st["det"]
    onset, end, step = st["onset"], st["end"], st["step_sec"]
    pos_base = detection_class_positive(det, "argmax_ictal", 0.5)
    twin = (times > onset + 1e-6) & (times <= end + 1e-6)
    n_pos_t = int((pos_base & twin).sum())
    p_sum = det[:, 4:7].sum(axis=1)
    p_max = det[:, 4:7].max(axis=1)
    arg_cls = det.argmax(axis=1)
    arg_hist = [int(((arg_cls == c) & twin).sum()) for c in range(11)]
    p_sum_peak = float(p_sum[twin].max()) if twin.any() else float("nan")
    p_max_peak = float(p_max[twin].max()) if twin.any() else float("nan")
    lat_base = float(r_base["latencies"][0]) if r_base["successes"][0] else float("nan")
    rec = {
        "n_target_win": int(twin.sum()), "n_pos_argmax_in_target": n_pos_t,
        "p_sum_peak_in_target": p_sum_peak, "p_max_peak_in_target": p_max_peak,
        "n_psum_ge_05_in_target": int((p_sum[twin] >= 0.5).sum()) if twin.any() else 0,
        "n_pmax_ge_05_in_target": int((p_max[twin] >= 0.5).sum()) if twin.any() else 0,
        "lat_base": lat_base,
        "hit_if_refr0": False, "first_target_pos_ev_t_rel_onset": None,
        "arg_hist": arg_hist,
    }
    if r_base["successes"][0]:
        rec.update({"cat": "HIT", "sub": "基线已命中"})
        return rec
    if n_pos_t > 0:
        pos_idx = np.flatnonzero(pos_base & twin)
        i0 = int(pos_idx[0])
        cov = [e for e in ev_base if float(e["t"]) - 1e-6 <= float(times[i0]) <= float(e["t_end"]) + 1e-6]
        assert len(cov) == 1, ("positive window not covered by exactly 1 event", times[i0], len(cov))
        rec["first_target_pos_ev_t_rel_onset"] = float(cov[0]["t"]) - onset
        ev_r0 = group_detection_events(
            times, det, seg_ids=st["seg"], expected_dt=step,
            event_gap=max(step, 2.0), refractory=0.0, decision="argmax_ictal", prob_threshold=0.5,
        )
        r_r0 = eval_detection_events(ev_r0, dom, [(onset, end)], all_seiz, max_latency_sec=None)
        hit_r0 = bool(r_r0["successes"][0])
        rec["hit_if_refr0"] = hit_r0
        if hit_r0:
            rec.update({"cat": "C1", "sub": "C1a_30s跨段合并吞并(去合并即可命中)"})
        else:
            rec.update({"cat": "C1", "sub": "C1b_连续阳性段起点本身在onset前"})
    elif not twin.any():
        rec.update({"cat": "C0", "sub": "C0_目标发作区间无测试窗", "hit_if_refr0": False,
                    "first_target_pos_ev_t_rel_onset": None})
    else:
        rec["first_target_pos_ev_t_rel_onset"] = None
        rec["hit_if_refr0"] = False
        n_psum05 = rec["n_psum_ge_05_in_target"]
        if n_psum05 > 0:
            rec.update({"cat": "C2", "sub": "C2_概率判据(sum≥0.5)有信号但argmax被邻类分票"})
        else:
            pm = p_max_peak
            if pm >= 0.3:
                sub = "C3a_max峰值在[0.3,0.5)"
            elif pm >= 0.2:
                sub = "C3b_max峰值在[0.2,0.3)"
            elif pm >= 0.1:
                sub = "C3c_max峰值在[0.1,0.2)"
            else:
                sub = "C3d_max峰值<0.1"
            rec.update({"cat": "C3", "sub": sub})
    return rec


def select_oof_config(target_key, cand_indices, cell_by_fold, target_far, fallback_mode):
    """target_key=(p,k). Only other folds of patient p are placed inside sub."""
    p, k = target_key
    sub = {fk: cell_by_fold[fk] for fk in cell_by_fold if fk[0] == p and fk[1] != k}
    assert target_key not in sub
    assert all(fk[0] == p and fk[1] != k for fk in sub)
    n_t = len(sub)
    if n_t == 0:
        return cand_indices[0], False, True, []
    rows_c = []
    for ci in cand_indices:
        hits_s = sum(int(sub[fk][ci]["hit"]) for fk in sub)
        fa_s = sum(int(sub[fk][ci]["fa"]) for fk in sub)
        fh_s = sum(float(sub[fk][ci]["fh"]) for fk in sub)
        sn_o = hits_s / float(n_t)
        far_o = (fa_s / fh_s) if fh_s > 0 else float("inf")
        rows_c.append({"ci": ci, "other_fold_sn": sn_o, "other_fold_far_pooled": far_o})
    ok = [r for r in rows_c if r["other_fold_far_pooled"] <= target_far]
    pool = ok if ok else rows_c

    def key_formal(r):
        return (r["other_fold_sn"], -r["other_fold_far_pooled"], -abs(FIXED_CONFIGS[r["ci"]]["thr"] - 0.5))

    def key_cons(r):
        return (r["other_fold_far_pooled"], -r["other_fold_sn"], abs(FIXED_CONFIGS[r["ci"]]["thr"] - 0.5))

    if fallback_mode == "formal_max_sn":
        best = max(pool, key=key_formal)
    elif fallback_mode == "conservative_min_far":
        best = max(pool, key=key_formal) if ok else min(rows_c, key=key_cons)
    else:
        raise ValueError(fallback_mode)
    return int(best["ci"]), bool(ok), False, rows_c


def mc_from_verified_models(models, n_rep, seed, n_targets_total):
    """Exact MC body of locked run_random_for_models (circle pre-verification already done)."""
    obs_h = sum(1 for _p, _fc, mh, _fa in models if mh)
    obs_fa = sum(int(mfa) for _p, _fc, _mh, mfa in models)
    obs_fh = sum(fc["fa_hours"] for _p, fc, _mh, _fa in models)
    rng = np.random.default_rng(seed)
    pats = sorted({p for p, _fc, _mh, _fa in models})
    scopes = {}
    for scope in ("fold", "patient"):
        B = int(n_rep)
        U = np.empty((B, len(models)), dtype=np.float64)
        if scope == "fold":
            U = rng.random(size=(B, len(models)))
        else:
            pu = rng.random(size=(B, len(pats)))
            pmap = {p: i for i, p in enumerate(pats)}
            for mi, (p, _fc, _mh, _fa) in enumerate(models):
                U[:, mi] = pu[:, pmap[p]]
        nh = np.zeros(B, dtype=np.int64)
        nfa = np.zeros(B, dtype=np.int64)
        chunk = 250
        for b0 in range(0, B, chunk):
            b1 = min(B, b0 + chunk)
            hc = np.zeros(b1 - b0, dtype=np.int64)
            fac = np.zeros(b1 - b0, dtype=np.int64)
            for mi, (_p, fc, _mh, _fa) in enumerate(models):
                hh, ff = score_fold_circle(fc, U[b0:b1, mi] * fc["L"])
                hc += hh
                fac += ff
            nh[b0:b1] = hc
            nfa[b0:b1] = fac
        p_up = (1.0 + int(np.sum(nh >= obs_h))) / float(B + 1)
        p_lo = (1.0 + int(np.sum(nh <= obs_h))) / float(B + 1)
        em = (nfa == obs_fa)
        ne = int(em.sum())
        scopes[scope] = {
            "obs_hits": obs_h, "n_targets": int(n_targets_total),
            "obs_sn_micro": obs_h / float(n_targets_total) if n_targets_total else float("nan"),
            "null_expected_hits": float(nh.mean()),
            "null_expected_sn_micro": float(nh.mean()) / float(n_targets_total) if n_targets_total else float("nan"),
            "p_upper_better_than_random": p_up,
            "p_upper_formatted": (f"<={1.0/(B+1):.4g}" if int(np.sum(nh >= obs_h)) == 0 else f"{p_up:.4g}"),
            "p_lower_worse_than_random": p_lo,
            "obs_fa": obs_fa, "fixed_false_hours": obs_fh,
            "obs_far_per_h": (obs_fa / obs_fh) if obs_fh > 0 else float("nan"),
            "null_mean_fa": float(nfa.mean()),
            "null_mean_far_per_h": (float(nfa.mean()) / obs_fh) if obs_fh > 0 else float("nan"),
            "exact_same_fa_replicates": ne,
            "p_upper_exact_same_fa": ((1.0 + int(np.sum(nh[em] >= obs_h)) / float(ne + 1)) if ne >= 30 else None),
        }
    return scopes


def _ew(s):
    return sum(2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1 for ch in str(s))


def _pad(s, w):
    s = str(s)
    return s + " " * max(0, w - _ew(s))


def print_table(title, headers, rows):
    print(f"\n=== {title} ===", flush=True)
    str_rows = [[str(x) for x in r] for r in rows]
    widths = [max([_ew(h)] + [_ew(r[j]) for r in str_rows]) for j, h in enumerate(headers)]
    print(" | ".join(_pad(h, widths[j]) for j, h in enumerate(headers)), flush=True)
    print("-+-".join("-" * w for w in widths), flush=True)
    for r in str_rows:
        print(" | ".join(_pad(r[j], widths[j]) for j in range(len(headers))), flush=True)


def core_analysis(fold_keys, streams, dom_by_k, all_seiz_by_p, n_rep, seed, do_random, target_fars):
    t0 = time.time()
    nf = len(fold_keys)
    assert nf == len(set(fold_keys))

    print(f"[pre 1/5] Evaluating {len(FIXED_CONFIGS)} fixed configs x {nf} folds with independent cross-check...", flush=True)
    # grid_out[ci][fi] = {"hit","latency","fa","fh","ts","pos_win_frac"}
    grid_out = []
    for ci, cfg in enumerate(FIXED_CONFIGS):
        rows_ci = []
        for fk in fold_keys:
            st = streams[fk]
            dom = dom_by_k[fk]
            all_seiz = all_seiz_by_p[fk[0]]
            eg = max(st["step_sec"], 2.0)
            ts, m = official_det_eval(st, dom, all_seiz, eg, cfg["refractory"], cfg["decision"], cfg["thr"])
            pos = detection_class_positive(st["det"], cfg["decision"], cfg["thr"])
            pos_frac = float(pos.mean()) if len(pos) else 0.0
            rows_ci.append({"p": fk[0], "k": fk[1], "ts": ts, "pos_win_frac": pos_frac, **m})
        grid_out.append(rows_ci)
        if (ci + 1) % 15 == 0:
            print(f"  ... fixed configs {ci + 1}/45 done ({time.time() - t0:.1f}s)", flush=True)

    # Baseline tie-out to formal summary and per-patient CSV is performed by caller via this record.
    base_records = grid_out[BASE_CI]
    base_agg = aggregate_det(base_records)

    # Monotone set-inclusion theorem checks for refractory=0 vs 30 at argmax_ictal:
    ci_arg_r0 = next(i for i, c in enumerate(FIXED_CONFIGS) if c["decision"] == "argmax_ictal" and c["refractory"] == 0.0)
    assert aggregate_det(grid_out[ci_arg_r0])["hits"] >= base_agg["hits"]
    assert aggregate_det(grid_out[ci_arg_r0])["total_false_events"] >= base_agg["total_false_events"]

    # argmax_ictal ignores prob_threshold at real-data level (assert on all folds)
    for fk in fold_keys:
        st = streams[fk]
        ev_a = group_detection_events(st["times"], st["det"], seg_ids=st["seg"], expected_dt=st["step_sec"],
                                      event_gap=max(st["step_sec"], 2.0), refractory=30.0,
                                      decision="argmax_ictal", prob_threshold=0.01)
        ev_b = group_detection_events(st["times"], st["det"], seg_ids=st["seg"], expected_dt=st["step_sec"],
                                      event_gap=max(st["step_sec"], 2.0), refractory=30.0,
                                      decision="argmax_ictal", prob_threshold=0.99)
        assert [e["t"] for e in ev_a] == [e["t"] for e in ev_b]

    print("[pre 2/5] Baseline miss taxonomy...", flush=True)
    tax_rows = []
    for fi, fk in enumerate(fold_keys):
        st = streams[fk]
        dom = dom_by_k[fk]
        all_seiz = all_seiz_by_p[fk[0]]
        ev_base = group_detection_events(st["times"], st["det"], seg_ids=st["seg"], expected_dt=st["step_sec"],
                                         event_gap=max(st["step_sec"], 2.0), refractory=30.0,
                                         decision="argmax_ictal", prob_threshold=0.5)
        r_base = eval_detection_events(ev_base, dom, [(st["onset"], st["end"])], all_seiz, max_latency_sec=None)
        assert bool(r_base["successes"][0]) == base_records[fi]["hit"]
        assert int(r_base["false_events"]) == base_records[fi]["fa"]
        tr = classify_baseline_fold(st, dom, all_seiz, ev_base, r_base)
        tax_rows.append({
            "patient": fk[0], "fold_k": fk[1], "onset": st["onset"], "end": st["end"],
            "seiz_dur_s": st["end"] - st["onset"], "fa_base": base_records[fi]["fa"],
            **tr,
        })
    n_miss = sum(1 for r in tax_rows if r["cat"] != "HIT")
    assert sum(1 for r in tax_rows if r["cat"] == "HIT") + n_miss == nf
    cat_counts = {}
    sub_counts = {}
    for r in tax_rows:
        if r["cat"] == "HIT":
            continue
        cat_counts[r["cat"]] = cat_counts.get(r["cat"], 0) + 1
        sub_counts[r["sub"]] = sub_counts.get(r["sub"], 0) + 1
    assert sum(cat_counts.values()) == n_miss
    assert sum(sub_counts.values()) == n_miss
    n_c1a = sub_counts.get("C1a_30s跨段合并吞并(去合并即可命中)", 0)
    assert n_c1a == aggregate_det(grid_out[ci_arg_r0])["hits"] - base_agg["hits"], (
        "C1a count must equal hit gain of refractory 0 vs 30 at argmax_ictal",
        n_c1a, aggregate_det(grid_out[ci_arg_r0])["hits"] - base_agg["hits"])

    # OOF cell table (leak-free: hit/fa/fh per fold from its own OOF stream only)
    cell_by_fold = {}
    for fi, fk in enumerate(fold_keys):
        cell_by_fold[fk] = {ci: grid_out[ci][fi] for ci in range(len(FIXED_CONFIGS))}

    oof_specs = []
    cand_oof1 = [i for i, c in enumerate(FIXED_CONFIGS) if c["decision"] == "sum_ictal_prob" and c["refractory"] == 30.0]
    cand_oof2 = [i for i, c in enumerate(FIXED_CONFIGS) if c["refractory"] == 30.0]
    cand_oof3 = list(range(len(FIXED_CONFIGS)))
    assert len(cand_oof1) == 7 and len(cand_oof2) == 15 and len(cand_oof3) == 45
    for sname, cands in (("OOF1_仅调sum阈值(refr30固定)", cand_oof1),
                         ("OOF2_选判据与θ(refr30固定)", cand_oof2),
                         ("OOF3_联合选判据θ与refr", cand_oof3)):
        for tf in target_fars:
            for fb in ("formal_max_sn", "conservative_min_far"):
                oof_specs.append({"name": sname, "cands": cands, "target_far": float(tf), "fallback": fb})

    print(f"[pre 3/5] Computing {len(oof_specs)} leak-isolated OOF selectors...", flush=True)
    oof_jobs_data = []
    for oi, spec in enumerate(oof_specs):
        chosen_ci_by_fk = {}
        target_met_by_fk = {}
        chosen_rows_log = []
        for fk in fold_keys:
            ci, tmet, fb_no_other, rows_c = select_oof_config(
                fk, spec["cands"], cell_by_fold, spec["target_far"], spec["fallback"])
            assert ci in spec["cands"]
            chosen_ci_by_fk[fk] = ci
            target_met_by_fk[fk] = bool(tmet) and not fb_no_other
            chosen_rows_log.append({"oof_row_id": f"oof{oi}", "patient": fk[0], "fold_k": fk[1],
                                    "chosen_ci": ci, "chosen_label": cfg_label(FIXED_CONFIGS[ci]),
                                    "target_met_on_other_folds": target_met_by_fk[fk],
                                    "fallback_no_other_folds": fb_no_other})
        recs = []
        for fi, fk in enumerate(fold_keys):
            ci = chosen_ci_by_fk[fk]
            g = grid_out[ci][fi]
            recs.append({"p": fk[0], "k": fk[1], "hit": g["hit"], "latency": g["latency"],
                         "fa": g["fa"], "fh": g["fh"]})
        agg_all = aggregate_det(recs)
        tm_recs = [recs[fi] for fi, fk in enumerate(fold_keys) if target_met_by_fk[fk]]
        agg_tm = aggregate_det(tm_recs) if tm_recs else None
        # Random circle models for OOF chosen event streams
        models_oof = []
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
            models_oof.append((fk[0], fc, bool(g["hit"]), int(g["fa"])))
        cfg_counts = {}
        for ci in chosen_ci_by_fk.values():
            cfg_counts[ci] = cfg_counts.get(ci, 0) + 1
        top_cfgs = sorted(cfg_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
        top_str = "; ".join(f"{cfg_label(FIXED_CONFIGS[ci])}×{cnt}" for ci, cnt in top_cfgs)
        oof_jobs_data.append({
            "id": f"oof{oi}", "spec": spec, "agg": agg_all, "agg_tm": agg_tm,
            "n_target_met": int(sum(1 for v in target_met_by_fk.values() if v)),
            "top_chosen": top_str, "models": models_oof, "log": chosen_rows_log,
        })

    # Build random models for all fixed configs too
    print("[pre 4/5] Building all interval circles...", flush=True)
    fixed_models = []
    for ci in range(len(FIXED_CONFIGS)):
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
        fixed_models.append(ms)

    all_mc_jobs = ([("fixed", ci, fixed_models[ci]) for ci in range(len(FIXED_CONFIGS))]
                   + [("oof", d["id"], d["models"]) for d in oof_jobs_data])
    # Pre-verify EVERY circle of EVERY job BEFORE any Monte Carlo sampling begins.
    t_ver = time.time()
    rng_ver = np.random.default_rng(2026123001)
    n_circles = 0
    for jidx, (jkind, jid, models) in enumerate(all_mc_jobs):
        for mi, (p, fc, mh, mfa) in enumerate(models):
            test_d = [0.0, 0.123456789012 * fc["L"]] + list(rng_ver.uniform(0.0, fc["L"], size=6))
            verify_circle_against_official(fc, test_d)
            h0, f0 = score_fold_circle(fc, np.array([0.0]))
            assert int(h0[0]) == int(mh) and int(f0[0]) == int(mfa), (jkind, jid, mi, h0[0], mh, f0[0], mfa)
            n_circles += 1
        if (jidx + 1) % 10 == 0 or jidx + 1 == len(all_mc_jobs):
            print(f"  ... pre-MC verified {jidx + 1}/{len(all_mc_jobs)} jobs ({time.time() - t_ver:.1f}s)", flush=True)
    print(f"[pre-MC verify OK] {n_circles} circles across {len(all_mc_jobs)} jobs all matched official scorer BEFORE Monte Carlo", flush=True)

    fixed_rand = [None] * len(FIXED_CONFIGS)
    oof_rand = {}
    if do_random:
        print(f"[MC] Running B={n_rep} circular shifts on all {len(all_mc_jobs)} jobs...", flush=True)
        t_mc = time.time()
        for jidx, (jkind, jid, models) in enumerate(all_mc_jobs):
            sc = mc_from_verified_models(models, n_rep, seed + jidx * 1009, nf)
            if jkind == "fixed":
                fixed_rand[jid] = sc
            else:
                oof_rand[jid] = sc
            if (jidx + 1) % 5 == 0 or jidx + 1 == len(all_mc_jobs):
                print(f"  ... MC jobs {jidx + 1}/{len(all_mc_jobs)} done ({time.time() - t_mc:.1f}s)", flush=True)
    else:
        print("[MC skipped by --skip-random]", flush=True)

    return {
        "base_agg": base_agg, "base_records": base_records,
        "grid_out": grid_out, "fixed_rand": fixed_rand,
        "tax_rows": tax_rows, "cat_counts": cat_counts, "sub_counts": sub_counts,
        "n_miss": n_miss, "oof_jobs_data": oof_jobs_data, "oof_rand": oof_rand,
        "elapsed_pre_mc": t_ver - t0, "n_circles_verified": n_circles,
    }


def verify_formal_tieout(base_agg, summary, per_patient_csv_path):
    ref = summary["systems"]["fixed"]["detector_alone"]
    checks = [
        ("sn_patient_macro", base_agg["sn_patient_macro"], ref["sn_patient_macro"], 1e-12),
        ("sn_fold_micro", base_agg["sn_fold_micro"], ref["sn_fold_micro"], 1e-12),
        ("far_patient_macro", base_agg["far_patient_macro"], ref["far_patient_macro"], 1e-9),
        ("far_pooled_fold_domains", base_agg["far_pooled"], ref["far_pooled_fold_domains"], 1e-9),
        ("latency_patient_macro", base_agg["latency_patient_macro"], ref["latency_patient_macro"], 1e-9),
        ("total_false_monitoring_hours", base_agg["total_false_hours"], ref["total_false_monitoring_hours"], 1e-6),
    ]
    for name, a, b, tol in checks:
        assert abs(a - float(b)) <= tol, f"tie-out {name}: {a} != {b}"
    assert base_agg["total_false_events"] == int(ref["total_false_events"]), (base_agg["total_false_events"], ref["total_false_events"])
    assert base_agg["n_folds"] == int(ref["folds"]) and base_agg["n_patients"] == int(ref["patients"])

    rows = list(csv.DictReader(open(per_patient_csv_path, encoding="utf-8-sig")))
    fixed_rows = [r for r in rows if r["threshold_mode"] == "fixed"]
    assert len(fixed_rows) == int(ref["patients"]), len(fixed_rows)
    n_cmp = 0
    for r in fixed_rows:
        p = r["patient"]
        pr = base_agg["per_patient"][p]
        assert int(r["folds"]) == pr["n"]
        assert abs(float(r["detector_alone_sn"]) - pr["sn"]) <= 1e-12, (p, "sn")
        assert abs(float(r["detector_alone_far"]) - pr["far"]) <= 1e-9, (p, "far")
        if r["detector_alone_aux"] == "":
            assert math.isnan(pr["latency"])
        else:
            assert abs(float(r["detector_alone_aux"]) - pr["latency"]) <= 1e-9, (p, "lat")
        n_cmp += 3
    print(f"[tie-out OK] formal Detector alone: {base_agg['hits']}/{base_agg['n_folds']} "
          f"Sn micro={100*base_agg['sn_fold_micro']:.2f}% macro={100*base_agg['sn_patient_macro']:.2f}% "
          f"FA={base_agg['total_false_events']} FH={base_agg['total_false_hours']:.4f}h "
          f"FAR pooled={base_agg['far_pooled']:.4f}/h macro={base_agg['far_patient_macro']:.4f}/h "
          f"latency_macro={base_agg['latency_patient_macro']:.2f}s; matched 6 float + 2 int summary fields + {n_cmp} per-patient CSV fields.", flush=True)


def make_readme(n_rep, do_random):
    return f"""PDNet Detector-alone 途径 A 离线重评分说明（纯 CPU，只读已保存 det 概率，未重训任何模型）

1. 数据来源与正式基线硬对账
   - 读取正式 PDNet main_classbal_eq9 的各 fold 保存概率 npz（患者内 LOSO，20 人 98 fold）。
   - 正式基线参数：decision=argmax_ictal（11 类 argmax 落在 4-6），event_gap=2.0 s，refractory=30.0 s，max_latency=None。
   - 正式基线先在 summary.json（8 项）与 per_patient_summary.csv（20 人 sn/far/aux 延迟）全部硬对账通过（容差 1e-9/1e-12），才开始任何新扫描。
   - 命中规则（与正式 eval_detection_events 完全一致）：报警事件首时间戳 t_alert 须满足 in_dom 且 onset <= t_alert <= end（t_alert < onset 不算命中；若 t_alert 落在非发作域则计为误报事件点）。
   - FA 计数规则：落在 false_domain = dom - 全部发作区间 内的事件起点时间戳个数（点计数，不是段包络时长）；FAR = FA / false_hours（pooled），同时给病人宏 FAR。
   - 注意：把 refractory 调小会拆开合并事件，使事件起点集合变多（超集），命中只会增或不变，FA 点数也只会增或不变。

2. 文件说明
   - table_fixed_grid.csv：45 个固定配置全量 98 fold 结果。refractory=30 且 θ=0.5（含 argmax_ictal）属固定参照行；其余 θ/refr 网格点若在全部 98 fold 上挑最大值，属于事后扫描点（is_posthoc_best=1 标记），不能当无偏主结果。每行含 B={n_rep} 圆环平移随机检验（若 do_random={do_random}）的随机期望命中与 fold/patient 两尺度上侧 p。
   - table_oof.csv：18 行无偏 OOF 选工作点结果。每折选择只使用同病人其他 fold（k2 != k）的 OOF 测试流记录（物理字典隔离，目标 fold 记录不在选择函数输入中），测试折自身标签完全不参与选择。target_met_on_other_folds 也只由其他 fold 决定，因此“仅 target_met 子集”指标同样无泄漏。
     - fallback=formal_max_sn：与正式 PDNet 预测支 OOF 回退一致（无候选达到 target_far 时退回全体候选选 Sn 最高者，可能推高误报）。
     - fallback=conservative_min_far：无候选达到 target_far 时退回其他折 FAR 最低者（稳健回退对照）。
   - baseline_miss_taxonomy_per_fold.csv：98 折逐折基线结果与漏检分类（互斥且穷尽，HIT + C1 + C2 + C3 = 98）：
     - C1：目标 (onset, end] 内本就有基线 argmax_ictal 阳性窗（窗末端时刻在区间内），但事件首时间戳落在 onset 前导致 miss；子类 C1a 为把 refractory 改 0 后立即命中的折（30 s 跨段合并吞并），C1b 为去合并仍 miss（同一连续阳性 run 从 onset 前直接延续进发作）。硬断言 n(C1a) == hits(argmax,refr=0) - hits(argmax,refr=30)。
     - C2：目标内基线 argmax_ictal 阳性窗为 0，但 sum_ictal_prob = p4+p5+p6 >= 0.5 在目标内有阳性窗（邻类分票/判据差异可解释）。
     - C3：连 sum_ictal_prob >= 0.5 也无阳性窗（概率本身不足），按目标内 max_ictal_prob 峰值区间再细分 C3a [0.3,0.5) / C3b [0.2,0.3) / C3c [0.1,0.2) / C3d <0.1。
     - 另附各折目标窗 11 类 argmax 计数 argmax_c0..c10，可看漏检窗主要被判成哪一类（如类 3 preictal 或类 7 postictal）。
   - oof_chosen_per_fold.csv：每折在 18 个 OOF 方案下各自选中的配置索引与标签（可逐折核查选择只来自其他 fold 的训练期 OOF 表现）。
   - 圆环随机检验说明：全部 job（45 固定 + 18 OOF）的所有 fold 圆环模型在第一次 Monte Carlo 抽样之前，已逐折在 d=0 和 8 个位移下与官方 eval_detection_events 暴力比对通过，且 d=0 时圆环评分与实测命中/FA 完全一致。
"""


def write_outputs_and_publish(out_dir, res, n_rep, do_random, run_meta):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    b = res["base_agg"]

    fixed_rows_csv = []
    for ci, cfg in enumerate(FIXED_CONFIGS):
        rows_ci = res["grid_out"][ci]
        agg = aggregate_det(rows_ci)
        rec = {
            "ci": ci, "config_label": cfg_label(cfg), "decision": cfg["decision"], "theta": cfg["thr"],
            "refractory_s": cfg["refractory"], "is_baseline_formal": int(ci == BASE_CI),
            "is_fixed_05_reference": int(cfg["thr"] == 0.5),
            "sn_fold_micro": agg["sn_fold_micro"], "sn_patient_macro": agg["sn_patient_macro"],
            "hits": agg["hits"], "n_folds": agg["n_folds"],
            "far_pooled": agg["far_pooled"], "far_patient_macro": agg["far_patient_macro"],
            "total_false_events": agg["total_false_events"], "false_hours": agg["total_false_hours"],
            "latency_patient_macro_s": agg["latency_patient_macro"],
            "latency_fold_median_s": agg["latency_fold_median"],
            "pos_window_frac_pct": 100.0 * float(np.mean([r["pos_win_frac"] for r in rows_ci])),
            "sn_gain_vs_base_pp": 100.0 * (agg["sn_fold_micro"] - b["sn_fold_micro"]),
        }
        rf = (res["fixed_rand"][ci]["fold"] if (do_random and res["fixed_rand"][ci]) else None)
        rp = (res["fixed_rand"][ci]["patient"] if (do_random and res["fixed_rand"][ci]) else None)
        rec.update({
            "null_exp_hits_fold": rf["null_expected_hits"] if rf else None,
            "null_sn_micro_fold": rf["null_expected_sn_micro"] if rf else None,
            "p_up_fold": rf["p_upper_better_than_random"] if rf else None,
            "p_up_fold_fmt": rf["p_upper_formatted"] if rf else None,
            "null_exp_hits_pat": rp["null_expected_hits"] if rp else None,
            "p_up_pat": rp["p_upper_better_than_random"] if rp else None,
            "p_up_pat_fmt": rp["p_upper_formatted"] if rp else None,
            "null_mean_far_per_h_fold": rf["null_mean_far_per_h"] if rf else None,
        })
        fixed_rows_csv.append(rec)
    # Mark posthoc best on all 98 folds (micro Sn highest, tie -> lowest pooled FAR) per refractory=30 and overall
    best_all_idx = max(range(len(fixed_rows_csv)), key=lambda i: (fixed_rows_csv[i]["sn_fold_micro"], -fixed_rows_csv[i]["far_pooled"]))
    best_r30_idx = max((i for i, r in enumerate(fixed_rows_csv) if r["refractory_s"] == 30.0),
                       key=lambda i: (fixed_rows_csv[i]["sn_fold_micro"], -fixed_rows_csv[i]["far_pooled"]))
    for r in fixed_rows_csv:
        r["is_posthoc_best_all45"] = int(r["ci"] == fixed_rows_csv[best_all_idx]["ci"])
        r["is_posthoc_best_refr30"] = int(r["ci"] == fixed_rows_csv[best_r30_idx]["ci"])

    oof_rows_csv = []
    for d in res["oof_jobs_data"]:
        a = d["agg"]
        tm = d["agg_tm"]
        s = d["spec"]
        rf = res["oof_rand"][d["id"]]["fold"] if (do_random and res["oof_rand"].get(d["id"])) else None
        rp = res["oof_rand"][d["id"]]["patient"] if (do_random and res["oof_rand"].get(d["id"])) else None
        oof_rows_csv.append({
            "oof_row_id": d["id"], "scheme": s["name"], "target_far_other_folds": s["target_far"],
            "fallback": s["fallback"], "n_candidates": len(s["cands"]),
            "n_target_met_folds": d["n_target_met"], "n_folds": a["n_folds"],
            "sn_fold_micro": a["sn_fold_micro"], "sn_patient_macro": a["sn_patient_macro"],
            "hits": a["hits"], "far_pooled": a["far_pooled"], "far_patient_macro": a["far_patient_macro"],
            "total_false_events": a["total_false_events"], "false_hours": a["total_false_hours"],
            "latency_patient_macro_s": a["latency_patient_macro"],
            "sn_gain_vs_base_pp": 100.0 * (a["sn_fold_micro"] - b["sn_fold_micro"]),
            "tm_subset_n": tm["n_folds"] if tm else 0,
            "tm_subset_sn_micro": tm["sn_fold_micro"] if tm else None,
            "tm_subset_far_pooled": tm["far_pooled"] if tm else None,
            "p_up_fold": rf["p_upper_better_than_random"] if rf else None,
            "p_up_fold_fmt": rf["p_upper_formatted"] if rf else None,
            "p_up_pat": rp["p_upper_better_than_random"] if rp else None,
            "p_up_pat_fmt": rp["p_upper_formatted"] if rp else None,
            "null_exp_hits_fold": rf["null_expected_hits"] if rf else None,
            "top3_chosen": d["top_chosen"],
        })

    tax_csv = []
    arg_cols = [f"argmax_c{c}" for c in range(11)]
    for r in res["tax_rows"]:
        row = {k: v for k, v in r.items() if k != "arg_hist"}
        for c in range(11):
            row[f"argmax_c{c}"] = r["arg_hist"][c]
        tax_csv.append(row)

    oof_log = [row for d in res["oof_jobs_data"] for row in d["log"]]

    def write_csv_strict(path, rows):
        fields = list(rows[0].keys())
        fset = set(fields)
        for idx, r in enumerate(rows):
            assert set(r.keys()) == fset, ("inconsistent row keys in CSV", path.name, idx)
        write_csv(path, fields, rows)
        return path

    files = []
    files.append(write_csv_strict(out_dir / "table_fixed_grid.csv", fixed_rows_csv))
    files.append(write_csv_strict(out_dir / "table_oof.csv", oof_rows_csv))
    files.append(write_csv_strict(out_dir / "baseline_miss_taxonomy_per_fold.csv", tax_csv))
    files.append(write_csv_strict(out_dir / "oof_chosen_per_fold.csv", oof_log))

    # Compact JSON summary (no huge per-fold arrays duplicated)
    summary_out = {
        "created_by": Path(__file__).name, "run_meta": run_meta,
        "n_rep": n_rep, "do_random": do_random,
        "baseline_formal": {k: v for k, v in b.items() if k != "per_patient"},
        "baseline_miss_taxonomy": {
            "n_folds": b["n_folds"], "n_hit": b["hits"], "n_miss": res["n_miss"],
            "miss_by_cat": res["cat_counts"], "miss_by_sub": res["sub_counts"],
            "c1a_identity_hits_refr0_minus_refr30": True,
        },
        "n_circles_pre_mc_verified": res["n_circles_verified"],
        "fixed_grid_best_posthoc_all45": fixed_rows_csv[best_all_idx],
        "fixed_grid_best_posthoc_refr30": fixed_rows_csv[best_r30_idx],
        "fixed_grid_all": fixed_rows_csv,
        "oof_summary_all": oof_rows_csv,
    }
    pj = out_dir / "det_pathA_summary.json"
    atomic_write_json(pj, summary_out); files.append(pj)
    pr = out_dir / "README_DET_PATHA.txt"
    atomic_write_text(pr, make_readme(n_rep, do_random)); files.append(pr)

    zip_path = out_dir / "pdnet_det_pathA_review.zip"
    make_zip(zip_path, files)
    dst = publish_review(zip_path)
    print(f"[zip OK] {zip_path}", flush=True)
    print(f"[review published] {dst}", flush=True)
    return summary_out, fixed_rows_csv, oof_rows_csv, dst


def print_human_summaries(res, n_rep, do_random):
    b = res["base_agg"]
    nf = b["n_folds"]
    print("\n================ 1) 基线正式结果（硬对账通过） ================", flush=True)
    print(f"Detector alone 基线（argmax_ictal, event_gap=2s, refractory=30s）：命中 {b['hits']}/{nf} "
          f"（微 {100*b['sn_fold_micro']:.2f}% / 宏 {100*b['sn_patient_macro']:.2f}%），"
          f"FA={b['total_false_events']} 次 / {b['total_false_hours']:.2f} h，"
          f"FAR pooled={b['far_pooled']:.4f}/h、宏={b['far_patient_macro']:.4f}/h，"
          f"延迟宏均值={b['latency_patient_macro']:.2f}s、折中位={b['latency_fold_median']:.2f}s。", flush=True)

    print("\n================ 2) 基线漏检互斥归因（漏检共 {} 折） ================".format(res["n_miss"]), flush=True)
    rows = []
    label_map = {
        "C1": "C1 目标内已有argmax阳性窗但未命中",
        "C2": "C2 argmax无阳性但sum(p4..6)≥0.5有信号",
        "C3": "C3 sum(p4..6)≥0.5也无信号(概率不足)",
        "C0": "C0 目标区间无测试窗",
    }
    for cat in ("C1", "C2", "C3", "C0"):
        cnt = res["cat_counts"].get(cat, 0)
        if cnt:
            rows.append([label_map[cat], cnt, f"{100*cnt/max(1,res['n_miss']):.1f}%"])
    for sub, cnt in sorted(res["sub_counts"].items()):
        rows.append(["    ↳ " + sub, cnt, f"{100*cnt/max(1,res['n_miss']):.1f}%"])
    print_table("漏检分类（互斥子类合计 = 漏检总数）", ["类别 / 子类", "折数", "占漏检比例"], rows)

    # Per-class argmax histogram over target windows of missed folds vs hit folds
    miss_hist = [0] * 11
    hit_hist = [0] * 11
    for r in res["tax_rows"]:
        if r["cat"] == "HIT":
            for c in range(11):
                hit_hist[c] += r["arg_hist"][c]
        else:
            for c in range(11):
                miss_hist[c] += r["arg_hist"][c]
    cls_names = {0: "0(间期)", 1: "1(pre)", 2: "2(pre)", 3: "3(pre)", 4: "4(ict)", 5: "5(ict)",
                 6: "6(ict)", 7: "7(post)", 8: "8(post)", 9: "9(post)", 10: "10(间期)"}
    hrows = [[cls_names[c], miss_hist[c], f"{100*miss_hist[c]/max(1,sum(miss_hist)):.1f}%",
              hit_hist[c], f"{100*hit_hist[c]/max(1,sum(hit_hist)):.1f}%"] for c in range(11)]
    print_table("目标 (onset,end] 内测试窗 argmax 类别分布（漏检折 vs 命中折）",
                ["argmax 类别", "漏检折窗数", "漏检折内占比", "命中折窗数", "命中折内占比"], hrows)

    print("\n================ 3) 固定参照行对比（非事后挑优） ================", flush=True)
    refs = [ci for ci, c in enumerate(FIXED_CONFIGS) if (c["decision"] == "argmax_ictal") or
            (c["thr"] == 0.5 and c["refractory"] == 30.0)]
    rrows = []
    for ci in refs:
        a = aggregate_det(res["grid_out"][ci])
        rf = res["fixed_rand"][ci]["fold"] if (do_random and res["fixed_rand"][ci]) else None
        rp = res["fixed_rand"][ci]["patient"] if (do_random and res["fixed_rand"][ci]) else None
        rrows.append([cfg_label(FIXED_CONFIGS[ci]), f"{a['hits']}/{nf} ({100*a['sn_fold_micro']:.2f}%)",
                      f"{100*a['sn_patient_macro']:.2f}%", f"{a['far_pooled']:.2f}",
                      (rf["p_upper_formatted"] + "/" + rp["p_upper_formatted"]) if rf else "-",
                      f"{a['latency_patient_macro']:.1f}s"])
    print_table("固定参照配置（θ=0.5 或基线）", ["配置", "Sn微(命中)", "Sn宏", "FAR pooled/h", "随机p(fold/pat)", "延迟宏"], rrows)

    print("\n================ 4) 事后全 98 折网格最优（事后观察性，非无偏主结果） ================".format(), flush=True)
    fixed_aggs = [aggregate_det(res["grid_out"][ci]) for ci in range(len(FIXED_CONFIGS))]
    pos_idx = sorted(range(len(FIXED_CONFIGS)), key=lambda i: (-fixed_aggs[i]["sn_fold_micro"], fixed_aggs[i]["far_pooled"]))
    prows = []
    for i in pos_idx[:10]:
        a = fixed_aggs[i]
        rf = res["fixed_rand"][i]["fold"] if (do_random and res["fixed_rand"][i]) else None
        rp = res["fixed_rand"][i]["patient"] if (do_random and res["fixed_rand"][i]) else None
        prows.append([cfg_label(FIXED_CONFIGS[i]), f"{a['hits']}/{nf} ({100*a['sn_fold_micro']:.2f}%)",
                      f"{100*a['sn_patient_macro']:.2f}%", f"{a['far_pooled']:.2f}",
                      (rf["p_upper_formatted"] + "/" + rp["p_upper_formatted"]) if rf else "-",
                      f"{a['latency_patient_macro']:.1f}s"])
    print_table("Sn 微排名前 10（全部 45 固定配置中事后挑优）", ["配置", "Sn微", "Sn宏", "FAR pooled/h", "随机p(fold/pat)", "延迟宏"], prows)

    # Constrained post-hoc best under FAR caps
    crows = []
    for far_cap in (b["far_pooled"], 5.0, 3.0, 1.0):
        elig = [i for i in range(len(FIXED_CONFIGS)) if fixed_aggs[i]["far_pooled"] <= far_cap]
        if not elig:
            crows.append([f"FAR≤{far_cap:.2f}/h", "无可行配置", "-", "-", "-"])
            continue
        bi = max(elig, key=lambda i: (fixed_aggs[i]["sn_fold_micro"], -fixed_aggs[i]["far_pooled"]))
        a = fixed_aggs[bi]
        crows.append([f"FAR≤{far_cap:.2f}/h", cfg_label(FIXED_CONFIGS[bi]),
                      f"{a['hits']}/{nf} ({100*a['sn_fold_micro']:.2f}%)", f"{a['far_pooled']:.2f}",
                      f"{a['latency_patient_macro']:.1f}s"])
    print_table("给定误报上限下的事后最高 Sn（仍属事后扫描，仅看天花板）",
                ["误报约束", "最优配置", "Sn微", "实际FAR/h", "延迟宏"], crows)

    print("\n================ 5) 无偏 OOF 结果（选择只用同病人其他 fold 的 OOF 流，物理隔离测试折） ================", flush=True)
    orows = []
    for d in res["oof_jobs_data"]:
        a = d["agg"]
        rf = res["oof_rand"][d["id"]]["fold"] if (do_random and res["oof_rand"].get(d["id"])) else None
        rp = res["oof_rand"][d["id"]]["patient"] if (do_random and res["oof_rand"].get(d["id"])) else None
        s = d["spec"]
        orows.append([s["name"].split("(")[0][:14] + f" tFAR={s['target_far']:g}",
                      "formal" if s["fallback"] == "formal_max_sn" else "minFAR",
                      f"{a['hits']}/{nf} ({100*a['sn_fold_micro']:.1f}%)",
                      f"{a['far_pooled']:.2f}", f"{d['n_target_met']}/{nf}",
                      (rf["p_upper_formatted"] + "/" + rp["p_upper_formatted"]) if rf else "-"])
    print_table("18 个无偏 OOF 工作点汇总", ["方案", "回退策略", "Sn微", "FAR pooled/h", "其他折达标折数", "随机p(fold/pat)"], orows)
    print("\nOOF 各方案最常选中的前 3 个工作点（按 target_far=2.0 示例，全部选择只来自其他 fold）：", flush=True)
    for d in res["oof_jobs_data"]:
        s = d["spec"]
        if abs(s["target_far"] - 2.0) < 1e-9:
            print(f"  - {s['name']} [{s['fallback']}]：{d['top_chosen']}", flush=True)


def run_formal(args):
    out_dir = Path(args.out).expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"输出目录已存在且非空，拒绝覆盖：{out_dir}。请换一个全新 --out 路径。")
    run_dir = Path(args.run_dir).expanduser().resolve()
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        raise SystemExit(f"missing formal summary.json at {summary_path}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    per_csv = run_dir / "per_patient_summary.csv"
    if not per_csv.is_file():
        raise SystemExit(f"missing per_patient_summary.csv at {per_csv}")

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

    fold_jsons = sorted((run_dir / "folds").glob("*.json"))
    folds = [json.loads(p.read_text(encoding="utf-8")) for p in fold_jsons]
    for d in folds:
        assert all(k in d for k in ("patient", "heldout", "npz")), "unexpected json in folds/*.json"
    by_pat = {}
    for d in folds:
        by_pat.setdefault(d["patient"], {})[int(d["heldout"])] = d
    assert set(by_pat.keys()) == set(PDNET_PATIENTS), (sorted(by_pat.keys()), len(PDNET_PATIENTS))

    streams = {}
    dom_by_k = {}
    all_seiz_by_p = {}
    fold_keys = []
    for p in PDNET_PATIENTS:
        meta = load_clean_cache_meta(Path(cache_root) / p)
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
            st = load_fold_stream_local(npz_path)
            assert st["onset"] < st["end"], (p, k, st["onset"], st["end"])
            streams[(p, k)] = st
            dom_by_k[(p, k)] = domain_intervals_from_mask(st["times"], np.ones(len(st["times"]), dtype=bool), st["step_sec"])
            fold_keys.append((p, k))
    assert len(fold_keys) == int(summary["systems"]["fixed"]["detector_alone"]["folds"])

    t_all = time.time()
    res = core_analysis(fold_keys, streams, dom_by_k, all_seiz_by_p,
                        n_rep=args.n_rep, seed=args.seed, do_random=not args.skip_random,
                        target_fars=[float(x) for x in args.oof_target_fars.split(",") if x.strip()])
    # Formal hard tie-out BEFORE writing/publishing any result
    verify_formal_tieout(res["base_agg"], summary, per_csv)
    # C1a identity uses ci with argmax refr=0: cross-check hard assertion already inside core_analysis.
    print_human_summaries(res, args.n_rep, not args.skip_random)

    run_meta = {
        "run_dir": str(run_dir), "cache_root": str(cache_root),
        "baseline_params": {"decision": "argmax_ictal", "event_gap": 2.0, "refractory": 30.0, "max_latency_sec": None},
        "module_sha256": PINNED_MODULES, "script_sha256_note": "see stdout sha256sum check",
        "total_elapsed_sec": time.time() - t_all,
    }
    write_outputs_and_publish(out_dir, res, args.n_rep, not args.skip_random, run_meta)
    print(f"DET PATH A OFFLINE DONE ({time.time() - t_all:.1f}s)", flush=True)


def _synth_stream(onset, end, pos_intervals_rel, prob_pos=None, t_lo=-260.0, t_hi=260.0, step=2.0):
    """Build a synthetic PD det probability stream on one continuous segment."""
    n = int(round((t_hi - t_lo) / step))
    times = np.array([t_lo + (i + 1) * step for i in range(n)], dtype=np.float64)  # window end timestamps
    det = np.full((n, 11), 0.03, dtype=np.float64)
    det[:, 0] = 0.9  # interictal class 0 dominant by default
    if prob_pos is not None:
        det = prob_pos.copy()
    else:
        for a, b in pos_intervals_rel:
            m = (times > a) & (times <= b)
            det[m, :] = 0.03
            det[m, 5] = 0.92  # class 5 argmax positive
    seg_raw = np.zeros(n, dtype=np.int64)
    seg = contiguous_segment_ids(times, seg_raw, expected_dt=step)
    return {"times": times, "seg": seg, "seg_raw": seg_raw, "det": det, "onset": float(onset), "end": float(end), "step_sec": step}


def _self_test():
    # 1) MC equivalence with locked run_random_for_models on synthetic models
    rng = np.random.default_rng(77)
    models_syn = []
    for pi, p in enumerate(("chbA", "chbB")):
        for k in range(2):
            dom = [(0.0, 400.0), (420.0, 900.0)]
            target = [(210.0, 280.0)]
            fa = subtract_intervals(dom, target)
            al = [float(x) for x in rng.uniform(0, 900, size=25)]
            fc = build_fold_circle(dom, target, fa, al,
                                   {"kind": "det", "dom": dom, "target": target, "all_ictal": target})
            r = eval_detection_events([{"t": x} for x in al], dom, target, target)
            models_syn.append((p, fc, bool(r["successes"][0]), int(r["false_events"])))
    ref_sc, _chk = run_random_for_models(models_syn, 120, 4242, 4)
    for _p, fc, _mh, _fa in models_syn:
        verify_circle_against_official(fc, [0.0] + list(np.linspace(1.0, fc["L"] - 1.0, 5)))
    our_sc = mc_from_verified_models(models_syn, 120, 4242, 4)
    assert json.dumps(ref_sc, sort_keys=True) == json.dumps(our_sc, sort_keys=True), "MC body differs from locked module"

    # 2) OOF physical isolation invariance: corrupting target fold's cell entries must not change choice
    cell = {}
    for k in range(3):
        for ci in range(len(FIXED_CONFIGS)):
            cell[("chbX", k)] = cell.get(("chbX", k), {})
            cell[("chbX", k)][ci] = {"hit": ((k + ci) % 2 == 0), "fa": (ci * 7 + k) % 13, "fh": 5.0}
    target_key = ("chbX", 0)
    cands = [i for i in range(len(FIXED_CONFIGS)) if FIXED_CONFIGS[i]["refractory"] == 30.0]
    c_before, tm_b, fb_b, _ = select_oof_config(target_key, cands, cell, 2.0, "formal_max_sn")
    import copy
    cell_pert = copy.deepcopy(cell)
    for ci in range(len(FIXED_CONFIGS)):
        cell_pert[target_key][ci] = {"hit": True, "fa": 0, "fh": 999.0}
    c_after, tm_a, fb_a, _ = select_oof_config(target_key, cands, cell_pert, 2.0, "formal_max_sn")
    assert (c_before, tm_b, fb_b) == (c_after, tm_a, fb_a), "OOF selection leaked target fold data!"

    # 3) Five synthetic folds covering HIT, C1a, C1b, C2, C3 exact scenarios
    # Fold 0 (HIT): baseline argmax run starts inside (onset, end]
    st_hit = _synth_stream(0.0, 60.0, [(10.0, 40.0)])
    # Fold 1 (C1a): run A at t in (-10,-4], one negative window end -2, run B at t=2..20 -> refr30 merges (2 - (-4) = 6 < 30), refr0 splits -> hit
    st_c1a = _synth_stream(0.0, 60.0, [(-12.0, -4.0), (0.0, 20.0)])
    # Fold 2 (C1b): continuous positive run from -12 to 30 (no negative gap inside) -> even refr=0 keeps start at -10 < onset
    st_c1b = _synth_stream(0.0, 60.0, [(-12.0, 30.0)])
    # Fold 3 (C2): inside (0,60] class 3 sigmoid=0.45 (argmax class 3), p4=p5=p6=0.20 (sum=0.60 >= 0.5)
    st_c2 = _synth_stream(0.0, 60.0, [])
    m_c2 = (st_c2["times"] > 0.0) & (st_c2["times"] <= 60.0)
    st_c2["det"][m_c2, :] = 0.02
    st_c2["det"][m_c2, 3] = 0.45
    st_c2["det"][m_c2, 4:7] = 0.20
    # Fold 4 (C3): inside target argmax is class 3 (0.30); p4=0.08, p5=0.12, p6=0.07 -> max=0.12 in [0.1,0.2), sum=0.27 < 0.5
    st_c3 = _synth_stream(0.0, 60.0, [])
    m_c3 = (st_c3["times"] > 0.0) & (st_c3["times"] <= 60.0)
    st_c3["det"][m_c3, :] = 0.02
    st_c3["det"][m_c3, 3] = 0.30
    st_c3["det"][m_c3, 4] = 0.08
    st_c3["det"][m_c3, 5] = 0.12
    st_c3["det"][m_c3, 6] = 0.07

    sts = [st_hit, st_c1a, st_c1b, st_c2, st_c3]
    # Patients: give 3 folds per synthetic patient so OOF has >=2 other folds per patient
    fold_keys = [("chbS1", 0), ("chbS1", 1), ("chbS1", 2), ("chbS2", 0), ("chbS2", 1), ("chbS2", 2)]
    s_map = [st_hit, st_c1a, st_c1b, st_hit, st_c1a, st_c2]
    streams = {fk: s_map[i] for i, fk in enumerate(fold_keys)}
    dom_by_k = {fk: domain_intervals_from_mask(streams[fk]["times"], np.ones(len(streams[fk]["times"]), dtype=bool), 2.0) for fk in fold_keys}
    all_seiz_by_p = {"chbS1": [(0.0, 60.0)], "chbS2": [(0.0, 60.0)]}

    # Direct taxonomy assertions on first 5
    expected_cats = ["HIT", "C1", "C1", "C2", "C3"]
    expected_subs = [None,
                     "C1a_30s跨段合并吞并(去合并即可命中)",
                     "C1b_连续阳性段起点本身在onset前",
                     "C2_概率判据(sum≥0.5)有信号但argmax被邻类分票",
                     "C3c_max峰值在[0.1,0.2)"]
    for idx in range(5):
        st = sts[idx]
        dom = domain_intervals_from_mask(st["times"], np.ones(len(st["times"]), dtype=bool), 2.0)
        all_s = [(0.0, 60.0)]
        ev = group_detection_events(st["times"], st["det"], seg_ids=st["seg"], expected_dt=2.0,
                                    event_gap=2.0, refractory=30.0, decision="argmax_ictal", prob_threshold=0.5)
        r = eval_detection_events(ev, dom, [(0.0, 60.0)], all_s, max_latency_sec=None)
        tr = classify_baseline_fold(st, dom, all_s, ev, r)
        assert tr["cat"] == expected_cats[idx], (idx, tr["cat"], tr["sub"])
        if expected_subs[idx] is not None:
            assert tr["sub"] == expected_subs[idx], (idx, tr["sub"])
        if idx == 0:
            assert abs(tr["lat_base"] - 12.0) < 1e-9, tr["lat_base"]
        if idx == 3:
            # C2 fold rescued by sum_ictal_prob at 0.5 (first window end in (0,60] is t=2)
            _, m_sum = official_det_eval(st, dom, all_s, 2.0, 30.0, "sum_ictal_prob", 0.5)
            assert m_sum["hit"] and abs(m_sum["latency"] - 2.0) < 1e-9, m_sum

    # 3b) Formal tie-out function positive & negative tests on synthetic mini reference
    import tempfile
    mini_recs = [
        {"p": "chbA", "k": 0, "hit": True, "latency": 4.0, "fa": 2, "fh": 10.0},
        {"p": "chbA", "k": 1, "hit": False, "latency": float("nan"), "fa": 3, "fh": 10.0},
        {"p": "chbB", "k": 0, "hit": True, "latency": 8.0, "fa": 1, "fh": 20.0},
    ]
    ma = aggregate_det(mini_recs)
    mini_summary = {"systems": {"fixed": {"detector_alone": {
        "sn_patient_macro": ma["sn_patient_macro"], "sn_fold_micro": ma["sn_fold_micro"],
        "far_patient_macro": ma["far_patient_macro"], "far_pooled_fold_domains": ma["far_pooled"],
        "latency_patient_macro": ma["latency_patient_macro"],
        "total_false_monitoring_hours": ma["total_false_hours"],
        "total_false_events": ma["total_false_events"],
        "folds": ma["n_folds"], "patients": ma["n_patients"],
    }}}}
    with tempfile.TemporaryDirectory() as tdm:
        cp = Path(tdm) / "per_patient_summary.csv"
        crows = []
        for p, pr in ma["per_patient"].items():
            crows.append({"patient": p, "threshold_mode": "fixed", "folds": pr["n"],
                          "detector_alone_sn": pr["sn"], "detector_alone_far": pr["far"],
                          "detector_alone_aux": pr["latency"]})
        write_csv(cp, list(crows[0].keys()), crows)
        verify_formal_tieout(ma, mini_summary, cp)
        bad_s = json.loads(json.dumps(mini_summary))
        bad_s["systems"]["fixed"]["detector_alone"]["total_false_events"] += 1
        raised = False
        try:
            verify_formal_tieout(ma, bad_s, cp)
        except AssertionError:
            raised = True
        assert raised, "tie-out failed to catch a corrupted FA count"

    with isolated_review_env():
        res = core_analysis(fold_keys, streams, dom_by_k, all_seiz_by_p,
                            n_rep=80, seed=555, do_random=True, target_fars=[1.0, 5.0])
        assert res["n_circles_verified"] == (45 + len(res["oof_jobs_data"])) * len(fold_keys), res["n_circles_verified"]
        # Test CSV/JSON/zip writing into isolated temp out dir (skip publish_review copy check outside temp by setting FIX_REVIEW_DIR via isolated env)
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            out_tmp = Path(td) / "out_syn"
            out_tmp.mkdir()
            summary_out, frows, orows, dst = write_outputs_and_publish(
                out_tmp, res, 80, True, {"synthetic_self_test": True})
            assert zipfile_is_valid(dst)
            import zipfile as _zf
            with _zf.ZipFile(dst) as z:
                tax_lines = z.read("baseline_miss_taxonomy_per_fold.csv").decode("utf-8-sig").splitlines()
                hdr = tax_lines[0].split(",")
                assert "hit_if_refr0" in hdr and "first_target_pos_ev_t_rel_onset" in hdr, hdr
                assert all(len(ln.split(",")) == len(hdr) for ln in tax_lines[1:]), "ragged taxonomy CSV"
        print("SELF-TEST 4 synthetic e2e + MC equivalence + OOF isolation PASSED", flush=True)


def zipfile_is_valid(zp):
    import zipfile
    with zipfile.ZipFile(zp) as zf:
        return zf.testzip() is None and len(zf.namelist()) >= 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p05_pdnet" / "main_classbal_eq9"))
    ap.add_argument("--cache-root", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "pdnet"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p05_pdnet" / "det_pathA_offline_20261230"))
    ap.add_argument("--n-rep", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261230)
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
