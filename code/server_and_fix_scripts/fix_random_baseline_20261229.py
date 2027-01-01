#!/usr/bin/env python
"""P0-6 random-predictor significance test by circular time-shift randomization.

Replaces the invalid Poisson formula p=1-exp(-lambda*T) on post-refractory event rates.
Null hypothesis model:
  Each connected test domain segment is a circle of length L seconds. The model's actual
  postprocessed alert/event timestamps (after identical k-of-n, merging and refractory) are
  rotated together by a random shift d ~ Uniform[0, L). This preserves the EXACT number of
  alerts, their circular relative spacings/clustering, and every postprocessing property.
  Shifted alerts are then scored against FIXED target intervals and FIXED false-domain
  intervals using the SAME point-alert rules as observed data, with fixed FA-hour denominators.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from fix_common_20261229 import (
    atomic_write_json, write_csv, make_zip, merge_intervals, interval_hours,
    subtract_intervals, intersect_intervals,
)


def _score_segment_vectorized(alerts_rel, seg_spec, d_vec):
    """Score alerts rotated by each d in d_vec; return (K_hits, FA_count) arrays shape (len(d_vec),).

    seg_spec keys:
      L: segment circle length in seconds (>0)
      task_type: 'prediction' (target half-open [a,b), lead onset-t) or 'detection' (closed [a,b])
      target_a, target_b, target_onset: arrays of length n_targets (disjoint success windows)
      fa_a, fa_b: arrays of length n_fa_intervals (false-alarm domain intervals inside [0,L))
    All shifted alerts lie in [0, L) by construction; fa_domain subset of [0,L), so FA-hour
    denominator (precomputed from fa_a,fa_b) is EXACT and INVARIANT under every rotation.
    """
    a = np.asarray(alerts_rel, dtype=np.float64)
    d = np.asarray(d_vec, dtype=np.float64)
    L = float(seg_spec["L"])
    n_rep = len(d)
    n_t = len(seg_spec["target_a"])
    hits = np.zeros((n_rep, n_t), dtype=np.int32)
    if len(a) and n_t:
        sh = (a[None, :] + d[:, None]) % L  # (R, m)
        ta = seg_spec["target_a"]
        tb = seg_spec["target_b"]
        for j in range(n_t):
            if seg_spec["task_type"] == "prediction":
                in_t = (sh >= ta[j] - 1e-6) & (sh < tb[j] - 1e-6)
            else:
                in_t = (sh >= ta[j] - 1e-6) & (sh <= tb[j] + 1e-6)
            hits[:, j] = in_t.any(axis=1)
    k_hits = hits.sum(axis=1)
    fa = np.zeros(n_rep, dtype=np.int64)
    if len(a) and len(seg_spec["fa_a"]):
        sh = (a[None, :] + d[:, None]) % L
        fa_merged = merge_intervals(list(zip(seg_spec["fa_a"].tolist(), seg_spec["fa_b"].tolist())))
        fa_st = np.asarray([x[0] for x in fa_merged], dtype=np.float64)
        fa_en = np.asarray([x[1] for x in fa_merged], dtype=np.float64)
        flat = sh.ravel()
        pos = np.searchsorted(fa_st, flat, side="right") - 1
        pc = np.clip(pos, 0, len(fa_st) - 1)
        in_fa = ((pos >= 0) & (flat >= fa_st[pc] - 1e-6) & (flat <= fa_en[pc] + 1e-6)).reshape(sh.shape)
        fa = in_fa.sum(axis=1).astype(np.int64)
    return k_hits, fa


def _score_segment_reference_loop(alerts_rel, seg_spec, d_value):
    """Brute reference scorer used in self-tests to verify vectorized implementation."""
    L = float(seg_spec["L"])
    sh = sorted(((float(x) + d_value) % L) for x in alerts_rel)
    k = 0
    for a, b in zip(seg_spec["target_a"], seg_spec["target_b"]):
        if seg_spec["task_type"] == "prediction":
            ok = any((a - 1e-6) <= x < (b - 1e-6) for x in sh)
        else:
            ok = any((a - 1e-6) <= x <= (b + 1e-6) for x in sh)
        k += int(ok)
    fa = 0
    for x in sh:
        if any((fa0 - 1e-6) <= x <= (fa1 + 1e-6) for fa0, fa1 in zip(seg_spec["fa_a"], seg_spec["fa_b"])):
            fa += 1
    return k, fa


def segment_fa_hours(seg_spec):
    # Interval lengths in seconds / 3600
    intervals = sorted(zip(seg_spec["fa_a"], seg_spec["fa_b"]))
    tot = sum(max(0.0, b - a) for a, b in merge_intervals(intervals))
    return tot / 3600.0


def make_segment_spec(task_type, L, target_intervals_rel, target_onsets_rel, fa_intervals_rel):
    ta, tb, to = [], [], []
    for (a, b), ons in zip(target_intervals_rel, target_onsets_rel):
        a, b = max(0.0, float(a)), min(float(L), float(b))
        if b > a + 1e-6:
            ta.append(a)
            tb.append(b)
            to.append(float(ons))
    fa_a, fa_b = [], []
    for a, b in fa_intervals_rel:
        a, b = max(0.0, float(a)), min(float(L), float(b))
        if b > a + 1e-6:
            fa_a.append(a)
            fa_b.append(b)
    return {"task_type": task_type, "L": float(L), "target_a": np.asarray(ta, dtype=np.float64),
            "target_b": np.asarray(tb, dtype=np.float64), "target_onset": np.asarray(to, dtype=np.float64),
            "fa_a": np.asarray(fa_a, dtype=np.float64), "fa_b": np.asarray(fa_b, dtype=np.float64)}


def run_randomization(segments, task_type, n_rep=2000, seed=20261229, shift_scope="fold",
                      far_match_rel=0.25, far_match_abs=0.1, chunk_size=None):
    """segments: list of (seg_spec, alerts_rel_array, patient_name, fold_key)."""
    if not segments:
        raise ValueError("empty segment list")
    rng = np.random.default_rng(int(seed))
    n_s = len(segments)
    # Draw fractional shifts U in [0,1) per segment per replicate (fold scope), or one per patient (patient scope).
    U = np.empty((int(n_rep), n_s), dtype=np.float64)
    if shift_scope == "fold":
        U = rng.random(size=(int(n_rep), n_s))
    elif shift_scope == "patient":
        pats = sorted({s[2] for s in segments})
        p_u = rng.random(size=(int(n_rep), len(pats)))
        pmap = {p: i for i, p in enumerate(pats)}
        for si, s in enumerate(segments):
            U[:, si] = p_u[:, pmap[s[2]]]
    else:
        raise ValueError(f"unknown shift_scope {shift_scope}")

    obs_k_total = 0
    obs_fa_total = 0
    fa_hours_total = 0.0
    patient_obs = {}
    null_k = np.zeros(int(n_rep), dtype=np.int64)
    null_fa = np.zeros(int(n_rep), dtype=np.int64)

    # Observed d=0 for all segments, and null in chunks
    for si, (spec, alerts, patient, fkey) in enumerate(segments):
        ok, ofa = _score_segment_vectorized(alerts, spec, np.array([0.0]))
        obs_k_total += int(ok[0])
        obs_fa_total += int(ofa[0])
        fa_hours_total += segment_fa_hours(spec)
        pr = patient_obs.setdefault(patient, {"obs_k": 0, "obs_fa": 0, "fa_hours": 0.0, "n_target": 0})
        pr["obs_k"] += int(ok[0])
        pr["obs_fa"] += int(ofa[0])
        pr["fa_hours"] += segment_fa_hours(spec)
        pr["n_target"] += int(len(spec["target_a"]))

    chunk_size = int(n_rep) if chunk_size is None else max(1, int(chunk_size))
    for b0 in range(0, int(n_rep), chunk_size):
        b1 = min(int(n_rep), b0 + int(chunk_size))
        dk = np.zeros(b1 - b0, dtype=np.int64)
        dfa = np.zeros(b1 - b0, dtype=np.int64)
        for si, (spec, alerts, _, _) in enumerate(segments):
            dvec = U[b0:b1, si] * float(spec["L"])
            kk, ff = _score_segment_vectorized(alerts, spec, dvec)
            dk += kk
            dfa += ff
        null_k[b0:b1] = dk
        null_fa[b0:b1] = dfa

    ge = int(np.sum(null_k >= obs_k_total))
    le = int(np.sum(null_k <= obs_k_total))
    p_upper = (1.0 + ge) / (int(n_rep) + 1.0)
    p_lower = (1.0 + le) / (int(n_rep) + 1.0)
    p_min = 1.0 / (int(n_rep) + 1.0)

    far_obs = obs_fa_total / fa_hours_total if fa_hours_total > 0 else float("nan")
    far_null = null_fa / fa_hours_total if fa_hours_total > 0 else np.full(int(n_rep), np.nan)
    match_band = np.maximum(float(far_match_abs), float(far_match_rel) * max(0.0, far_obs)) if math.isfinite(far_obs) else float("nan")
    if math.isfinite(match_band):
        msel = np.abs(far_null - far_obs) <= match_band + 1e-12
    else:
        msel = np.zeros(int(n_rep), dtype=bool)
    n_match = int(msel.sum())
    if n_match >= 50:
        ge_m = int(np.sum(null_k[msel] >= obs_k_total))
        p_upper_matched = (1.0 + ge_m) / (n_match + 1.0)
    else:
        p_upper_matched = None

    # Patient-level cluster summary (descriptive; global p above uses all segments jointly)
    patient_rows = []
    for p, r in sorted(patient_obs.items()):
        patient_rows.append({
            "patient": p, "n_target": r["n_target"], "obs_hits": r["obs_k"],
            "obs_sn": r["obs_k"] / max(1, r["n_target"]), "obs_fa": r["obs_fa"],
            "fa_hours": r["fa_hours"], "obs_far": r["obs_fa"] / r["fa_hours"] if r["fa_hours"] > 0 else float("nan"),
        })

    verdict = "significantly_above_null_p_lt_0.05" if p_upper < 0.05 and obs_k_total > float(np.mean(null_k)) else (
        "significantly_below_null_p_lt_0.05" if p_lower < 0.05 and obs_k_total < float(np.mean(null_k)) else "not_significant_at_0.05")
    result = {
        "task_type": task_type, "shift_scope": shift_scope, "null_model": "circular_rotation_of_postprocessed_alert_stream_within_each_segment",
        "n_segments": n_s, "n_replicates": int(n_rep), "seed": int(seed),
        "observed_success": int(obs_k_total), "observed_sensitivity": obs_k_total / max(1, sum(len(s[0]["target_a"]) for s in segments)),
        "n_targets": int(sum(len(s[0]["target_a"]) for s in segments)),
        "null_expected_success": float(np.mean(null_k)),
        "null_success_quantiles_2.5_50_97.5": [float(np.percentile(null_k, q)) for q in (2.5, 50, 97.5)],
        "null_sd_success": float(np.std(null_k, ddof=1)) if n_rep > 1 else None,
        "p_upper_one_sided_better_than_random": p_upper,
        "p_lower_one_sided_worse_than_random": p_lower,
        "p_min_resolution_plus_one": p_min,
        "p_display_upper": ("<=" + f"{p_min:.4g}") if ge == 0 else f"{p_upper:.6g}",
        "observed_false_events": int(obs_fa_total), "observed_far_per_hour": far_obs,
        "fa_domain_hours_fixed_for_all_replicates": float(fa_hours_total),
        "null_mean_far_per_hour": float(np.nanmean(far_null)) if fa_hours_total > 0 else float("nan"),
        "null_far_quantiles_2.5_50_97.5_per_h": [float(np.nanpercentile(far_null, q)) for q in (2.5, 50, 97.5)] if fa_hours_total > 0 else [],
        "matched_far_rule": f"abs(FAR_null-FAR_obs) <= max({far_match_abs}/h, {far_match_rel}*FAR_obs)",
        "matched_far_replicates_count": n_match,
        "p_upper_matched_far_subset": p_upper_matched,
        "matched_far_note": "None when fewer than 50 matching null replicates (reported explicitly, never cherry-picked)",
        "verdict_diagnostic": verdict,
        "independence_caveat": "Shifts are independent across segments for fold scope; LOSO fold models can still share training seizures, so p values measure alert-timing alignment against time-shift null, not clinical trial significance.",
        "patient_rows": patient_rows,
    }
    return result, null_k, null_fa


def save_bundle(out_dir, tag, segments_raw):
    """Write standardized compact bundle (only alert timestamps & interval bounds).

    segments_raw: list of dicts {patient, fold_key, task_type, L, alerts_rel,
                                 target_intervals_rel, target_onsets_rel, fa_intervals_rel}
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_segs = []
    ptr = [0]
    arrs = []
    for s in segments_raw:
        a = np.asarray(s["alerts_rel"], dtype=np.float64)
        arrs.append(a)
        ptr.append(ptr[-1] + len(a))
        meta_segs.append({k: s[k] for k in ("patient", "fold_key", "task_type", "L",
                                           "target_intervals_rel", "target_onsets_rel", "fa_intervals_rel")})
    all_a = np.concatenate(arrs) if arrs else np.empty(0, dtype=np.float64)
    from fix_common_20261229 import atomic_save_npz
    atomic_save_npz(out_dir / f"{tag}.npz", alert_t_rel=all_a, seg_ptr=np.asarray(ptr, dtype=np.int64))
    atomic_write_json(out_dir / f"{tag}.json", {"tag": tag, "segments": meta_segs})


def load_bundle(path_json):
    import numpy as np
    p = Path(path_json)
    meta = json.loads(p.read_text(encoding="utf-8"))
    z = np.load(p.with_suffix(".npz"))
    a = z["alert_t_rel"]
    ptr = z["seg_ptr"]
    segs = []
    for i, m in enumerate(meta["segments"]):
        spec = make_segment_spec(m["task_type"], m["L"], m["target_intervals_rel"], m["target_onsets_rel"], m["fa_intervals_rel"])
        segs.append((spec, a[ptr[i]:ptr[i + 1]], m["patient"], m["fold_key"]))
    return meta["tag"], segs



def make_segments_from_pdnet_run(run_dir, cache_root, pred_threshold=0.5, k=9, n=15,
                                 sop_ref_threshold=0.5, fallback_sop=1800.0,
                                 event_gap=None, refractory=30.0):
    """Build bundle segment dicts for prediction and detection from fix_pdnet_paper outputs."""
    from fix_common_20261229 import (
        load_clean_cache_meta, kofn_alert_events, group_detection_events,
        domain_intervals_from_mask, subtract_intervals, contiguous_segment_ids,
    )
    run_dir, cache_root = Path(run_dir), Path(cache_root)
    fjs = sorted((run_dir / "folds").glob("*.json"))
    if not fjs:
        raise SystemExit(f"no fold json in {run_dir / 'folds'}")
    by_p = {}
    for f in fjs:
        d = json.loads(f.read_text(encoding="utf-8"))
        by_p.setdefault(d["patient"], []).append(d)
    pred_out, det_out = [], []
    for p, flist in sorted(by_p.items()):
        meta = load_clean_cache_meta(cache_root / p)
        all_seiz = meta["all_global_seizures_abs"]
        flist.sort(key=lambda d: int(d["heldout"]))
        st = {}
        for d in flist:
            z = np.load(d["npz"])
            t = z["times"].astype(np.float64)
            step = float(z["step_sec"])
            seg = contiguous_segment_ids(t, z["seg_id"], expected_dt=step)
            st[int(d["heldout"])] = {
                "t": t, "seg": seg, "pred": z["pred"].astype(np.float64),
                "det": z["det"].astype(np.float64), "onset": float(z["onset"]),
                "end": float(z["end"]), "step": step,
            }
        # OOF SOP from other folds' OOF streams at fixed ref threshold
        ref_t = {}
        for k_id, s0 in st.items():
            ev = kofn_alert_events(s0["t"], s0["pred"], k, n, sop_ref_threshold, 0.0,
                                   seg_ids=s0["seg"], expected_dt=s0["step"])
            ref_t[k_id] = [e["t"] for e in ev]
        sops = {}
        for k_id, s0 in st.items():
            leads = []
            for k2, s2 in st.items():
                if k2 == k_id:
                    continue
                g0 = s2["onset"]
                cand = [x for x in ref_t[k2] if g0 - 3600.0 <= x < g0]
                if cand:
                    leads.append(g0 - min(cand))
            sops[k_id] = min(3600.0, max(0.0, float(np.mean(leads)) if leads else fallback_sop))

        def add_bundle_segs(target_list, target_kind, fa_dom, dom_iv, alerts_t, fold_tag):
            # Each connected domain interval is a segment circle of length L
            dom_s = merge_intervals(dom_iv)
            fa_s = merge_intervals(fa_dom)
            targets_s = sorted(target_list, key=lambda x: x[0])
            alerts = np.asarray(alerts_t, dtype=np.float64)
            fp = 0
            for A, B in dom_s:
                L = float(B - A)
                if L < 1.0:
                    continue
                ta_r, tb_r, to_r = [], [], []
                for ta, tb, ton in targets_s:
                    if tb <= A or ta >= B:
                        continue
                    lo, hi = max(ta, A), min(tb, B)
                    if hi > lo + 1e-6:
                        ta_r.append(lo - A); tb_r.append(hi - A); to_r.append(ton - A)
                fa_r = []
                while fp < len(fa_s) and fa_s[fp][1] <= A:
                    fp += 1
                q = fp
                while q < len(fa_s) and fa_s[q][0] < B:
                    lo, hi = max(A, fa_s[q][0]), min(B, fa_s[q][1])
                    if hi > lo:
                        fa_r.append((lo - A, hi - A))
                    q += 1
                fp = q
                sel = (alerts >= A - 1e-6) & (alerts <= B + 1e-6)
                ar = alerts[sel] - A
                pred_out_target = {
                    "patient": p, "fold_key": fold_tag, "task_type": target_kind, "L": L,
                    "alerts_rel": ar, "target_intervals_rel": list(zip(ta_r, tb_r)),
                    "target_onsets_rel": to_r, "fa_intervals_rel": fa_r,
                }
                if target_kind == "prediction":
                    pred_out.append(pred_out_target)
                else:
                    det_out.append(pred_out_target)

        for k_id, s0 in st.items():
            t, seg, ps, ds, step = s0["t"], s0["seg"], s0["pred"], s0["det"], s0["step"]
            dom_iv = domain_intervals_from_mask(t, np.ones(len(t), dtype=bool), step)
            all_ic = all_seiz
            ev_p = kofn_alert_events(t, ps, k, n, pred_threshold, 0.0, seg_ids=seg, expected_dt=step)
            target = [(s0["onset"] - sops[k_id], s0["onset"])]
            fa_dom_p = subtract_intervals(dom_iv, merge_intervals(target + all_ic))
            add_bundle_segs([(target[0][0], target[0][1], s0["onset"])], "prediction", fa_dom_p, dom_iv,
                            [e["t"] for e in ev_p], f"k{k_id:03d}")
            eg = float(step if event_gap is None else max(step, event_gap))
            ev_d = group_detection_events(t, ds, seg_ids=seg, expected_dt=step, event_gap=eg,
                                          refractory=refractory, decision="argmax_ictal")
            fa_dom_d = subtract_intervals(dom_iv, all_ic)
            add_bundle_segs([(s0["onset"], s0["end"], s0["onset"])], "detection", fa_dom_d, dom_iv,
                            [e["t"] for e in ev_d], f"k{k_id:03d}")
    return {"newpdnet_pred_fixed": pred_out, "newpdnet_det_clean": det_out}


def self_test():
    rng = np.random.default_rng(123)
    # 1) Vectorized scorer equals brute reference loop across random shifts
    spec = make_segment_spec("prediction", 1000.0, [(100, 200), (500, 600)], [210, 610], [(200, 500), (600, 900)])
    alerts = np.array([50.0, 120.0, 130.0, 530.0, 850.0, 950.0])
    for d in np.linspace(0, 1000, 37, endpoint=False):
        kv, fv = _score_segment_vectorized(alerts, spec, np.array([d]))
        kr, fr = _score_segment_reference_loop(alerts, spec, d)
        assert int(kv[0]) == kr and int(fv[0]) == fr, (d, kv, kr, fv, fr)
    # Hours denominator exactness: fa intervals [200,500)+[600,900] =600 s =1/6 h
    assert abs(segment_fa_hours(spec) - (600.0 / 3600.0)) < 1e-12

    # 2) Directional tests: strong alignment gives small p_upper; random placement non-small; inverted gives small p_lower
    segs_strong = []
    for i in range(60):
        L = 2000.0
        # 2 targets per fold segment; alerts concentrated inside targets -> observed K high, random shifts rarely align both
        ta = [(200.0, 400.0), (1200.0, 1400.0)]
        fa_iv = [(400.0, 1200.0), (1400.0, 1900.0)]
        sp = make_segment_spec("prediction", L, ta, [410.0, 1410.0], fa_iv)
        al = np.array([210.0, 300.0, 1210.0, 1300.0])
        segs_strong.append((sp, al, f"p{i%10:02d}", f"k{i}"))
    r_strong, _, _ = run_randomization(segs_strong, "prediction", n_rep=400, seed=7)
    assert r_strong["p_upper_one_sided_better_than_random"] < 0.05, r_strong
    assert r_strong["p_upper_one_sided_better_than_random"] >= r_strong["p_min_resolution_plus_one"] - 1e-15

    segs_rand = []
    for i in range(60):
        sp = make_segment_spec("prediction", 2000.0, [(200.0, 400.0), (1200.0, 1400.0)], [410.0, 1410.0], [(400.0, 1200.0), (1400.0, 1900.0)])
        al = np.sort(rng.uniform(0, 2000, size=4))
        segs_rand.append((sp, al, f"p{i%10:02d}", f"k{i}"))
    r_rand, _, _ = run_randomization(segs_rand, "prediction", n_rep=400, seed=11)
    assert r_rand["p_upper_one_sided_better_than_random"] > 0.05, r_rand["p_upper_one_sided_better_than_random"]

    segs_bad = []
    for i in range(60):
        sp = make_segment_spec("prediction", 2000.0, [(200.0, 400.0), (1200.0, 1400.0)], [410.0, 1410.0], [(400.0, 1200.0), (1400.0, 1900.0)])
        al = np.array([600.0, 800.0, 1500.0, 1700.0])  # all outside target windows
        segs_bad.append((sp, al, f"p{i%10:02d}", f"k{i}"))
    r_bad, _, _ = run_randomization(segs_bad, "prediction", n_rep=400, seed=19)
    assert r_bad["p_upper_one_sided_better_than_random"] > 0.9 and r_bad["p_lower_one_sided_worse_than_random"] < 0.05, r_bad

    # 3) Bundle save/load roundtrip and end-to-end run
    import tempfile, shutil
    td = Path(tempfile.mkdtemp(prefix="rand_selftest_"))
    try:
        raw = [{"patient": s[2], "fold_key": s[3], "task_type": "prediction", "L": s[0]["L"],
                "alerts_rel": s[1], "target_intervals_rel": [(200.0, 400.0), (1200.0, 1400.0)],
                "target_onsets_rel": [410.0, 1410.0], "fa_intervals_rel": [(400.0, 1200.0), (1400.0, 1900.0)]}
               for s in segs_strong[:10]]
        save_bundle(td, "demo", raw)
        tag, loaded = load_bundle(td / "demo.json")
        assert tag == "demo" and len(loaded) == 10
        rr, _, _ = run_randomization(loaded, "prediction", n_rep=100, seed=1)
        assert rr["n_replicates"] == 100
    finally:
        shutil.rmtree(td, ignore_errors=True)
    # Test direct export from a new PDNet run directory layout (synthetic 3 folds, 1 patient)
    import tempfile, shutil
    td2 = Path(tempfile.mkdtemp(prefix="rand_newpd_test_"))
    try:
        run_d, cache_d = td2 / "run", td2 / "cache"
        (run_d / "folds").mkdir(parents=True)
        (cache_d / "chb98").mkdir(parents=True)
        from fix_common_20261229 import atomic_save_npz, atomic_write_json
        all_seiz = [(1000.0, 1030.0), (5000.0, 5030.0), (9000.0, 9030.0)]
        atomic_write_json(cache_d / "chb98" / "meta.json", {
            "unit": "uV", "storage_dtype": "float16", "patient": "chb98", "files": [],
            "all_global_seizures_abs": all_seiz})
        for k in range(3):
            t = np.arange(2.0, 12000.0, 2.0)
            pred = np.full(len(t), 0.05)
            ps0, pe0 = all_seiz[k][0] - 1000.0, all_seiz[k][0] - 100.0
            pred[(t >= ps0) & (t < pe0)] = 0.9
            det = np.zeros((len(t), 11)); det[:, 0] = 1.0
            ic = (t >= all_seiz[k][0] + 4.0) & (t <= all_seiz[k][0] + 30.0)
            det[ic] = 0.0; det[ic, 5] = 1.0
            npz_p = run_d / "folds" / f"chb98_k{k:03d}_probs.npz"
            atomic_save_npz(npz_p, pred=pred, det=det, times=t, seg_id=np.zeros(len(t), dtype=np.int64),
                            onset=np.float64(all_seiz[k][0]), end=np.float64(all_seiz[k][1]), step_sec=np.float64(2.0))
            atomic_write_json(run_d / "folds" / f"chb98_k{k:03d}.json", {"patient": "chb98", "heldout": k, "npz": str(npz_p)})
        bd = make_segments_from_pdnet_run(run_d, cache_d, pred_threshold=0.5, k=3, n=5, event_gap=2.0)
        assert bd["newpdnet_pred_fixed"] and bd["newpdnet_det_clean"]
        bdir2 = td2 / "b"
        for tag, arr in bd.items():
            save_bundle(bdir2, tag, arr)
            _, loaded = load_bundle(bdir2 / f"{tag}.json")
            r1, _, _ = run_randomization(loaded, loaded[0][0]["task_type"], n_rep=60, seed=3)
            assert 0.0 < r1["p_upper_one_sided_better_than_random"] <= 1.0
    finally:
        shutil.rmtree(td2, ignore_errors=True)
    print("RANDOM BASELINE SELF-TEST PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", default="", help="directory with bundle .json/.npz files from fix_offline_metrics_20261229.py")
    ap.add_argument("--pdnet-run-dir", default="", help="optional fix_pdnet_paper run dir to export bundles from directly")
    ap.add_argument("--pdnet-cache-root", default="", help="cache root for --pdnet-run-dir (default: cache_root sibling path passed explicitly)")
    ap.add_argument("--tag-filter", default="", help="comma separated substrings; only matching bundle tags run")
    ap.add_argument("--task", default="", help="only run bundles whose task_type matches this (empty = all)")
    ap.add_argument("--n-rep", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--out", default="", help="output directory for random baseline results (new directory)")
    ap.add_argument("--review-dir", default="")
    ap.add_argument("--review-copy-name", default="", help="optional extra zip filename in shared review folder to avoid overwriting previous random runs")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.input_dir and not args.pdnet_run_dir:
        raise SystemExit("provide --input-dir or --pdnet-run-dir (or --self-test)")
    base_for_out = args.input_dir or args.pdnet_run_dir
    out_dir = Path(args.out) if args.out else (Path(base_for_out).parent / (Path(base_for_out).name + "_random_test"))
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.pdnet_run_dir:
        if not args.pdnet_cache_root:
            raise SystemExit("--pdnet-run-dir also requires --pdnet-cache-root")
        bdir_new = out_dir / "generated_bundles"
        generated = make_segments_from_pdnet_run(args.pdnet_run_dir, args.pdnet_cache_root)
        for tag, arr in generated.items():
            save_bundle(bdir_new, tag, arr)
        bfiles = [bdir_new / f"{tag}.json" for tag in sorted(generated.keys())]
    else:
        in_dir = Path(args.input_dir)
        bfiles = sorted(in_dir.glob("*.json"))
        bfiles = [p for p in bfiles if p.with_suffix(".npz").exists()]
    tsubs = [x.strip() for x in args.tag_filter.split(",") if x.strip()]
    if tsubs:
        bfiles = [p for p in bfiles if any(sub in p.stem for sub in tsubs)]
    if not bfiles:
        raise SystemExit("no matching bundle .json/.npz pairs found")
    all_results = []
    patient_rows = []
    npz_store = {}
    for bf in bfiles:
        tag, segs = load_bundle(bf)
        if args.task and all(s[0]["task_type"] != args.task for s in segs):
            continue
        ttype = segs[0][0]["task_type"]
        for scope in ("fold", "patient"):
            res, nk, _ = run_randomization(segs, ttype, n_rep=args.n_rep, seed=args.seed + (0 if scope == "fold" else 100000),
                                          shift_scope=scope)
            res["bundle_tag"] = tag
            all_results.append(res)
            key_npz = f"{tag}_{scope}_null_k".replace("/", "_")[:120]
            npz_store[key_npz] = nk
            for pr in res["patient_rows"]:
                patient_rows.append({"bundle_tag": tag, "shift_scope": scope, **pr})
            print(f"[random] {tag} scope={scope}: obs={res['observed_success']}/{res['n_targets']} "
                  f"null_mean={res['null_expected_success']:.2f} p_upper={res['p_display_upper']} "
                  f"p_lower={res['p_lower_one_sided_worse_than_random']:.4g} "
                  f"obs_FAR={res['observed_far_per_hour']:.4f}/h null_FAR_mean={res['null_mean_far_per_hour']:.4f}/h "
                  f"matchedFAR_n={res['matched_far_replicates_count']} matched_p={res['p_upper_matched_far_subset']}", flush=True)
    atomic_write_json(out_dir / "random_baseline_summary.json",
                      {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "results": all_results})
    fields = sorted({k for r in all_results for k in r.keys() if k != "patient_rows"})
    write_csv(out_dir / "random_baseline_summary.csv", fields, [{k: v for k, v in r.items() if k != "patient_rows"} for r in all_results])
    write_csv(out_dir / "random_baseline_per_patient.csv", list(patient_rows[0].keys()) if patient_rows else ["bundle_tag"], patient_rows)
    from fix_common_20261229 import atomic_save_npz, atomic_write_text
    atomic_save_npz(out_dir / "null_distributions.npz", **npz_store)
    md = ["# 循环时间平移随机基线检验（同一后处理报警流、固定 false 分母）", ""]
    for r in all_results:
        md.append(f"- `{r['bundle_tag']}` scope={r['shift_scope']}: 观测 {r['observed_success']}/{r['n_targets']}，随机期望 {r['null_expected_success']:.2f}，"
                  f"单侧优于随机 p={r['p_display_upper']}（最小分辨率 {r['p_min_resolution_plus_one']:.4g}），"
                  f"劣于随机单侧 p={r['p_lower_one_sided_worse_than_random']:.4g}；观测 FAR={r['observed_far_per_hour']:.4f}/h、零分布均值 FAR={r['null_mean_far_per_hour']:.4f}/h；"
                  f"匹配 FAR 子集 n={r['matched_far_replicates_count']} 时 p={r['p_upper_matched_far_subset']}")
    atomic_write_text(out_dir / "random_baseline_summary.md", "\n".join(md) + "\n")
    make_zip(out_dir / "random_baseline_review.zip",
             [out_dir / "random_baseline_summary.json", out_dir / "random_baseline_summary.md",
              out_dir / "random_baseline_summary.csv", out_dir / "random_baseline_per_patient.csv"])
    from fix_common_20261229 import publish_review
    pub_dir = Path(args.review_dir) if args.review_dir else None
    pub = publish_review(out_dir / "random_baseline_review.zip", pub_dir)
    if args.review_copy_name:
        import shutil as _sh
        named = pub.parent / args.review_copy_name
        _sh.copy2(pub, named)
        print(f"[review named copy] {named}", flush=True)
    print("Saved random baseline review zip:", out_dir / "random_baseline_review.zip", flush=True)


if __name__ == "__main__":
    main()
