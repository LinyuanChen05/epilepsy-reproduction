#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only pure-CPU diagnostic for PD Scheme A local clock vs Scheme B epoch clock alignment.

Does NOT write any result directories, caches, or files. Uses the exact same stream loaders as _v3
(import_modules + OV.load_formal_pd + V5.load_pd_streams + OV.load_clean_cache_meta).
Supports --self-test (synthetic arrays only, <1 s, no module imports or file reads).
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def count_matching_within(tA, tB_sorted, tol=1e-3):
    a = np.asarray(tA, dtype=np.float64)
    b = np.asarray(tB_sorted, dtype=np.float64)
    lo = np.searchsorted(b, a - tol, side="left")
    hi = np.searchsorted(b, a + tol, side="right")
    return int(np.sum(hi > lo))


def find_offset_candidates(tA_sample, tB_union, tol=1e-3, bin_width=0.05, top_bins=12, max_final=6):
    """Histogram exact timestamp differences tB - tA over coarse bins, then refine each bin by median of exact diffs.
    Returns list of distinct candidate offsets sorted by full sample exact match count (descending).
    """
    a = np.asarray(tA_sample, dtype=np.float64)
    b = np.asarray(tB_union, dtype=np.float64)
    a = np.unique(a)
    b = np.unique(b)
    assert len(a) > 0 and len(b) > 0
    a_min, a_max = float(np.min(a)), float(np.max(a))
    b_min, b_max = float(np.min(b)), float(np.max(b))
    d_min = b_min - a_max
    d_max = b_max - a_min
    span = float(d_max - d_min)
    bw = float(bin_width)
    nbins = int(math.ceil(span / bw)) + 3
    assert nbins < 50_000_000, ("bin array too large", nbins, span)
    hist = np.zeros(nbins, dtype=np.int64)
    for s in a:
        ds = b - float(s)
        idx = np.floor((ds - d_min) / bw + 0.5).astype(np.int64)
        np.add.at(hist, idx, 1)
    # Top bin indices by count
    top_idx = np.argsort(hist)[::-1][:top_bins]
    cands = []
    for bi in top_idx:
        if hist[bi] == 0:
            continue
        center = d_min + float(bi) * bw
        # Refine using exact pairwise diffs near center (computed vectorized for small a)
        raw_d = (b[:, None] - a[None, :]).ravel()
        near = raw_d[np.abs(raw_d - center) <= (bw * 0.75)]
        if len(near) == 0:
            continue
        d_ref = float(np.median(near))
        # Snap tiny numerical noise to microsecond precision
        d_ref = round(d_ref, 6)
        # Skip duplicates close to existing candidate centers
        if any(abs(d_ref - c["d"]) < 0.01 for c in cands):
            continue
        cnt_s = count_matching_within(a, b, tol=tol)
        # Evaluate on full sample `a` (and later full streams in caller); here store sample match count & hist peak height
        sample_hits = count_matching_within(a, b, tol=tol) if False else 0
        cands.append({"d": d_ref, "hist_peak": int(hist[bi]), "bin_center": center})
    # Dedup by d within 0.01 s (keep first) and evaluate exact sample hit count on a
    ded = []
    for c in cands:
        if not any(abs(c["d"] - e["d"]) < 0.01 for e in ded):
            ded.append(c)
    for c in ded:
        # count matches of a against b at offset d
        ca = a + c["d"]
        c["sample_hits"] = count_matching_within(ca, b, tol=tol)
        c["sample_frac"] = float(c["sample_hits"]) / float(len(a))
    ded.sort(key=lambda c: (-c["sample_hits"], -c["hist_peak"], c["d"]))
    return ded[:max_final]


def interval_overlap_seconds(iv_a, iv_b, C):
    return float(C.interval_hours(C.intersect_intervals(iv_a, iv_b)) * 3600.0)


def run_self_test():
    t0 = time.time()
    rng = np.random.default_rng(12345)
    # Epoch grid: 2 s lattice offset at odd integer base so d_true+2 aliases exist on windows
    tB = np.arange(3371898701.0, 3371898701.0 + 2.0 * 40000, 2.0, dtype=np.float64)
    tA_full = tB - 3371880000.375  # true non-integer offset -> shifted back recovers exact tB
    # Simulate Scheme A subset + extra windows outside Scheme B union
    keep = np.ones(len(tA_full), dtype=bool)
    keep[rng.choice(len(tA_full), size=3000, replace=False)] = False
    tA_sub = tA_full[keep]
    # Add 200 extra non-overlapping windows
    extra = np.arange(tA_sub[-1] + 50.0, tA_sub[-1] + 450.0, 2.0) - 3371880000.375
    tA_all = np.concatenate([tA_sub, extra])
    tA_s = tA_all[::17][:40]
    cands = find_offset_candidates(tA_s, tB, tol=1e-4)
    assert cands, "no candidates on synthetic"
    best_d = cands[0]["d"]
    assert abs(best_d - 3371880000.375) < 1e-3, (best_d, cands[:3])
    # Verify full-stream match fraction for best d much higher than d + 2 alias
    m_best = count_matching_within(tA_all + best_d, tB, tol=1e-4) / len(tA_all)
    m_alias = count_matching_within(tA_all + (best_d + 2.0), tB, tol=1e-4) / len(tA_all)
    assert m_best > 0.85 and m_alias < m_best, (m_best, m_alias, cands[:3])
    print(f"SELFTEST OK in {time.time()-t0:.3f}s (d_true recovered={best_d}, match_best={m_best:.4f}, match_alias2={m_alias:.4f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--schemeA-base-dir", default=str(Path.home() / "simulation" / "epilepsy_repro_full"))
    ap.add_argument("--pd-b-run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p05_pdnet" / "main_classbal_eq9"))
    ap.add_argument("--pd-cache", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "pdnet"))
    ap.add_argument("--detail-patient", default="chb01")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return

    t_start = time.time()
    print("[DIAG] read-only start; CUDA_VISIBLE_DEVICES=", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
    # Import the _v3 module (main guard prevents run_server from executing) for verified import_modules & helpers
    import offline_gap_mmcd_pair_20270101_v3 as V3
    mods = V3.import_modules()
    C, PA, OV, V5 = mods["C"], mods["PA"], mods["OV"], mods["V5"]

    print("[DIAG] loading formal Scheme B PD streams via OV.load_formal_pd (read-only)...", flush=True)
    summary_B, per_csv_B, streams_B, dom_B, all_seiz_B, fold_keys_B = OV.load_formal_pd(args.pd_b_run_dir, args.pd_cache)
    print(f"[DIAG] Scheme B streams loaded: {len(streams_B)} folds. Loading Scheme A early streams via V5.load_pd_streams...", flush=True)
    pd_a_dir = Path(args.schemeA_base_dir).expanduser() / "pdnet_runs"
    streams_A = V5.load_pd_streams(pd_a_dir, 101, {})
    print(f"[DIAG] Scheme A streams loaded: {len(streams_A)} folds in {time.time()-t_start:.1f}s", flush=True)

    # Inspect metadata keys / npz keys for detail patient
    dp = args.detail_patient
    pjson = json.loads((pd_a_dir / f"patient_{dp}.json").read_text(encoding="utf-8"))
    f0 = pjson["folds"][0]
    print(f"[DETAIL {dp}] patient json top keys: {sorted(pjson.keys())}", flush=True)
    print(f"[DETAIL {dp}] fold0 keys: {sorted(f0.keys())}", flush=True)
    npz0 = pd_a_dir / f"pdnet_{dp}_sz{int(f0['heldout']):02d}_probs.npz"
    with np.load(npz0, allow_pickle=False) as z:
        print(f"[DETAIL {dp}] npz files: {list(z.files)}", flush=True)
        for k in z.files:
            arr = z[k]
            if arr.size <= 6 and k != "times":
                print(f"   npz scalar/small {k}: shape={arr.shape} val={arr.tolist()}", flush=True)
            elif arr.ndim == 1 and arr.dtype.kind in "fi" and k not in ("pred", "det"):
                print(f"   npz 1d {k}: len={len(arr)} first3={np.round(arr[:3], 4).tolist()} min={float(np.min(arr)):.3f} max={float(np.max(arr)):.3f}", flush=True)
            elif k not in ("pred", "det"):
                print(f"   npz arr {k}: shape={arr.shape} dtype={arr.dtype}", flush=True)

    cr = Path(args.pd_cache).expanduser()
    meta_dp = OV.load_clean_cache_meta(cr / dp)
    print(f"[DETAIL {dp}] clean cache meta keys: {sorted(meta_dp.keys())}", flush=True)
    for mk in ("all_global_seizures_abs", "evaluable_seizures_abs"):
        if mk in meta_dp:
            v = meta_dp[mk]
            print(f"[DETAIL {dp}] meta {mk}: len={len(v)} first3={[[round(float(x),3) for x in it] if isinstance(it,(list,tuple)) else it for it in v[:3]]}", flush=True)

    # Detail fold-level clock relationship for dp
    print(f"[DETAIL {dp}] early fold clock fields vs npz times & is_ictal:", flush=True)
    a_by_p = {}
    for st in streams_A:
        a_by_p.setdefault(st["p"], []).append(st)
    for p in a_by_p:
        a_by_p[p].sort(key=lambda st: int(st["heldout"]))
    for st in a_by_p[dp]:
        t = np.asarray(st["times"], dtype=np.float64)
        ii = np.asarray(st["is_ictal"], dtype=bool)
        it = t[ii]
        print(f"  k={int(st['heldout'])} f_on={st['onset']:.3f} f_end={st['end']:.3f} | t_min={float(t.min()):.3f} t_max={float(t.max()):.3f} | n_ict={int(ii.sum())} ict_tmin={float(it.min()) if len(it) else float('nan'):.3f} ict_tmax={float(it.max()) if len(it) else float('nan'):.3f} | ict_tmin - f_on = {(float(it.min())-st['onset']) if len(it) else float('nan'):.3f}", flush=True)
    # Scheme B folds for dp
    b_p_keys = sorted([fk for fk in fold_keys_B if fk[0] == dp], key=lambda x: x[1])
    print(f"[DETAIL {dp}] Scheme B fold targets (onset, end, dur):", flush=True)
    for fk in b_p_keys:
        stB = streams_B[fk]
        print(f"  k={fk[1]} on={float(stB['onset']):.3f} end={float(stB['end']):.3f} dur={float(stB['end'])-float(stB['onset']):.1f} times_range=[{float(np.min(stB['times'])):.1f}, {float(np.max(stB['times'])):.1f}]", flush=True)
    print(f"[DETAIL {dp}] all_seiz_B[p] count={len(all_seiz_B[dp])} first 10 (s,e,dur):", [(round(float(s),3), round(float(e),3), round(float(e)-float(s),1)) for (s, e) in all_seiz_B[dp][:10]], flush=True)

    # Per-patient fine-offset search between early npz times and Scheme B times union
    print("\n[SUMMARY TABLE] Per-patient offset search from npz times vs Scheme B union times (tol=1e-3 s):", flush=True)
    summary_rows = []
    for p in sorted(a_by_p.keys()):
        tB_u = np.unique(np.concatenate([np.asarray(streams_B[fk]["times"], dtype=np.float64) for fk in fold_keys_B if fk[0] == p]))
        a_sts = a_by_p[p]
        # Sample ~32 timestamps per fold across early times
        samp_list = []
        for st in a_sts:
            t = np.asarray(st["times"], dtype=np.float64)
            step_s = max(1, len(t) // 32)
            samp_list.append(t[::step_s][:32])
        tA_s = np.concatenate(samp_list)
        cands = find_offset_candidates(tA_s, tB_u, tol=1e-3)
        # Evaluate full-times match fraction for top candidates (and expand around top bin by small multiples of 2 s? include exact refined cands)
        full_eval = []
        for c in cands[:6]:
            tot_m = 0
            tot_n = 0
            for st in a_sts:
                t = np.asarray(st["times"], dtype=np.float64)
                tot_m += count_matching_within(t + c["d"], tB_u, tol=1e-3)
                tot_n += len(t)
            frac = float(tot_m) / float(tot_n)
            full_eval.append((frac, tot_m, tot_n, c["d"], c["hist_peak"]))
        full_eval.sort(key=lambda x: (-x[0], -x[4], x[3]))
        f0_frac, m0, tn0, d0, hp0 = full_eval[0]
        # Runner-up offset separated by > 5 s from best
        runner = next((x for x in full_eval if abs(x[3] - d0) > 5.0), None)
        r_frac = runner[0] if runner else 0.0
        r_d = runner[3] if runner else float("nan")
        # At d0 evaluate early JSON onset/end matching & is_ictal containment inside all_seiz_B
        b_items = [{"p": p, "k": int(fk[1]), "onset": float(streams_B[fk]["onset"]), "end": float(streams_B[fk]["end"])} for fk in fold_keys_B if fk[0] == p]
        a_items = [{"p": p, "k": int(st["heldout"]), "onset": float(st["onset"]) + d0, "end": float(st["end"]) + d0} for st in a_sts]
        mp_exact, _, _ = V3.match_exact_interval_pairs(a_items, b_items, tol=1e-3)
        # onset-only matches within 1e-3 s
        b_on = np.array(sorted(it["onset"] for it in b_items), dtype=np.float64)
        a_on_sh = np.array(sorted(it["onset"] for it in a_items), dtype=np.float64)
        on_cnt = 0
        for x in a_on_sh:
            idx = np.searchsorted(b_on, x)
            ok = (idx < len(b_on) and abs(b_on[idx] - x) <= 1e-3) or (idx > 0 and abs(b_on[idx - 1] - x) <= 1e-3)
            if ok:
                on_cnt += 1
        # is_ictal shifted timestamps inside all_seiz_B raw intervals
        all_ict_iv = [(float(s), float(e)) for (s, e) in all_seiz_B[p]]
        tot_ict = 0
        ict_hit_iv = 0
        ict_win_iv = 0
        for st in a_sts:
            t = np.asarray(st["times"], dtype=np.float64) + d0
            ii = np.asarray(st["is_ictal"], dtype=bool)
            it = t[ii]
            tot_ict += len(it)
            if len(it):
                # point membership in any all_seiz interval (searchsorted on starts)
                st_arr = np.array([x[0] for x in all_ict_iv], dtype=np.float64)
                en_arr = np.array([x[1] for x in all_ict_iv], dtype=np.float64)
                pos = np.searchsorted(st_arr, it, side="right") - 1
                pos_c = np.clip(pos, 0, len(st_arr) - 1)
                in_pt = (it >= st_arr[pos_c] - 1.0) & (it <= en_arr[pos_c] + 1.0)
                # Also check interval [t-2, t] overlap for window-end convention
                in_win = np.zeros(len(it), dtype=bool)
                for j_t, tv in enumerate(it):
                    ov_s = C.intersect_intervals([(float(tv) - 2.0, float(tv))], all_ict_iv)
                    if C.interval_hours(ov_s) > 0:
                        in_win[j_t] = True
                ict_hit_iv += int(np.sum(in_pt))
                ict_win_iv += int(np.sum(in_win))
        ict_pt_frac = float(ict_hit_iv) / float(max(1, tot_ict))
        ict_w_frac = float(ict_win_iv) / float(max(1, tot_ict))
        row = {
            "p": p, "nA": len(a_sts), "nB": len(b_p_keys if False else [fk for fk in fold_keys_B if fk[0] == p]),
            "d_best": round(float(d0), 4), "win_match_best_pct": round(100 * f0_frac, 2),
            "win_match_2nd_pct": round(100 * r_frac, 2), "d_2nd": round(float(r_d), 4) if runner else None,
            "n_exact_interval_pairs": len(mp_exact), "n_onset_only_matches": int(on_cnt),
            "ictal_pt_in_all_seiz_pct": round(100 * ict_pt_frac, 2), "ictal_win2s_in_all_seiz_pct": round(100 * ict_w_frac, 2),
        }
        summary_rows.append(row)
        print("  " + json.dumps(row, ensure_ascii=False), flush=True)

    # For detail patient also find best offset by is_ictal window overlap against all_seiz_B (independent of times union!)
    # Compute candidate offsets from (all_seiz starts) - (early is_ictal run starts)
    print(f"\n[DETAIL {dp}] independent is_ictal-run-based offset candidates:", flush=True)
    # Extract contiguous is_ictal runs (gap > 2.5 s splits) from all early folds of dp (dedup by rounded timestamps)
    ict_runs_t0 = set()
    for st in a_by_p[dp]:
        t = np.asarray(st["times"], dtype=np.float64)
        ii = np.asarray(st["is_ictal"], dtype=bool)
        it = t[ii]
        if len(it) == 0:
            continue
        # group by gaps > 2.5 s
        brk = np.where(np.diff(it) > 2.5)[0] + 1
        for grp in np.split(it, brk):
            if len(grp) >= 3:
                ict_runs_t0.add(round(float(grp[0] - 2.0), 3))  # window interval start estimate (t_end - 2s)
    raw_starts = [round(float(s), 3) for (s, e) in all_seiz_B[dp]]
    diffs_ict = sorted(rs - t0 for rs in raw_starts for t0 in ict_runs_t0)
    # cluster within 1 s and count support
    cls = []
    for d in diffs_ict:
        if cls and d - cls[-1][-1] < 2.0:
            cls[-1].append(d)
        else:
            cls.append([d])
    top_ict_cls = sorted(cls, key=lambda c: -len(c))[:5]
    for c in top_ict_cls:
        dc = float(np.median(c))
        # compute exact ictal-run interval IoU/match vs all_seiz_B at dc
        print(f"  is_ictal-start candidate d={dc:.3f} support_onset_diffs={len(c)} spread={max(c)-min(c):.4f} win_match_frac_at_dc={count_matching_within(np.concatenate([np.asarray(st['times']) for st in a_by_p[dp]]) + dc, np.unique(np.concatenate([np.asarray(streams_B[fk]['times']) for fk in fold_keys_B if fk[0] == dp])), tol=1e-3) / sum(len(st['times']) for st in a_by_p[dp]):.4f}", flush=True)

    print(f"\n[DIAG] DONE read-only diagnostic in {time.time()-t_start:.2f}s. No files written.", flush=True)


if __name__ == "__main__":
    main()
