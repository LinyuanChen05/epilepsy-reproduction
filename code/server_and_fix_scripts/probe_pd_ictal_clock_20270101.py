#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only pure-CPU probe for PD Scheme A local clock vs Scheme B epoch clock.

Measures discrete point membership of unique is_ictal timestamps inside ground-truth ictal intervals
(avoids both 2 s lattice shift symmetry and interval-length integral cancellation).
Server mode has NO assertions on data values (always prints full summary table).
Writes NO files or directories. Uses python -B to suppress .pyc.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def unique_ictal_times(st_list):
    ts = set()
    for st in st_list:
        t = np.asarray(st["times"], dtype=np.float64)
        ii = np.asarray(st["is_ictal"], dtype=bool)
        for v in t[ii].tolist():
            ts.add(round(float(v), 4))
    return np.array(sorted(ts), dtype=np.float64)


def frac_points_inside(t_shifted, ref_starts_sorted, ref_ends_aligned, tol):
    """Fraction of points inside any reference interval dilated by tol.
    ref intervals assumed sorted by start and non-overlapping (merged beforehand).
    Uses searchsorted on starts: find last interval with start - tol <= t, check t <= end + tol.
    """
    n = len(t_shifted)
    if n == 0:
        return 1.0, 0
    lo_b = ref_starts_sorted - tol
    idx = np.searchsorted(lo_b, t_shifted, side="right") - 1
    # Candidate intervals: check idx (and idx-1 in case gap smaller than 2*tol)
    inside = np.zeros(n, dtype=bool)
    for delta in (0, -1):
        j = idx + delta
        valid = (j >= 0) & (j < len(ref_ends_aligned))
        jj = np.clip(j, 0, len(ref_ends_aligned) - 1)
        cond = valid & (t_shifted >= lo_b[jj]) & (t_shifted <= (ref_ends_aligned[jj] + tol))
        inside |= cond
    cnt = int(np.sum(inside))
    return float(cnt) / float(n), cnt


def merge_intervals_simple(ivs, gap=0.0):
    s = sorted((float(a), float(b)) for a, b in ivs)
    if not s:
        return []
    out = [list(s[0])]
    for a, b in s[1:]:
        if a <= out[-1][1] + gap:
            if b > out[-1][1]:
                out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def fine_best_offsets(t_u, ref_ivs, coarse_candidates, tol=0.05, fine_half_range=3.0, fine_step=0.05, top_keep=4):
    """For each coarse candidate d_c, scan fine offsets d_c +/- fine_half_range at fine_step to maximize in_frac."""
    starts = np.array([s for s, e in ref_ivs], dtype=np.float64)
    ends = np.array([e for s, e in ref_ivs], dtype=np.float64)
    grid_off = np.arange(-fine_half_range, fine_half_range + 1e-12, fine_step)
    best_per_coarse = []
    for dc in coarse_candidates:
        best_f = -1.0
        best_d = float(dc)
        for off in grid_off:
            d = float(dc) + float(off)
            f, _ = frac_points_inside(t_u + d, starts, ends, tol)
            if f > best_f + 1e-12 or (abs(f - best_f) <= 1e-12 and abs(d - dc) < abs(best_d - dc)):
                best_f = f
                best_d = d
        best_d = round(best_d, 4)
        best_per_coarse.append((best_f, best_d))
    # Dedup refined best_d within 0.02 s, sort by in_frac desc then closeness to coarse
    best_per_coarse.sort(key=lambda x: -x[0])
    ded = []
    for f, d in best_per_coarse:
        if not any(abs(d - d0) < 0.02 for _, d0 in ded):
            ded.append((f, d))
    ded.sort(key=lambda x: (-x[0], x[1]))
    return ded[:top_keep]


def run_self_test():
    t0 = time.time()
    # Reference intervals (non-overlapping, starts sorted)
    ref_ivs = [(3371898700.0 + i * 40000.0, 3371898700.0 + i * 40000.0 + 50.0) for i in range(5)]
    true_d = 3371880000.375
    # Early is_ictal timestamps defined on 2 s lattice as points inside [s, e]
    t_loc = []
    for s, e in ref_ivs:
        arr = np.arange(s - true_d, e - true_d + 1e-6, 2.0)
        t_loc.extend(float(x) for x in arr.tolist())
    t_u = np.array(sorted(set(round(x, 4) for x in t_loc)), dtype=np.float64)
    ref_m = merge_intervals_simple(ref_ivs, gap=0.0)
    f_true, _ = frac_points_inside(t_u + true_d, np.array([s for s, e in ref_m]), np.array([e for s, e in ref_m]), tol=0.05)
    f_p2, _ = frac_points_inside(t_u + true_d + 2.0, np.array([s for s, e in ref_m]), np.array([e for s, e in ref_m]), tol=0.05)
    assert abs(f_true - 1.0) < 1e-12 and f_p2 < 0.99, (f_true, f_p2)
    coarse = [true_d + k * 37.3 for k in range(-3, 4)] + [3371881000.0]
    best = fine_best_offsets(t_u, ref_m, coarse, tol=0.05, fine_half_range=3.0, fine_step=0.05, top_keep=3)
    assert abs(best[0][1] - true_d) < 0.06 and best[0][0] == 1.0, (best, true_d)
    print(f"SELFTEST OK in {time.time()-t0:.3f}s (best d={best[0][1]} expected~{true_d}, f={best[0][0]}, best+2s f={f_p2:.4f})")


def run_intervals(raw_list):
    out = []
    for it in raw_list:
        if isinstance(it, dict):
            sk = next((k for k in ("start", "onset", "s") if k in it), None)
            ek = next((k for k in ("end", "offset", "e") if k in it), None)
            assert sk and ek, ("unknown dict keys", list(it.keys())[:10])
            out.append((float(it[sk]), float(it[ek])))
        else:
            out.append((float(it[0]), float(it[1])))
    return out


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

    t0 = time.time()
    print("[PROBE] read-only start; CUDA_VISIBLE_DEVICES=", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
    import offline_gap_mmcd_pair_20270101_v3 as V3
    mods = V3.import_modules()
    C, PA, OV, V5 = mods["C"], mods["PA"], mods["OV"], mods["V5"]

    print("[PROBE] loading formal Scheme B PD streams via OV.load_formal_pd...", flush=True)
    summary_B, per_csv_B, streams_B, dom_B, all_seiz_B_raw, fold_keys_B = OV.load_formal_pd(args.pd_b_run_dir, args.pd_cache)
    print(f"[PROBE] Scheme B {len(streams_B)} folds loaded ({time.time()-t0:.1f}s); loading Scheme A early streams via V5.load_pd_streams...", flush=True)
    pd_a_dir = Path(args.schemeA_base_dir).expanduser() / "pdnet_runs"
    streams_A = V5.load_pd_streams(pd_a_dir, 101, {})
    print(f"[PROBE] Scheme A {len(streams_A)} folds loaded ({time.time()-t0:.1f}s total)", flush=True)

    stB_sample = next(iter(streams_B.values()))
    print("[META] Scheme B stream dict keys:", sorted(stB_sample.keys()), flush=True)
    dp = args.detail_patient
    pjson = json.loads((pd_a_dir / f"patient_{dp}.json").read_text(encoding="utf-8"))
    f0 = pjson["folds"][0]
    print(f"[META {dp}] early patient json keys: {sorted(pjson.keys())}", flush=True)
    print(f"[META {dp}] early fold0 keys: {sorted(f0.keys())}", flush=True)
    npz0 = pd_a_dir / f"pdnet_{dp}_sz{int(f0['heldout']):02d}_probs.npz"
    with np.load(npz0, allow_pickle=False) as z:
        print(f"[META {dp}] early npz keys: {list(z.files)}", flush=True)
        for k in z.files:
            arr = z[k]
            if arr.size <= 6 and k != "times":
                print(f"   npz small {k}: shape={arr.shape} val={arr.tolist()}", flush=True)

    run_dir_b = Path(args.pd_b_run_dir).expanduser().resolve()
    cr = Path(args.pd_cache).expanduser()
    cfg_files_b = sorted(run_dir_b.glob("run_config_shard*.json"))
    if cfg_files_b:
        c0_b = json.loads(cfg_files_b[0].read_text(encoding="utf-8"))
        if "cache_root" in c0_b:
            cr = Path(c0_b["cache_root"])
    meta_dp = OV.load_clean_cache_meta(Path(cr) / dp)
    print(f"[META {dp}] clean cache meta keys: {sorted(meta_dp.keys())}", flush=True)
    for mk in sorted(meta_dp.keys()):
        v = meta_dp[mk]
        if isinstance(v, list) and v and isinstance(v[0], (list, tuple)) and len(v[0]) == 2:
            print(f"   meta list {mk}: len={len(v)} first3={[[round(float(x),3) for x in it] for it in v[:3]]}", flush=True)

    all_seiz_B = {p: merge_intervals_simple(run_intervals(all_seiz_B_raw[p]), gap=0.0) for p in all_seiz_B_raw}
    print(f"[META] all_seiz_B total intervals across 20 patients = {sum(len(v) for v in all_seiz_B.values())}; {dp} count={len(all_seiz_B[dp])}", flush=True)

    a_by_p = {}
    for st in streams_A:
        a_by_p.setdefault(st["p"], []).append(st)

    print(f"[DETAIL {dp}] early fold JSON onset/end vs npz times & is_ictal (all local clock):", flush=True)
    for st in sorted(a_by_p[dp], key=lambda x: int(x["heldout"])):
        t = np.asarray(st["times"], dtype=np.float64)
        ii = np.asarray(st["is_ictal"], dtype=bool)
        it = t[ii]
        print(f"  k={int(st['heldout'])} f_on={st['onset']:.3f} f_end={st['end']:.3f} (dur {st['end']-st['onset']:.1f}) times=[{t.min():.3f},{t.max():.3f}] ict_min={(float(it.min()) if len(it) else float('nan')):.3f} ict_max={(float(it.max()) if len(it) else float('nan')):.3f} n_ict={int(ii.sum())}", flush=True)
        # spacing histogram top 3
        dt = np.round(np.diff(t), 3)
        vals, cnts = np.unique(dt, return_counts=True)
        top3 = sorted(zip(cnts.tolist(), vals.tolist()), reverse=True)[:3]
        print(f"     top spacings (count, dt): {[(c, float(v)) for c, v in top3]}", flush=True)

    print(f"[DETAIL {dp}] Scheme B fold targets & times range:", flush=True)
    for fk in sorted([fk for fk in fold_keys_B if fk[0] == dp], key=lambda x: x[1]):
        stB = streams_B[fk]
        print(f"  k={fk[1]} on={float(stB['onset']):.3f} end={float(stB['end']):.3f} times=[{float(np.min(stB['times'])):.1f},{float(np.max(stB['times'])):.1f}]", flush=True)
    print(f"[DETAIL {dp}] all_seiz_B[{dp}] (s,e,dur):", [(round(s, 3), round(e, 3), round(e - s, 1)) for (s, e) in all_seiz_B[dp][:15]], flush=True)

    print("\n[SUMMARY] Per-patient clock offset by discrete is_ictal point membership in all_seiz_B (tol=0.05s):", flush=True)
    rows_out = []
    for p in sorted(a_by_p.keys()):
        a_sts = a_by_p[p]
        t_u = unique_ictal_times(a_sts)
        ref_ivs = all_seiz_B[p]
        # Coarse candidate offsets from reference starts minus ictal timestamps AND reference ends minus ictal timestamps
        # Subsample unique ictal timestamps (all usually only ~150-400 points per patient, use all!)
        raw_ds = []
        # Use starts/ends of merged unique ictal envelope runs (contiguous groups on t_u)
        if len(t_u):
            brk = np.where(np.diff(t_u) > 3.0)[0] + 1
            grps = np.split(t_u, brk)
            g_starts = [float(g[0]) for g in grps if len(g) > 0]
            g_ends = [float(g[-1]) for g in grps if len(g) > 0]
        else:
            g_starts, g_ends = [], []
        for rs in [s for s, e in ref_ivs]:
            for a0 in g_starts:
                raw_ds.append(rs - a0)
        for re_ in [e for s, e in ref_ivs]:
            for a1 in g_ends:
                raw_ds.append(re_ - a1)
        # Also add differences between Scheme B fold onsets and early fold JSON onsets (to test JSON clock directly)
        b_fks_p = [fk for fk in fold_keys_B if fk[0] == p]
        b_onsets = [float(streams_B[fk]["onset"]) for fk in b_fks_p]
        a_json_onsets = [float(st["onset"]) for st in a_sts]
        for bo in b_onsets:
            for ao in a_json_onsets:
                raw_ds.append(bo - ao)
        raw_ds.sort()
        # Cluster within 2.0 s to keep top 25 coarse centers by support count
        cls = []
        for d in raw_ds:
            if cls and d - cls[-1][-1] < 2.0:
                cls[-1].append(d)
            else:
                cls.append([d])
        cls.sort(key=lambda c: (-len(c), c[0]))
        coarse = []
        for c in cls[:40]:
            dc = float(np.median(c))
            if not any(abs(dc - e) < 1.0 for e in coarse):
                coarse.append(dc)
            if len(coarse) >= 25:
                break
        if not coarse:
            coarse = [b_onsets[0] - a_json_onsets[0]] if (b_onsets and a_json_onsets) else [0.0]

        # Fine scan around coarse offsets at tol=0.05s
        best_list = fine_best_offsets(t_u, ref_ivs, coarse, tol=0.05, fine_half_range=3.5, fine_step=0.05, top_keep=4)
        b_f, b_d = best_list[0] if best_list else (0.0, coarse[0])
        # Runner-up separated by > 5 s from best
        r_item = next(((f, d) for f, d in best_list if abs(d - b_d) > 5.0), None)
        # Also compute best in_frac with wider tolerance 2.5s (window convention tolerant) at b_d
        ref_m = ref_ivs
        f_wide, _ = frac_points_inside(t_u + b_d, np.array([s for s, e in ref_m]), np.array([e for s, e in ref_m]), tol=2.5)

        # Evaluate fold interval/onset matches using Scheme B epoch times aligned at b_d
        b_items = [{"p": p, "k": int(fk[1]), "onset": float(streams_B[fk]["onset"]), "end": float(streams_B[fk]["end"])} for fk in b_fks_p]
        a_items = [{"p": p, "k": int(st["heldout"]), "onset": float(st["onset"]) + b_d, "end": float(st["end"]) + b_d} for st in a_sts]
        mp_exact, _, _ = V3.match_exact_interval_pairs(a_items, b_items, tol=1e-3)
        b_on = np.array(sorted(it["onset"] for it in b_items), dtype=np.float64)
        on_cnt = 0
        for it_d in a_items:
            x = it_d["onset"]
            idx = int(np.searchsorted(b_on, x))
            if (idx < len(b_on) and abs(b_on[idx] - x) <= 1e-3) or (idx > 0 and abs(b_on[idx - 1] - x) <= 1e-3):
                on_cnt += 1

        # Window timestamp match fraction on unique ictal timestamps against tB union at b_d
        tB_u = np.unique(np.concatenate([np.asarray(streams_B[fk]["times"], dtype=np.float64) for fk in b_fks_p])) if b_fks_p else np.array([])
        if len(tB_u):
            u_arr = t_u + b_d
            lo = np.searchsorted(tB_u, u_arr - 1e-3, side="left")
            hi = np.searchsorted(tB_u, u_arr + 1e-3, side="right")
            w_match = float(np.mean(hi > lo))
        else:
            w_match = 0.0

        row = {
            "p": p, "d_ict": round(b_d, 4), "in_frac_tight": round(b_f, 4), "in_frac_win2_5s": round(f_wide, 4),
            "runner_in_frac": round(r_item[0], 4) if r_item else None, "runner_d": r_item[1] if r_item else None,
            "u_ict_win_in_tB_pct": round(100 * w_match, 2),
            "n_exact_pairs_at_d": len(mp_exact), "n_onset_matches_at_d": int(on_cnt),
        }
        rows_out.append(row)
        print("  " + json.dumps(row, ensure_ascii=False), flush=True)

    print(f"\n[PROBE] DONE read-only in {time.time()-t0:.2f}s. Wrote no files.", flush=True)


if __name__ == "__main__":
    main()
