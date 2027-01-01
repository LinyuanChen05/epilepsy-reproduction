#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only pure-CPU diagnostic v2: align early PD local clock via sparse is_ictal labels vs Scheme B raw ictal intervals.

Breaks 2 s lattice periodicity by using sparse ictal interval positions rather than lattice timestamps.
Writes NO files or directories (prints to stdout only). Uses exact same loaders as _v3.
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
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


def unique_ictal_window_intervals(st_list, step=2.0):
    """Collect deduplicated ictal window intervals (t-step, t) and also candidate boundary timestamps per patient."""
    ts_set = set()
    for st in st_list:
        t = np.asarray(st["times"], dtype=np.float64)
        ii = np.asarray(st["is_ictal"], dtype=bool)
        for tv in t[ii].tolist():
            ts_set.add(round(float(tv), 4))
    ts_sorted = sorted(ts_set)
    ivs = [(float(tv) - float(step), float(tv)) for tv in ts_sorted]
    return ivs, ts_sorted


def merge_touch_ivs(ivs, gap=0.0):
    if not ivs:
        return []
    s = sorted((float(a), float(b)) for a, b in ivs)
    out = [list(s[0])]
    for a, b in s[1:]:
        if a <= out[-1][1] + gap + 1e-6:
            if b > out[-1][1]:
                out[-1][1] = b
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def iv_sum_hours(ivs):
    return float(sum(max(0.0, float(b) - float(a)) for a, b in ivs) / 3600.0)


def overlap_hours(iv_a, iv_b):
    # Exact interval intersection hours without importing C (pure python on small lists)
    tot = 0.0
    for a0, b0 in iv_a:
        for a1, b1 in iv_b:
            lo = max(a0, a1)
            hi = min(b0, b1)
            if hi > lo:
                tot += (hi - lo) / 3600.0
    return tot


def score_offset_by_ictal(unique_win_ivs, all_ict_ivs, d, window_s=1.0):
    """Shift unique early ictal window intervals by d; compute overlap with ground-truth ictal intervals (with window_s tolerance)."""
    sh_ivs = [(a + d, b + d) for a, b in unique_win_ivs]
    merged_sh = merge_touch_ivs(sh_ivs, gap=0.5)
    # Dilate reference intervals by window_s to allow window-end vs boundary tolerance
    ref_dil = [(float(a) - window_s, float(b) + window_s) for (a, b) in all_ict_ivs]
    ref_dil_m = merge_touch_ivs(ref_dil, gap=0.0)
    ov_h = overlap_hours(merged_sh, ref_dil_m)
    sh_h = iv_sum_hours(merged_sh)
    out_h = max(0.0, sh_h - ov_h)
    return sh_h, ov_h, out_h


def run_self_test():
    t0 = time.time()
    # Synthetic patient: 5 sparse seizures on 2 s lattice epoch clock; durations differ (40, 46, 52, 60, 66 s) so +/-2 s shift reduces overlap
    all_ict = [(3371898700.0 + i * 40000.0, 3371898700.0 + i * 40000.0 + 40.0 + 6.0 * i) for i in range(5)]
    true_d = 3371880000.0  # integer offset -> 2 s lattice exact shift aliases exist!
    local_win_ivs = []
    for s, e in all_ict:
        # 2 s window-end timestamps inside [s, e] on same lattice
        t_end = math.ceil(s / 2.0) * 2.0
        while t_end <= e:
            local_win_ivs.append((t_end - 2.0 - true_d, t_end - true_d))
            t_end += 2.0
    # Shuffle local windows into pseudo test folds overlapping across folds
    st_list = []
    for k in range(5):
        t_sel = np.array([b for (a, b) in local_win_ivs], dtype=np.float64)  # local t_end
        st_list.append({"times": t_sel, "is_ictal": np.ones(len(t_sel), dtype=bool)})
    uiv, _ = unique_ictal_window_intervals(st_list, step=2.0)
    sh, ov0, out0 = score_offset_by_ictal(uiv, all_ict, true_d, window_s=0.5)
    _, ov_p2, out_p2 = score_offset_by_ictal(uiv, all_ict, true_d + 2.0, window_s=0.5)
    _, ov_m2, out_m2 = score_offset_by_ictal(uiv, all_ict, true_d - 2.0, window_s=0.5)
    assert out0 < out_p2 and out0 < out_m2 and ov0 > ov_p2 and ov0 > ov_m2, (out0, out_p2, out_m2, ov0, ov_p2, ov_m2)
    # Also verify a single accidental point match cannot beat true offset by outside_ictal_s metric
    _, _, out_bad = score_offset_by_ictal(uiv, all_ict, 3371875000.0, window_s=0.5)
    assert out0 < out_bad
    print(f"SELFTEST OK in {time.time()-t0:.3f}s (out_h: true={out0:.4f}, +2s={out_p2:.4f}, -2s={out_m2:.4f}; ov_h true={ov0:.4f})")


def run_intervals_from_s_tuples(raw_list):
    out = []
    for it in raw_list:
        if isinstance(it, dict):
            # handle dict entries if any
            keys = it.keys()
            sk = next((k for k in ("start", "onset", "s") if k in keys), None)
            ek = next((k for k in ("end", "offset", "e") if k in keys), None)
            assert sk and ek, ("dict seizure item keys unknown", list(keys)[:10])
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
    print("[DIAG v2] read-only start; CUDA_VISIBLE_DEVICES=", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
    import offline_gap_mmcd_pair_20270101_v3 as V3
    mods = V3.import_modules()
    C, PA, OV, V5 = mods["C"], mods["PA"], mods["OV"], mods["V5"]

    print("[DIAG v2] loading formal Scheme B PD streams (read-only)...", flush=True)
    summary_B, per_csv_B, streams_B, dom_B, all_seiz_B_raw, fold_keys_B = OV.load_formal_pd(args.pd_b_run_dir, args.pd_cache)
    print(f"[DIAG v2] Scheme B {len(streams_B)} folds loaded in {time.time()-t0:.1f}s. Loading Scheme A early streams...", flush=True)
    pd_a_dir = Path(args.schemeA_base_dir).expanduser() / "pdnet_runs"
    streams_A = V5.load_pd_streams(pd_a_dir, 101, {})
    print(f"[DIAG v2] Scheme A {len(streams_A)} folds loaded in {time.time()-t0:.1f}s", flush=True)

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

    cr = Path(args.pd_cache).expanduser()
    meta_dp = OV.load_clean_cache_meta(cr / dp)
    print(f"[META {dp}] clean cache meta keys: {sorted(meta_dp.keys())}", flush=True)
    for mk in sorted(meta_dp.keys()):
        v = meta_dp[mk]
        if isinstance(v, list) and v and isinstance(v[0], (list, tuple)) and len(v[0]) == 2:
            print(f"   meta interval list {mk}: len={len(v)} first4={[[round(float(x),3) for x in it] for it in v[:4]]}", flush=True)

    all_seiz_B = {p: run_intervals_from_s_tuples(all_seiz_B_raw[p]) for p in all_seiz_B_raw}
    print(f"[META] all_seiz_B[p] total intervals across 20 patients = {sum(len(v) for v in all_seiz_B.values())}; {dp} count={len(all_seiz_B[dp])}", flush=True)

    a_by_p = {}
    for st in streams_A:
        a_by_p.setdefault(st["p"], []).append(st)

    # Detail early fold clock vs is_ictal timestamps on dp
    print(f"[DETAIL {dp}] early fold JSON onset/end vs npz times/is_ictal (local clock):", flush=True)
    for st in sorted(a_by_p[dp], key=lambda x: int(x["heldout"])):
        t = np.asarray(st["times"], dtype=np.float64)
        ii = np.asarray(st["is_ictal"], dtype=bool)
        it = t[ii]
        print(f"  k={int(st['heldout'])} f_on={st['onset']:.3f} f_end={st['end']:.3f} (dur {st['end']-st['onset']:.1f}) | times=[{t.min():.3f},{t.max():.3f}] | ict_min={(float(it.min()) if len(it) else float('nan')):.3f} ict_max={(float(it.max()) if len(it) else float('nan')):.3f} n_ict={int(ii.sum())}", flush=True)

    print(f"[DETAIL {dp}] Scheme B fold targets & all_seiz_B raw intervals:", flush=True)
    for fk in sorted([fk for fk in fold_keys_B if fk[0] == dp], key=lambda x: x[1]):
        stB = streams_B[fk]
        print(f"  k={fk[1]} on={float(stB['onset']):.3f} end={float(stB['end']):.3f} dur={float(stB['end'])-float(stB['onset']):.1f} times=[{float(np.min(stB['times'])):.1f},{float(np.max(stB['times'])):.1f}]", flush=True)
    print(f"[DETAIL {dp}] all_seiz_B[{dp}] first 12 (s,e,dur):", [(round(s, 3), round(e, 3), round(e - s, 1)) for (s, e) in all_seiz_B[dp][:12]], flush=True)

    # Per patient: candidate offsets from (all_seiz starts & ends) minus (early unique ictal window interval starts & ends)
    print("\n[SUMMARY] Clock offsets scored by unique shifted is_ictal overlap vs all_seiz_B (window tolerance 0.5s):", flush=True)
    summary_rows = []
    for p in sorted(a_by_p.keys()):
        a_sts = a_by_p[p]
        uiv, uts = unique_ictal_window_intervals(a_sts, step=2.0)
        a_iv_merged = merge_touch_ivs(uiv, gap=0.5)
        a_starts = [a for a, b in a_iv_merged]
        a_ends = [b for a, b in a_iv_merged]
        ref_ivs = all_seiz_B[p]
        ref_starts = [s for s, e in ref_ivs]
        ref_ends = [e for s, e in ref_ivs]
        # Candidate offsets from start-start, end-end, and fold-onset - reference-start differences
        raw_ds = []
        for rs in ref_starts:
            for a0 in a_starts:
                raw_ds.append(rs - a0)
        for re_ in ref_ends:
            for a1 in a_ends:
                raw_ds.append(re_ - a1)
        # Add fold JSON onset differences vs reference starts too (in case f_onset clock differs from times clock!)
        f_on_a = [float(st["onset"]) for st in a_sts]
        for rs in ref_starts:
            for fa in f_on_a:
                raw_ds.append(rs - fa)
        raw_ds.sort()
        # Cluster candidates within 1.0 s (groups exact constant offsets separated by ~1s+)
        cls = []
        for d in raw_ds:
            if cls and d - cls[-1][-1] < 1.0:
                cls[-1].append(d)
            else:
                cls.append([d])
        # Keep top 80 clusters by support count (dedup centers within 0.05 s) plus evaluate
        cls_sorted = sorted(cls, key=lambda c: (-len(c), c[0]))[:80]
        cands_d = []
        for c in cls_sorted:
            dc = round(float(np.median(c)), 3)
            if not any(abs(dc - e) < 0.05 for e in cands_d):
                cands_d.append(dc)
        scored = []
        for d in cands_d:
            sh_h, ov_h, out_h = score_offset_by_ictal(uiv, ref_ivs, d, window_s=0.5)
            # Also count exact [onset,end] and onset-only fold matches at d
            b_items = [{"p": p, "k": int(fk[1]), "onset": float(streams_B[fk]["onset"]), "end": float(streams_B[fk]["end"])} for fk in fold_keys_B if fk[0] == p]
            a_items = [{"p": p, "k": int(st["heldout"]), "onset": float(st["onset"]) + d, "end": float(st["end"]) + d} for st in a_sts]
            mp, _, _ = V3.match_exact_interval_pairs(a_items, b_items, tol=1e-3)
            b_on = np.array(sorted(it["onset"] for it in b_items), dtype=np.float64)
            a_on = np.array(sorted(it["onset"] for it in a_items), dtype=np.float64)
            on_cnt = 0
            for x in a_on:
                idx = int(np.searchsorted(b_on, x))
                if (idx < len(b_on) and abs(b_on[idx] - x) <= 1e-3) or (idx > 0 and abs(b_on[idx - 1] - x) <= 1e-3):
                    on_cnt += 1
            # Also tB union window match fraction on unique timestamps uts (much faster than full times and exact for ictal grid phase)
            tB_u = np.unique(np.concatenate([np.asarray(streams_B[fk]["times"], dtype=np.float64) for fk in fold_keys_B if fk[0] == p]))
            u_arr = np.asarray(uts, dtype=np.float64) + d
            lo = np.searchsorted(tB_u, u_arr - 1e-3, side="left")
            hi = np.searchsorted(tB_u, u_arr + 1e-3, side="right")
            u_win_frac = float(np.mean(hi > lo))
            scored.append({
                "d": d, "sh_h": sh_h, "ov_h": ov_h, "out_h": out_h,
                "n_exact": len(mp), "n_onset": on_cnt, "u_win_frac": u_win_frac,
            })
        # Primary ranking: minimize outside_ictal hours (out_h), tie-break maximize overlap ov_h, then n_onset
        scored.sort(key=lambda r: (round(r["out_h"], 6), -round(r["ov_h"], 6), -r["n_onset"]))
        b0 = scored[0]
        # Runner-up with different offset (>10 s away)
        r0 = next((r for r in scored[1:] if abs(r["d"] - b0["d"]) > 10.0), None)
        tot_ict_h_ref = iv_sum_hours(merge_touch_ivs(ref_ivs, gap=0.0))
        row = {
            "p": p,
            "d_ict_best": b0["d"],
            "out_h": round(b0["out_h"], 4), "ov_h": round(b0["ov_h"], 3), "sh_h": round(b0["sh_h"], 3),
            "ref_ict_h": round(tot_ict_h_ref, 3),
            "runner_out_h": round(r0["out_h"], 4) if r0 else None, "runner_d": r0["d"] if r0 else None,
            "u_win_match_pct": round(100 * b0["u_win_frac"], 2),
            "n_exact_at_d_ict": b0["n_exact"], "n_onset_at_d_ict": b0["n_onset"],
        }
        summary_rows.append(row)
        print("  " + json.dumps(row, ensure_ascii=False), flush=True)

    # Global consistency check: summarize offset ratios / min runner separation
    bad = [r for r in summary_rows if r["out_h"] > 0.02 * max(1e-6, r["sh_h"])]
    print(f"\n[DIAG v2] Patients with out_h > 2% of sh_h: {len(bad)} -> {[r['p'] for r in bad]}", flush=True)
    print(f"[DIAG v2] DONE in {time.time()-t0:.2f}s. No files or directories written.", flush=True)


if __name__ == "__main__":
    main()
