#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only pure-CPU probe of legacy vs clean EDF meta ordering & per-file epoch mapping (all 20 patients).

No torch / no locked-module imports; reads meta.json, patient fold JSONs and npz times/is_ictal/det-free only.
NO data-value assertions on server data (per-patient try/except so all 20 patients are always reported).
Writes NO files or directories. Run with python -B.
"""
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import json
import time
from pathlib import Path

import numpy as np


def match_exact_simple(a_items, b_items, tol=1e-3):
    used = set()
    n_pairs = 0
    b_sorted = sorted(b_items, key=lambda x: (x["onset"], x["end"], x["k"]))
    for a in sorted(a_items, key=lambda x: (x["onset"], x["end"], x["k"])):
        cands = []
        for idx_b, b in enumerate(b_sorted):
            if idx_b in used:
                continue
            if abs(b["onset"] - a["onset"]) < tol and abs(b["end"] - a["end"]) < tol:
                cands.append(idx_b)
        if len(cands) == 1:
            used.add(cands[0])
            n_pairs += 1
    return n_pairs


def frac_inside_simple(vals, ivs, tol):
    vals = np.asarray(vals, dtype=np.float64)
    if len(vals) == 0:
        return 1.0
    m = np.zeros(len(vals), dtype=bool)
    for s, e in ivs:
        m |= (vals >= float(s) - tol) & (vals <= float(e) + tol)
    return float(np.mean(m))


def common_count_sorted(a_sorted, b_arr, tol=1e-3):
    b = np.unique(np.asarray(b_arr, dtype=np.float64))
    if len(a_sorted) == 0 or len(b) == 0:
        return 0
    lo = np.searchsorted(b, a_sorted - tol, side="left")
    hi = np.searchsorted(b, a_sorted + tol, side="right")
    return int(np.sum(hi > lo))


def run_self_test():
    t0 = time.time()
    a = [{"onset": 10.0, "end": 40.0, "k": 0}, {"onset": 100.0, "end": 120.0, "k": 1}]
    b = [{"onset": 10.0, "end": 40.0, "k": 5}, {"onset": 50.0, "end": 90.0, "k": 6}]
    assert match_exact_simple(a, b) == 1
    arr = np.array([1.0, 2.0, 3.0, 100.0])
    assert abs(frac_inside_simple(arr, [(0.5, 3.5)], 0.0) - 0.75) < 1e-12
    s = np.array([2.0, 4.0, 6.0])
    assert common_count_sorted(s, [4.0, 6.0, 8.0]) == 2
    print(f"SELFTEST OK in {time.time() - t0:.3f}s")


def run_patient(p, schemeA_base, pd_b_run_dir, cr):
    t_p = time.time()
    leg_meta_p = Path(schemeA_base) / "pdnet" / p / "meta.json"
    meta_A = json.loads(leg_meta_p.read_text(encoding="utf-8"))
    meta_C = json.loads((Path(cr) / p / "meta.json").read_text(encoding="utf-8"))
    meta_C_files = sorted(meta_C["files"], key=lambda r: (float(r["abs_start"]), r["file"]))
    all_seiz = [(float(s), float(e)) for s, e in meta_C["all_global_seizures_abs"]]
    fs = float(meta_A.get("fs", 256.0))
    win_samples = 512
    win_sec = 2.0

    clean_by_file = {Path(str(cf["file"])).name: cf for cf in meta_C_files}
    files_A = meta_A["files"]
    exp_gend_loc_parts, win_fi_parts, win_st_parts = [], [], []
    spans = {}
    cursor = 0
    d_by_fi, abs0_by_fi = {}, {}
    shared_fis = []
    for fi, fA in enumerate(files_A):
        off = float(fA["offset"])
        dur = float(fA["duration"])
        n = int(round(dur * fs))
        starts = np.arange(0, max(0, n - win_samples + 1), win_samples, dtype=np.int64)
        ge_loc = (off + starts.astype(np.float64) / fs) + win_sec
        exp_gend_loc_parts.append(ge_loc)
        win_fi_parts.append(np.full(len(starts), fi, dtype=np.int64))
        win_st_parts.append(starts)
        i1 = cursor + len(starts)
        spans[fi] = (cursor, i1)
        cursor = i1
        fn = Path(str(fA["file"])).name
        if fn in clean_by_file:
            cf = clean_by_file[fn]
            abs0_by_fi[fi] = float(cf["abs_start"])
            d_by_fi[fi] = float(cf["abs_start"]) - off
            shared_fis.append(fi)
            if n != int(cf["n_samples"]):
                print(f"    [WARN {p}] n_samples mismatch {fn}: local {n} vs clean {cf['n_samples']}", flush=True)

    exp_gend_loc = np.concatenate(exp_gend_loc_parts)
    win_fi = np.concatenate(win_fi_parts)
    win_st = np.concatenate(win_st_parts)
    keep = np.isin(win_fi, shared_fis)
    ep_gend_all = np.full(len(exp_gend_loc), np.nan, dtype=np.float64)
    for fi in shared_fis:
        i0, i1 = spans[fi]
        gs_ep = abs0_by_fi[fi] + win_st[i0:i1].astype(np.float64) / fs
        ep_gend_all[i0:i1] = gs_ep + win_sec

    t_ep_kept_raw = ep_gend_all[keep]
    order = np.argsort(t_ep_kept_raw, kind="mergesort")
    t_ep_sorted = t_ep_kept_raw[order]
    diffs_sorted = np.diff(t_ep_sorted)
    n_exact_dup = int(np.sum(diffs_sorted == 0.0))
    n_near_dup_1ms = int(np.sum(diffs_sorted < 1e-3)) if len(diffs_sorted) else 0
    pos_diffs = diffs_sorted[diffs_sorted > 0]
    min_pos_diff = float(np.min(pos_diffs)) if len(pos_diffs) else 0.0
    t_ep_u = np.unique(t_ep_sorted)

    # Adjacent legacy file boundary epoch steps (only over shared adjacent legacy files)
    bad_boundaries = []
    n_inv_abs0_adj = 0
    for fi in range(len(files_A) - 1):
        fj = fi + 1
        if fi not in abs0_by_fi or fj not in abs0_by_fi:
            continue
        i0p, i1p = spans[fi]
        i0n, i1n = spans[fj]
        last_ge_prev = float(ep_gend_all[i1p - 1]) if i1p > i0p else float("nan")
        first_ge_next = float(ep_gend_all[i0n]) if i1n > i0n else float("nan")
        if abs0_by_fi[fj] < abs0_by_fi[fi]:
            n_inv_abs0_adj += 1
        if not (first_ge_next > last_ge_prev + 1e-6):
            bad_boundaries.append({
                "prev_file": Path(str(files_A[fi]["file"])).name, "next_file": Path(str(files_A[fj]["file"])).name,
                "abs0_prev": round(abs0_by_fi[fi], 3), "abs0_next": round(abs0_by_fi[fj], 3),
                "last_ge_prev": round(last_ge_prev, 3), "first_ge_next": round(first_ge_next, 3),
                "step_diff_s": round(first_ge_next - last_ge_prev, 3),
            })

    # Load early npz times/is_ictal and patient JSON folds
    pjson = json.loads((Path(schemeA_base) / "pdnet_runs" / f"patient_{p}.json").read_text(encoding="utf-8"))
    folds_j = pjson["folds"]
    max_loc_err = 0.0
    min_ict_mid_frac = 1.0
    a_items = []
    mapped_per_fold = {}
    for f in folds_j:
        k = int(f["heldout"])
        npz_p = Path(schemeA_base) / "pdnet_runs" / f"pdnet_{p}_sz{k:02d}_probs.npz"
        with np.load(npz_p) as z:
            t_loc = np.asarray(z["times"], dtype=np.float64)
            ii = np.asarray(z["is_ictal"], dtype=bool)
        loc_err = float(np.max(np.abs(t_loc - exp_gend_loc))) if len(t_loc) == len(exp_gend_loc) else float("inf")
        max_loc_err = max(max_loc_err, loc_err)
        on_loc, end_loc = float(f["onset"]), float(f["end"])
        host_cands = [fi for fi, fA in enumerate(files_A)
                      if float(fA["offset"]) - 1e-6 <= on_loc < float(fA["offset"]) + float(fA["duration"]) - 1e-6]
        fi_h = host_cands[0] if len(host_cands) == 1 else None
        if fi_h is not None and fi_h in abs0_by_fi:
            on_ep = abs0_by_fi[fi_h] + (on_loc - float(files_A[fi_h]["offset"]))
            end_ep = abs0_by_fi[fi_h] + (end_loc - float(files_A[fi_h]["offset"]))
            a_items.append({"p": p, "k": k, "onset": on_ep, "end": end_ep})
            # Sorted epoch t_ep and corresponding reordered is_ictal (via raw index mapping of kept windows)
            raw_indices_kept = np.flatnonzero(keep)
            ii_ep_sorted = ii[raw_indices_kept][order]
            frac_ict = frac_inside_simple(t_ep_sorted[ii_ep_sorted] - 1.0, all_seiz, 0.05)
            min_ict_mid_frac = min(min_ict_mid_frac, frac_ict)
            t_contained = any((s - 0.02 <= on_ep) and (end_ep <= e + 0.02) for s, e in all_seiz)
            mapped_per_fold[k] = (on_ep, end_ep, fi_h, t_contained, len(host_cands) == 1)
        else:
            mapped_per_fold[k] = (None, None, fi_h, False, len(host_cands) == 1)

    # Load Scheme B fold times from formal run npz directly (pure json/npz, no torch import)
    run_b = Path(pd_b_run_dir).expanduser().resolve()
    b_items = []
    times_B_by_k = {}
    for fj_path in sorted((run_b / "folds").glob(f"{p}_k*.json")):
        fj = json.loads(fj_path.read_text(encoding="utf-8"))
        if fj["patient"] != p:
            continue
        kb = int(fj["heldout"])
        npz_b = Path(fj["npz"])
        if not npz_b.is_file():
            npz_b = run_b / "folds" / f"{p}_k{kb:03d}_probs.npz"
        with np.load(npz_b) as z:
            tb = np.asarray(z["times"], dtype=np.float64)
            on_b, end_b = float(z["onset"]), float(z["end"])
        times_B_by_k[kb] = tb
        b_items.append({"p": p, "k": kb, "onset": on_b, "end": end_b})
    b_items.sort(key=lambda x: x["onset"])
    n_exact_pairs = match_exact_simple(a_items, b_items, tol=1e-3)
    # Unmatched counts via exact pair matching set
    used_a, used_b = set(), set()
    b_sorted = sorted(b_items, key=lambda x: (x["onset"], x["end"], x["k"]))
    a_sorted = sorted(a_items, key=lambda x: (x["onset"], x["end"], x["k"]))
    pairs_k = []
    for ia, a in enumerate(a_sorted):
        cands = [ib for ib, b in enumerate(b_sorted) if ib not in used_b and abs(b["onset"] - a["onset"]) < 1e-3 and abs(b["end"] - a["end"]) < 1e-3]
        if len(cands) == 1:
            ib = cands[0]
            used_b.add(ib)
            pairs_k.append((a["k"], b_sorted[ib]["k"], a["onset"], a["end"]))

    # Per-pair common windows on SORTED UNIQUE t_ep_u vs stB times and target bracket coverage
    min_common_win_pair = None
    min_common_win_target = None
    for ka, kb, on_e, end_e in pairs_k:
        n_cw = common_count_sorted(t_ep_u, times_B_by_k[kb], tol=1e-3)
        # Approximate monitored target coverage using common timestamps inside/near [on_e, end_e]
        in_t = t_ep_u[(t_ep_u >= on_e - 4.0) & (t_ep_u <= end_e + 4.0)]
        lo_b = np.searchsorted(times_B_by_k[kb], in_t - 1e-3, side="left")
        hi_b = np.searchsorted(times_B_by_k[kb], in_t + 1e-3, side="right")
        c_in_t = int(np.sum(hi_b > lo_b))
        min_common_win_pair = n_cw if min_common_win_pair is None else min(min_common_win_pair, n_cw)
        min_common_win_target = c_in_t if min_common_win_target is None else min(min_common_win_target, c_in_t)

    n_target_contained = sum(1 for v in mapped_per_fold.values() if v[3])
    summary = {
        "p": p, "n_files_leg": len(files_A), "n_files_clean": len(meta_C_files), "n_shared_edf": len(shared_fis),
        "n_a_folds": len(folds_j), "n_b_folds": len(b_items), "n_exact_pairs": n_exact_pairs,
        "n_a_unmatched": len(folds_j) - len(pairs_k), "n_b_unmatched": len(b_items) - len(pairs_k),
        "n_target_contained_allseiz": n_target_contained,
        "max_local_recon_err_s": round(max_loc_err, 6), "min_ict_mid_frac": round(min_ict_mid_frac, 6),
        "n_inv_abs0_adj_in_legacy_order": n_inv_abs0_adj,
        "n_bad_epoch_boundaries_in_legacy_order": len(bad_boundaries),
        "n_exact_dup_t_ep": n_exact_dup, "n_near_dup_1ms_t_ep": n_near_dup_1ms,
        "min_pos_diff_t_ep_s": round(min_pos_diff, 4),
        "min_common_win_per_exact_pair": min_common_win_pair,
        "min_common_win_near_target_4s": min_common_win_target,
        "n_global_merged_seiz": len(all_seiz),
    }
    print("  " + json.dumps(summary, ensure_ascii=False), flush=True)
    if bad_boundaries:
        print(f"    [BAD BOUNDARIES {p}] count={len(bad_boundaries)} first6={json.dumps(bad_boundaries[:6], ensure_ascii=False)}", flush=True)
    # Duplicate example file pairs if any exact duplicates in t_ep
    if n_exact_dup > 0:
        # find which files collide at first duplicate timestamp
        dup_mask = np.concatenate(([False], diffs_sorted == 0.0))
        dup_vals = t_ep_sorted[dup_mask][:5].tolist()
        ex = []
        for dv in dup_vals:
            fis_with = sorted({int(win_fi[i]) for i in np.flatnonzero(keep & (np.abs(ep_gend_all - dv) < 1e-6))})
            ex.append({"t_ep": dv, "files": [Path(str(files_A[fi]["file"])).name for fi in fis_with]})
        print(f"    [DUP EXAMPLES {p}] {json.dumps(ex, ensure_ascii=False)}", flush=True)
    # Show host file mapping for first 3 folds to verify order relation
    k_sample = sorted(mapped_per_fold.keys())[:3]
    for kk in k_sample:
        on_e, end_e, fi_h, tc, hu = mapped_per_fold[kk]
        print(f"    [FOLD SAMPLE {p} k={kk}] host_file={Path(str(files_A[fi_h])['file']).name if fi_h is not None else None} on_ep={on_e} end_ep={end_e} contained={tc} host_unique={hu}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--schemeA-base-dir", default=str(Path.home() / "simulation" / "epilepsy_repro_full"))
    ap.add_argument("--pd-b-run-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p05_pdnet" / "main_classbal_eq9"))
    ap.add_argument("--pd-cache", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "pdnet"))
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return

    t0 = time.time()
    print("[META-PROBE] read-only start (no torch import, no files written)", flush=True)
    run_b = Path(args.pd_b_run_dir).expanduser().resolve()
    cr = Path(args.pd_cache).expanduser()
    cfgs = sorted(run_b.glob("run_config_shard*.json"))
    if cfgs:
        c0 = json.loads(cfgs[0].read_text(encoding="utf-8"))
        if "cache_root" in c0:
            cr = Path(c0["cache_root"])
    print(f"[META-PROBE] clean cache root = {cr}", flush=True)

    schemeA_base = Path(args.schemeA_base_dir).expanduser()
    pd_a_dir = schemeA_base / "pdnet_runs"
    patients = sorted(p.name[len("patient_"):-5] for p in pd_a_dir.glob("patient_chb*.json"))
    print(f"[META-PROBE] {len(patients)} patients found: {patients}", flush=True)

    ok_rows = 0
    for p in patients:
        try:
            run_patient(p, schemeA_base, run_b, cr)
            ok_rows += 1
        except Exception as exc:
            import traceback
            print(f"  [PATIENT ERROR {p}] {type(exc).__name__}: {exc}", flush=True)
            traceback.print_exc()
    print(f"\n[META-PROBE] DONE patients_ok={ok_rows}/{len(patients)} in {time.time() - t0:.2f}s. Wrote no files.", flush=True)


if __name__ == "__main__":
    main()
