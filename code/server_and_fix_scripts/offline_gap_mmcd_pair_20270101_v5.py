#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone offline CPU-only rescoring v5: Part 1 (2x2 PD bridge with per-EDF epoch clock mapping) + Part 1b ONLY.

Parts 2 and 3 were executed by offline_gap_mmcd_pair_20270101_v2.py (separate run, separate archive).
This v5 script refuses --parts other than "1" and writes only to new _p1_v5 paths.
Scheme A early streams use a concatenated local clock (sum of EDF durations in filename order, without wall gaps);
v5 maps each window and target to epoch time via exact per-EDF file offsets (clean abs_start minus legacy offset)
matched by EDF basename, then sorts shared windows chronologically by epoch timestamp (handling filename-vs-epoch
inversions such as + supplementary files) with identical row permutations on det/pred/labels, under hard pre-MC checks.

Original module docstring:
Standalone offline CPU-only rescoring for approved review items 2-1, 2-2, 2-3.

Parts:
  1) Common-domain 2x2 bridge: {Scheme A PD probs, Scheme B PD probs} x {strict-start, overlap-exemption}
     on interval-exact matched target pairs and identical common monitored window domain / FA domain,
     with B=5000 dual-scale circular time-shift tests (PD official point & overlap envelope circles).
  1b) Deterministic PD overlap-exemption envelope light-time / ictal-touch exemption wash summary on 98 folds.
  2) RepNet main_v4 MMCD ablation: probability input {pred_mc1 (1 MC-dropout pass), pred_eval (dropout off)}
     x {causal sliding D=2, non-overlap block D=2 (paper Eq.4-6)} at fixed th=0.5, k/n=8/10, refr=1800s
     under C0 and C1, with B=5000 dual-scale point-circle tests; plus C2 alarm-time partition at th=0.5 and th=0.05.
  3) Hetero 75-pair PAIRED difference circular-shift tests: Strategy B vs RepNet-alone (S1_raw and S1_official)
     under shared per-pair / shared per-patient shifts (same shift applied to both streams on every draw).

Never modifies locked scripts, run directories, caches, or previous zip files.
Writes only to a brand-new --out directory (refuses non-empty, created AFTER all pre-MC checks pass)
and a brand-new --zip-out archive (refuses if it already exists).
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
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

LOCK_SHA = {
    "fix_common_20261229.py": "3598b99eeb740f69590a0a1f6a48e240a3ce8d8af56379dd3c7f606e004aeb2c",
    "fix_pdnet_paper_20261229.py": "31fb31adadb581f2eb683266a4f7fe91ac012e9d79faaa015aaa4bca36fd9c4c",
    "fix_pdnet_det_pathA_offline_20261230.py": "156d599e2f8c83e455f6614cb7e5e74a01523b7028d2bbd040e5085c3a001ca0",
    "fix_pdnet_det_overlap_4emit_v2_20261231.py": "fa7655e9996de3936524be5d2f60dd41ff534240450571c70de624a7a451fa1e",
    "fix_repnet_v4_rescore_conventions_20261230.py": "36aaf0db9a2ee4034da7421245211506fa4a4d1c79f7b89be465812d11aea6bf",
    "fix_hetero_repnet_pdnet_clean_20261230.py": "5dbad2c5567b9b1067efe7967fd6880a0d53bb50f7f717d806d964607cb103b1",
    "fix_schemeA_circular_random_v5_20261231.py": "6f96dca67c8567d083ca459b80b8833716c328e654e1e19dbed8227bc4e0aafd",
}


def verify_local_import_pins():
    got_map = {}
    for fn, want in LOCK_SHA.items():
        p = HERE / fn
        if not p.is_file():
            raise RuntimeError(f"missing pinned module file: {p}")
        got = hashlib.sha256(p.read_bytes()).hexdigest()
        if got != want:
            raise RuntimeError(f"pinned SHA256 mismatch for {fn}: got {got} expected {want}")
        got_map[fn] = got
    return got_map


def import_modules():
    verify_local_import_pins()
    import fix_common_20261229 as C
    import fix_pdnet_det_pathA_offline_20261230 as PA
    import fix_pdnet_det_overlap_4emit_v2_20261231 as OV
    import fix_repnet_v4_rescore_conventions_20261230 as R
    import fix_hetero_repnet_pdnet_clean_20261230 as HP
    import fix_schemeA_circular_random_v5_20261231 as V5
    return {"C": C, "PA": PA, "OV": OV, "R": R, "HP": HP, "V5": V5}


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def atomic_write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=_json_default, allow_nan=True) + "\n", encoding="utf-8")
    os.replace(str(tmp), str(path))


def write_csv_strict(path, fieldnames, rows):
    path = Path(path)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fieldnames), extrasaction="ignore", restval="")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fieldnames})


def holm_adjust(ps):
    m = len(ps)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: ps[i])
    adj = [0.0] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * float(ps[idx])
        prev = max(prev, val)
        adj[idx] = min(1.0, prev)
    return adj


def fmt_p(p):
    if p is None or not math.isfinite(float(p)):
        return ""
    p = float(p)
    if p <= (1.0 / 5001.0) + 1e-12 and p >= (1.0 / 5001.0) - 1e-12:
        return f"<={1.0 / 5001.0:.4g}"
    return f"{p:.4g}"


def iv_sec(ivs, C):
    return float(C.interval_hours(ivs) * 3600.0)


def count_close_window_matches(tA, tB, tol=1e-3):
    a = np.asarray(tA, dtype=np.float64)
    b = np.asarray(tB, dtype=np.float64)
    assert len(a) > 0 and len(b) > 0 and np.all(np.diff(a) > 0) and np.all(np.diff(b) > 0)
    lo = np.searchsorted(b, a - float(tol), side="left")
    hi = np.searchsorted(b, a + float(tol), side="right")
    return int(np.sum(hi > lo))


def _point_frac_in_intervals(vals, ivs, tol):
    vals = np.asarray(vals, dtype=np.float64)
    if len(vals) == 0:
        return 1.0, 0
    inside = np.zeros(len(vals), dtype=bool)
    for s, e in ivs:
        inside |= (vals >= float(s) - float(tol)) & (vals <= float(e) + float(tol))
    cnt = int(np.sum(inside))
    return float(cnt) / float(len(vals)), cnt


def load_schemeA_legacy_metas(meta_dir, patients):
    meta_dir = Path(meta_dir).expanduser()
    out = {}
    for p in patients:
        mp = meta_dir / p / "meta.json"
        assert mp.is_file(), f"missing Scheme A legacy meta.json: {mp}"
        m = json.loads(mp.read_text(encoding="utf-8"))
        assert "files" in m and m["files"], ("empty files in legacy meta", str(mp))
        out[p] = m
    return out


def load_clean_meta_by_p(OV, pd_b_run_dir, pd_cache, all_seiz_B, patients):
    run_dir_b = Path(pd_b_run_dir).expanduser().resolve()
    cr = Path(pd_cache).expanduser()
    cfg_files_b = sorted(run_dir_b.glob("run_config_shard*.json"))
    if cfg_files_b:
        c0_b = json.loads(cfg_files_b[0].read_text(encoding="utf-8"))
        if "cache_root" in c0_b:
            cr = Path(c0_b["cache_root"])
    out = {}
    for p in patients:
        m = OV.load_clean_cache_meta(Path(cr) / p)
        a_m = [(float(s), float(e)) for s, e in m["all_global_seizures_abs"]]
        a_b = [(float(s), float(e)) for s, e in all_seiz_B[p]]
        assert len(a_m) == len(a_b) and all(abs(x0 - y0) < 1e-6 and abs(x1 - y1) < 1e-6 for (x0, x1), (y0, y1) in zip(a_m, a_b)), (
            "clean cache root resolved differently from load_formal_pd", p)
        out[p] = m
    return out


def align_schemeA_by_edf_files(streams_A_list, meta_A_by_p, meta_C_by_p, all_seiz_B, b_targets_by_p, C,
                              tol_t=1e-6, tol_iv=0.02):
    """Exact per-EDF-file clock mapping from Scheme A legacy local clock to Scheme B epoch clock.

    Scheme A legacy cache meta.json assigns each EDF file a cumulative offset = sum of durations of preceding
    cached EDFs (wall-clock gaps between EDF files removed). Window end times are gend_local = offset + st/fs + 2.0,
    and fold onset/end are offset + local_s / offset + local_e on that SAME local clock.
    Clean Scheme B cache meta.json gives each EDF basename its epoch abs_start and n_samples; Scheme B windows are
    gend_epoch = abs_start + st/fs + 2.0 on the exact same sample starts st = 0, win_samples, ... within each EDF.
    Therefore within EDF file f, t_epoch = t_local + (abs_start_f - offset_f) for every window and target endpoint.
    Shared windows are sorted chronologically by exact epoch gend (legacy filename order can invert abs_start);
    the same permutation is applied to det/pred/auc_labels/is_ictal/seg_raw. Non-mutating.
    Hard pre-MC gates: exact local times reconstruction, exact n_samples match per shared EDF,
    every mapped target contained in all_seiz_B, and >=99.9% of mapped is_ictal midpoints inside all_seiz_B.
    """
    win_sec = 2.0
    by_a = {}
    for st in streams_A_list:
        by_a.setdefault(st["p"], []).append(st)
    for p in by_a:
        by_a[p].sort(key=lambda st: int(st.get("heldout", st.get("k", 0))))

    aligned = []
    patient_rows = []
    file_rows = []
    skipped_fold_rows = []

    for p in sorted(by_a.keys()):
        assert p in meta_A_by_p and p in meta_C_by_p and p in all_seiz_B, ("missing patient meta", p)
        meta_A = meta_A_by_p[p]
        meta_C = meta_C_by_p[p]
        files_A = meta_A["files"]
        fs = float(meta_A.get("fs", 256.0))
        assert abs(float(meta_C.get("fs", fs)) - fs) < 1e-9 and fs > 0, ("fs mismatch", p)
        win_samples = int(round(win_sec * fs))
        assert abs(win_samples / fs - win_sec) < 1e-12, ("win_samples not 2 s", p, fs)

        clean_by_file = {}
        for cf in meta_C["files"]:
            fn_c = Path(str(cf["file"])).name
            assert fn_c not in clean_by_file, ("duplicate clean file basename", p, fn_c)
            clean_by_file[fn_c] = cf

        exp_gend_parts = []
        win_file_parts = []
        win_sample_parts = []
        file_spans = {}
        cursor = 0
        prev_off = None
        d_by_fi = {}
        abs0_by_fi = {}
        shared_fi = set()
        shared_d_list = []

        for fi, fA in enumerate(files_A):
            off = float(fA["offset"])
            dur = float(fA["duration"])
            if prev_off is not None:
                assert off > prev_off + 1e-6, ("legacy offsets not strictly increasing", p, fi, prev_off, off)
            prev_off = off
            n = int(round(dur * fs))
            starts = np.arange(0, max(0, n - win_samples + 1), win_samples, dtype=np.int64)
            ge_loc = (off + starts.astype(np.float64) / float(fs)) + win_sec
            exp_gend_parts.append(ge_loc)
            win_file_parts.append(np.full(len(starts), fi, dtype=np.int64))
            win_sample_parts.append(starts)
            i0, i1 = cursor, cursor + len(starts)
            file_spans[fi] = (i0, i1)
            cursor = i1

            fn_a = Path(str(fA["file"])).name
            if fn_a in clean_by_file:
                cf = clean_by_file[fn_a]
                abs0_c = float(cf["abs_start"])
                n_c = int(cf["n_samples"])
                assert n_c == n, ("n_samples mismatch between legacy and clean cache for same EDF", p, fn_a, n, n_c)
                shared_fi.add(fi)
                abs0_by_fi[fi] = abs0_c
                d_by_fi[fi] = abs0_c - off
                shared_d_list.append(abs0_c - off)
                file_rows.append({
                    "p": p, "file": fn_a, "legacy_file_index": fi, "offset_local_s": off,
                    "abs_start_epoch_s": abs0_c, "offset_epoch_minus_local_s": abs0_c - off,
                    "duration_s": dur, "n_samples_local": n, "in_clean_cache": 1, "n_windows_local": int(i1 - i0),
                })
            else:
                file_rows.append({
                    "p": p, "file": fn_a, "legacy_file_index": fi, "offset_local_s": off,
                    "abs_start_epoch_s": None, "offset_epoch_minus_local_s": None,
                    "duration_s": dur, "n_samples_local": n, "in_clean_cache": 0, "n_windows_local": int(i1 - i0),
                })

        exp_gend_local = np.concatenate(exp_gend_parts) if exp_gend_parts else np.array([], dtype=np.float64)
        win_file_fi = np.concatenate(win_file_parts) if win_file_parts else np.array([], dtype=np.int64)
        win_sample = np.concatenate(win_sample_parts) if win_sample_parts else np.array([], dtype=np.int64)
        n_win_total = len(exp_gend_local)
        keep_win = np.isin(win_file_fi, sorted(shared_fi))

        ep_gend_all = np.full(n_win_total, np.nan, dtype=np.float64)
        for fi in sorted(shared_fi):
            i0, i1 = file_spans[fi]
            sl_st = win_sample[i0:i1].astype(np.float64)
            gs_ep = abs0_by_fi[fi] + sl_st / float(fs)
            ep_gend_all[i0:i1] = gs_ep + win_sec

        keep_idx_base = np.flatnonzero(keep_win)
        t_ep_base = ep_gend_all[keep_idx_base].astype(np.float64)
        perm_chron = np.argsort(t_ep_base, kind="mergesort")
        keep_idx_sorted = keep_idx_base[perm_chron]
        t_ep_sorted = t_ep_base[perm_chron]
        assert np.all(np.isfinite(t_ep_sorted)) and np.all(np.diff(t_ep_sorted) > 0), (
            "sorted mapped epoch times not strictly increasing (cross-EDF epoch collision)", p)
        n_reordered_win = int(np.sum(keep_idx_sorted != keep_idx_base))
        n_abs0_inv = 0
        prev_sh_fi = None
        for fi in range(len(files_A)):
            if fi not in shared_fi:
                continue
            if prev_sh_fi is not None and abs0_by_fi[fi] < abs0_by_fi[prev_sh_fi] - 1e-6:
                n_abs0_inv += 1
            prev_sh_fi = fi

        a_sts = by_a[p]
        ivs_p = [(float(s), float(e)) for s, e in all_seiz_B[p]]
        assert ivs_p and shared_fi, ("no ictal reference or no shared EDF files", p)

        max_local_recon_err = 0.0
        min_ict_mid_frac = 1.0
        aligned_p = []
        for st in a_sts:
            k = int(st.get("heldout", st.get("k", 0)))
            t_loc = np.asarray(st["times"], dtype=np.float64)
            assert len(t_loc) == n_win_total, ("local times length mismatch vs legacy meta reconstruction", p, k, len(t_loc), n_win_total)
            rec_err = float(np.max(np.abs(t_loc - exp_gend_local))) if n_win_total else 0.0
            max_local_recon_err = max(max_local_recon_err, rec_err)
            assert rec_err <= tol_t, ("local times do not match legacy meta offset model", p, k, rec_err, tol_t)

            on_loc, end_loc = float(st["onset"]), float(st["end"])
            host_cands = [fi for fi, fA in enumerate(files_A)
                          if float(fA["offset"]) - 1e-6 <= on_loc < float(fA["offset"]) + float(fA["duration"]) - 1e-6]
            if len(host_cands) != 1:
                host_cands = [fi for fi, fA in enumerate(files_A)
                              if float(fA["offset"]) - 1e-3 <= on_loc <= float(fA["offset"]) + float(fA["duration"]) + 1e-3]
            assert len(host_cands) == 1, ("ambiguous host EDF for target onset", p, k, on_loc, host_cands)
            fi_h = host_cands[0]
            off_h = float(files_A[fi_h]["offset"])
            dur_h = float(files_A[fi_h]["duration"])
            assert end_loc <= off_h + dur_h + 1e-3, ("target end outside host EDF local span", p, k, end_loc, off_h + dur_h)

            if fi_h not in shared_fi:
                skipped_fold_rows.append({"p": p, "k": k, "onset_local": on_loc, "end_local": end_loc,
                                          "reason": f"host EDF {Path(str(files_A[fi_h]['file'])).name} absent from clean cache"})
                continue

            abs0_h = abs0_by_fi[fi_h]
            on_ep = abs0_h + (on_loc - off_h)
            end_ep = abs0_h + (end_loc - off_h)
            cont_ok = any((s - tol_iv <= on_ep) and (end_ep <= e + tol_iv) for s, e in ivs_p)
            assert cont_ok, ("mapped target not contained in all_seiz_B (clock map wrong)", p, k, on_ep, end_ep, fi_h)

            keep_idx = keep_idx_sorted
            t_ep = t_ep_sorted.copy()
            ns = dict(st)
            ns["times"] = t_ep
            ns["det"] = np.asarray(st["det"])[keep_idx].copy()
            if "pred" in st:
                ns["pred"] = np.asarray(st["pred"])[keep_idx].copy()
            if "auc_labels" in st:
                ns["auc_labels"] = np.asarray(st["auc_labels"])[keep_idx].copy()
            ii_all = np.asarray(st["is_ictal"], dtype=bool)
            assert len(ii_all) == n_win_total, ("is_ictal length mismatch", p, k)
            ii_ep = ii_all[keep_idx].copy()
            ns["is_ictal"] = ii_ep
            ns["onset"] = float(on_ep)
            ns["end"] = float(end_ep)
            ns["onset_local"] = float(on_loc)
            ns["end_local"] = float(end_loc)
            ns["L"] = int(len(t_ep))
            ns["seg_raw"] = win_file_fi[keep_idx].astype(np.int64)
            ns["seg"] = C.contiguous_segment_ids(ns["times"], ns["seg_raw"], expected_dt=2.0)
            ns["step_sec"] = 2.0
            ns["step"] = 2.0
            ns["k"] = int(k)
            ns["p"] = p

            mid_ep = t_ep[ii_ep] - 1.0
            assert len(mid_ep) > 0, ("no is_ictal windows after mapping", p, k)
            ict_frac, _ict_cnt = _point_frac_in_intervals(mid_ep, ivs_p, tol=0.05)
            min_ict_mid_frac = min(min_ict_mid_frac, ict_frac)
            assert ict_frac >= 0.999, ("is_ictal epoch midpoints outside all_seiz_B", p, k, ict_frac)
            aligned_p.append(ns)

        aligned.extend(aligned_p)
        b_items_p = b_targets_by_p.get(p, []) if b_targets_by_p else []
        a_items_p = [{"p": p, "k": int(ns["k"]), "onset": float(ns["onset"]), "end": float(ns["end"])} for ns in aligned_p]
        mp_p, _uma, _umb = match_exact_interval_pairs(a_items_p, b_items_p, tol=1e-3)
        d_min = float(min(shared_d_list)) if shared_d_list else float("nan")
        d_max = float(max(shared_d_list)) if shared_d_list else float("nan")
        patient_rows.append({
            "p": p,
            "n_a_folds_total": int(len(a_sts)),
            "n_a_folds_aligned": int(len(aligned_p)),
            "n_a_folds_skipped_host_not_in_clean": int(len(a_sts) - len(aligned_p)),
            "n_b_folds": int(len(b_items_p)),
            "n_exact_interval_pairs_in_patient": int(len(mp_p)),
            "n_legacy_edf_files": int(len(files_A)),
            "n_shared_edf_files": int(len(shared_fi)),
            "n_local_windows_total": int(n_win_total),
            "n_windows_kept_shared_edf": int(np.sum(keep_win)),
            "n_epoch_reordered_windows": n_reordered_win,
            "n_adjacent_legacy_abs0_inversions": n_abs0_inv,
            "min_file_offset_s": d_min,
            "max_file_offset_s": d_max,
            "file_offset_spread_s": float(d_max - d_min) if shared_d_list else 0.0,
            "max_local_times_reconstruction_err_s": max_local_recon_err,
            "min_ictal_midpoint_in_all_seiz_frac": min_ict_mid_frac,
        })
        print(f"  [Per-EDF clock {p}] folds aligned={len(aligned_p)}/{len(a_sts)} exact_pairs={len(mp_p)} "
              f"shared_EDF={len(shared_fi)}/{len(files_A)} file_offset_spread={d_max - d_min:.1f}s "
              f"local_times_max_err={max_local_recon_err:.2e}s ict_mid_frac_min={min_ict_mid_frac:.6f} "
              f"reordered_win={n_reordered_win} abs0_inv={n_abs0_inv}", flush=True)

    aligned.sort(key=lambda ns: (ns["p"], int(ns["k"])))
    return aligned, patient_rows, file_rows, skipped_fold_rows


def match_exact_interval_pairs(a_items, b_items, tol=1e-3):
    """a_items/b_items: list of dicts with 'p','k','onset','end'. 1-to-1 exact [onset,end] matching per patient."""
    pairs = []
    used_b = set()
    b_sorted = sorted(b_items, key=lambda x: (x["p"], x["onset"], x["k"]))
    for a in sorted(a_items, key=lambda x: (x["p"], x["onset"], x["k"])):
        cands = []
        for b in b_sorted:
            bkey = (b["p"], int(b["k"]))
            if bkey in used_b or b["p"] != a["p"]:
                continue
            if abs(float(b["onset"]) - float(a["onset"])) < tol and abs(float(b["end"]) - float(a["end"])) < tol:
                cands.append(b)
        assert len(cands) <= 1, f"ambiguous exact interval match for {a}: {len(cands)} candidates"
        if len(cands) == 1:
            b = cands[0]
            bkey = (b["p"], int(b["k"]))
            used_b.add(bkey)
            s = 0.5 * (float(a["onset"]) + float(b["onset"]))
            e = 0.5 * (float(a["end"]) + float(b["end"]))
            assert abs(float(a["onset"]) - float(b["onset"])) < tol and abs(float(a["end"]) - float(b["end"])) < tol
            pairs.append({
                "p": a["p"], "ka": int(a["k"]), "kb": int(b["k"]),
                "onset": float(b["onset"]), "end": float(b["end"]),
                "onset_mean": s, "end_mean": e,
            })
    pairs.sort(key=lambda x: (x["p"], x["onset"], x["ka"], x["kb"]))
    a_used = {(m["p"], m["ka"]) for m in pairs}
    b_used = {(m["p"], m["kb"]) for m in pairs}
    assert len(a_used) == len(pairs) and len(b_used) == len(pairs), "fold reused in pair matching"
    a_all = {(x["p"], int(x["k"])) for x in a_items}
    b_all = {(x["p"], int(x["k"])) for x in b_items}
    unmatched_a = sorted(a_all - a_used)
    unmatched_b = sorted(b_all - b_used)
    return pairs, unmatched_a, unmatched_b


def build_common_window_streams(stA, stB, pair, C, tol_t=1e-3):
    """Intersect physical window-end timestamps present in BOTH fold test streams; build identical piece domains."""
    tA = np.asarray(stA["times"], dtype=np.float64)
    tB = np.asarray(stB["times"], dtype=np.float64)
    assert len(tA) > 0 and len(tB) > 0 and np.all(np.diff(tA) > 0) and np.all(np.diff(tB) > 0)
    stepA = float(stA["step_sec"])
    stepB = float(stB["step_sec"])
    assert abs(stepA - 2.0) < 1e-6 and abs(stepB - 2.0) < 1e-6, (stepA, stepB)
    step = 2.0

    idx_a, idx_b = [], []
    i, j = 0, len(tA)
    nA, nB = len(tA), len(tB)
    i, j = 0, 0
    while i < nA and j < nB:
        dt = float(tA[i]) - float(tB[j])
        if abs(dt) <= tol_t:
            idx_a.append(i)
            idx_b.append(j)
            i += 1
            j += 1
        elif dt < 0:
            i += 1
        else:
            j += 1
    assert len(idx_a) >= 20, f"too few common windows ({len(idx_a)}) for pair {pair}"
    times_c = tB[np.asarray(idx_b, dtype=np.int64)].astype(np.float64)
    assert float(np.max(np.abs(tA[np.asarray(idx_a, dtype=np.int64)] - times_c))) <= tol_t
    detA = np.asarray(stA["det"], dtype=np.float64)[np.asarray(idx_a, dtype=np.int64)]
    detB = np.asarray(stB["det"], dtype=np.float64)[np.asarray(idx_b, dtype=np.int64)]
    assert detA.shape == (len(times_c), 11) and detB.shape == (len(times_c), 11)
    assert float(np.max(np.abs(tA[idx_a] - tB[idx_b]))) <= tol_t

    seg_c = np.zeros(len(times_c), dtype=np.int64)
    if len(times_c) > 1:
        seg_c[1:] = np.cumsum(np.diff(times_c) > (step + 1e-4))
    pieces = []
    dom_c = []
    for sid in np.unique(seg_c):
        ts_seg = times_c[seg_c == sid]
        assert np.all(np.diff(ts_seg) <= (step + 1e-4))
        pieces.append((float(ts_seg[0] - step), float(ts_seg[-1])))
    dom_c = C.merge_intervals(pieces, gap=0.0)
    assert len(dom_c) == len(np.unique(seg_c)) >= 1, (len(dom_c), len(np.unique(seg_c)))
    assert interval_ok(dom_c, C)

    s, e = float(pair["onset"]), float(pair["end"])
    st_cA = {"times": times_c, "seg": seg_c, "seg_raw": seg_c, "det": detA,
             "step_sec": step, "step": step, "onset": s, "end": e}
    st_cB = {"times": times_c, "seg": seg_c, "seg_raw": seg_c, "det": detB,
             "step_sec": step, "step": step, "onset": s, "end": e}
    target_iv = [(s, e)]
    mon_target_sec = iv_sec(C.intersect_intervals(dom_c, target_iv), C)
    assert mon_target_sec > 1e-4, f"common domain does not monitor matched target for {pair}: mon_target_sec={mon_target_sec}"
    return st_cA, st_cB, dom_c, mon_target_sec


def interval_ok(ivs, C):
    return len(ivs) > 0 and iv_sec(ivs, C) > 1e-4


def load_schemeA_pd_streams(V5, C, pd_a_dir, expect_folds=101):
    st_list = V5.load_pd_streams(pd_a_dir, int(expect_folds), {})
    seg_sources = {"npz_seg_id": 0, "npz_seg": 0, "time_gap_derived": 0}
    npz_by_key = {}
    for st in st_list:
        p, k = st["p"], int(st["heldout"])
        npz_p = Path(pd_a_dir) / f"pdnet_{p}_sz{k:02d}_probs.npz"
        assert npz_p.is_file(), f"missing Scheme A PD npz: {npz_p}"
        npz_by_key[(p, k)] = str(npz_p)
        with np.load(npz_p) as z:
            if "seg_id" in z.files:
                seg_raw = np.asarray(z["seg_id"], dtype=np.int64)
                seg_sources["npz_seg_id"] += 1
            elif "seg" in z.files:
                seg_raw = np.asarray(z["seg"], dtype=np.int64)
                seg_sources["npz_seg"] += 1
            else:
                seg_raw = np.zeros(len(st["times"]), dtype=np.int64)
                seg_sources["time_gap_derived"] += 1
        st["seg"] = C.contiguous_segment_ids(st["times"], seg_raw, expected_dt=2.0)
        st["step_sec"] = 2.0
        st["step"] = 2.0
        st["k"] = int(k)
    st_list.sort(key=lambda s: (s["p"], int(s["k"])))
    return st_list, seg_sources, npz_by_key


def part1_server_formal_anchors(OV, PA, streams_B, dom_B, all_seiz_B, fold_keys_B, summary_B, per_csv_B):
    cfg = PA.FIXED_CONFIGS[PA.BASE_CI]
    assert cfg["decision"] == "argmax_ictal" and abs(float(cfg["refractory"]) - 30.0) < 1e-6 and abs(float(cfg["thr"]) - 0.5) < 1e-6
    strict_recs, ov_recs = [], []
    for fk in fold_keys_B:
        p, k = fk
        st = streams_B[fk]
        eg = max(float(st["step_sec"]), 2.0)
        ts, m_st = PA.official_det_eval(st, dom_B[fk], all_seiz_B[p], eg, cfg["refractory"], cfg["decision"], cfg["thr"])
        strict_recs.append({"p": p, "k": k, "hit": m_st["hit"], "fa": m_st["fa"], "fh": m_st["fh"], "latency": m_st["latency"]})
        r_ov = OV.eval_overlap_fold(st, dom_B[fk], all_seiz_B[p], "argmax_ictal", 0.5, 30.0, event_gap=eg)
        ov_recs.append({"p": p, "k": k, "hit": r_ov["hit"], "fa": r_ov["fa"], "fh": r_ov["fh"], "latency": r_ov["latency"]})
    s_agg = PA.aggregate_det(strict_recs)
    PA.verify_formal_tieout(s_agg, summary_B, per_csv_B)
    assert int(s_agg["hits"]) == 55 and int(s_agg["total_false_events"]) == 8324
    o_agg = PA.aggregate_det(ov_recs)
    assert int(o_agg["hits"]) == 97 and int(o_agg["total_false_events"]) == 8241
    assert abs(float(o_agg["far_pooled"]) - 8.646106096041617) < 1e-9
    assert abs(float(o_agg["total_false_hours"]) - 953.1458333333334) < 1e-6
    return {
        "formal_B_full98_strict": s_agg,
        "formal_B_full98_overlap": o_agg,
        "strict_recs_full98": strict_recs,
        "ov_recs_full98": ov_recs,
    }


def part1_compute(OV, PA, C, streams_A_list, streams_B, all_seiz_B, n_rep, seed,
                  label_A="Scheme A", label_B="Scheme B", server_anchors=None, min_pairs=50):
    a_items = [{"p": st["p"], "k": int(st.get("k", st.get("heldout", 0))), "onset": float(st["onset"]), "end": float(st["end"])} for st in streams_A_list]
    mapA = {(it["p"], it["k"]): st for it, st in zip(a_items, streams_A_list)}
    b_items = [{"p": p0, "k": int(k0), "onset": float(st["onset"]), "end": float(st["end"])} for (p0, k0), st in streams_B.items()]
    mapB = {(it["p"], it["k"]): st for it, st in zip(b_items, [streams_B[(x["p"], int(x["k"]))] for x in b_items])}

    pairs_all, unmatched_a, unmatched_b = match_exact_interval_pairs(a_items, b_items)
    n_exact_interval_pairs_before_domain_filter = len(pairs_all)
    kept_pairs = []
    skipped_sparse_rows = []
    for pr in pairs_all:
        try:
            build_common_window_streams(mapA[(pr["p"], pr["ka"])], mapB[(pr["p"], pr["kb"])], pr, C)
            kept_pairs.append(pr)
        except AssertionError as exc:
            skipped_sparse_rows.append({"p": pr["p"], "ka": pr["ka"], "kb": pr["kb"], "reason": str(exc)[:180]})
    pairs = kept_pairs
    n_common_pats = len({p["p"] for p in pairs})
    assert len(pairs) >= int(min_pairs), f"too few common-domain pairs after pre-filter between {label_A} and {label_B}: {len(pairs)} (exact interval pairs before filter = {n_exact_interval_pairs_before_domain_filter}, skipped sparse = {len(skipped_sparse_rows)})"
    print(f"  [Part1 domain pre-filter] exact [onset,end] pairs={n_exact_interval_pairs_before_domain_filter}, kept common-domain pairs={len(pairs)}, skipped sparse={len(skipped_sparse_rows)}", flush=True)
    print(f"  [Part1 common matching] matched exact [onset,end] pairs = {len(pairs)} across {n_common_pats} patients; "
          f"unmatched {label_A} folds = {len(unmatched_a)}, unmatched {label_B} folds = {len(unmatched_b)}", flush=True)

    pair_rows = []
    pair_models = {c: [] for c in ("A_strict", "A_overlap", "B_strict", "B_overlap")}
    cell_recs = {c: [] for c in pair_models}

    for pi, pair in enumerate(pairs):
        p = pair["p"]
        stA = mapA[(p, pair["ka"])]
        stB = mapB[(p, pair["kb"])]
        st_cA, st_cB, dom_c, mon_tsec = build_common_window_streams(stA, stB, pair, C)
        all_ict = all_seiz_B[p]
        target_iv = [(pair["onset"], pair["end"])]

        r_ovA = OV.eval_overlap_fold(st_cA, dom_c, all_ict, "argmax_ictal", 0.5, 30.0, event_gap=2.0)
        r_ovB = OV.eval_overlap_fold(st_cB, dom_c, all_ict, "argmax_ictal", 0.5, 30.0, event_gap=2.0)
        ts_stA, m_stA = PA.official_det_eval(st_cA, dom_c, all_ict, 2.0, 30.0, "argmax_ictal", 0.5)
        ts_stB, m_stB = PA.official_det_eval(st_cB, dom_c, all_ict, 2.0, 30.0, "argmax_ictal", 0.5)
        for r_ov, m_st in ((r_ovA, m_stA), (r_ovB, m_stB)):
            assert abs(float(r_ov["fh"]) - float(m_st["fh"])) < 1e-6, "strict vs overlap fh differs on identical common domain"

        for cell, m_st, ts_st in (("A_strict", m_stA, ts_stA), ("B_strict", m_stB, ts_stB)):
            t_ref = float(dom_c[0][0])
            dom_loc = [(float(a) - t_ref, float(b) - t_ref) for a, b in dom_c]
            tgt_loc = [(float(a) - t_ref, float(b) - t_ref) for a, b in target_iv]
            alli_loc = [(float(a) - t_ref, float(b) - t_ref) for a, b in all_ict]
            false_loc = C.subtract_intervals(dom_loc, alli_loc)
            ts_loc = np.asarray(ts_st, dtype=np.float64) - t_ref
            obs_pt = OV._official_point_score(ts_loc, dom_loc, tgt_loc, alli_loc)
            assert bool(obs_pt["hit"]) == bool(m_st["hit"]) and int(obs_pt["fa"]) == int(m_st["fa"]), (
                "local official point score mismatch vs PA official_det_eval", cell, pair, obs_pt, m_st)
            fc = OV.build_pt_circle(dom_loc, tgt_loc, false_loc, ts_loc)
            OV.preverify_pt_circle(fc, int(obs_pt["hit"]), int(obs_pt["fa"]), dom_loc, tgt_loc, alli_loc,
                                   n_rand=12, seed=int(seed) + 100003 * (pi + 1) + (0 if cell == "A_strict" else 7))
            m = {"p": p, "k": pi, "hit": int(obs_pt["hit"]), "fa": int(obs_pt["fa"]), "fh": float(obs_pt["fh"]),
                 "L": fc["L"], "circle": fc}
            pair_models[cell].append(m)
            cell_recs[cell].append({"p": p, "k": pi, "hit": int(obs_pt["hit"]), "fa": int(obs_pt["fa"]),
                                   "fh": float(obs_pt["fh"]), "latency": m_st["latency"]})
            pair_rows.append({"cell": cell, "p": p, "ka": pair["ka"], "kb": pair["kb"], "pair_index": pi,
                              "hit": int(obs_pt["hit"]), "fa": int(obs_pt["fa"]), "fh": float(obs_pt["fh"])})

        for cell, r_ov in (("A_overlap", r_ovA), ("B_overlap", r_ovB)):
            fc = OV.build_ov_circle(r_ov["dom"], r_ov["target_iv"], r_ov["all_ictal"], r_ov["envs_dom"],
                                    ctx=(p, pi, cell))
            OV.preverify_ov_circle(fc, int(r_ov["hit"]), int(r_ov["fa"]), n_rand=24,
                                   seed=int(seed) + 300001 + pi * 131 + (0 if cell == "A_overlap" else 500003))
            fc_slim = {"L": fc["L"], "b_starts": fc["b_starts"], "const_hit": fc["const_hit"], "const_fa": fc["const_fa"]}
            m = {"p": p, "k": pi, "hit": int(r_ov["hit"]), "fa": int(r_ov["fa"]), "fh": float(r_ov["fh"]),
                 "L": fc_slim["L"], "circle": fc_slim}
            pair_models[cell].append(m)
            cell_recs[cell].append({"p": p, "k": pi, "hit": int(r_ov["hit"]), "fa": int(r_ov["fa"]),
                                   "fh": float(r_ov["fh"]), "latency": r_ov["latency"]})
            pair_rows.append({"cell": cell, "p": p, "ka": pair["ka"], "kb": pair["kb"], "pair_index": pi,
                              "hit": int(r_ov["hit"]), "fa": int(r_ov["fa"]), "fh": float(r_ov["fh"])})

    print(f"  [Part1 pre-verify OK] all {len(pairs)} common pairs x 4 cells brute-verified before MC", flush=True)  # noqa

    summary_cells = []
    for ci, cell in enumerate(("A_strict", "A_overlap", "B_strict", "B_overlap")):
        models = pair_models[cell]
        recs = cell_recs[cell]
        agg = PA.aggregate_det(recs)
        mc = OV.run_dual_mc(models, OV._score_ov_circle if "overlap" in cell else OV._score_pt_circle,
                            "hit", "fa", [float(m["fh"]) for m in models], int(n_rep), int(seed) + 700001 + 99991 * ci)
        assert int(mc["obs_h"]) == int(agg["hits"]) and int(mc["obs_fa"]) == int(agg["total_false_events"])
        is_A = cell.startswith("A_")
        summary_cells.append({
            "cell": cell,
            "scheme": label_A if is_A else label_B,
            "criterion": "overlap_exemption" if "overlap" in cell else "strict_start",
            "n_pairs": int(agg["n_folds"]), "n_patients": int(agg["n_patients"]),
            "hits": int(agg["hits"]), "sn_fold_micro": float(agg["sn_fold_micro"]),
            "sn_patient_macro": float(agg["sn_patient_macro"]),
            "total_false_events": int(agg["total_false_events"]),
            "fa_hours": float(agg["total_false_hours"]), "far_pooled": float(agg["far_pooled"]),
            "far_patient_macro": float(agg["far_patient_macro"]),
            "null_exp_hits_fold": float(mc["fold"]["null_exp_hits"]),
            "null_exp_hits_pat": float(mc["patient"]["null_exp_hits"]),
            "null_exp_sn_fold": float(mc["fold"]["null_exp_sn_micro"]),
            "null_exp_sn_pat": float(mc["patient"]["null_exp_sn_micro"]),
            "p_fold": float(mc["fold"]["p_up"]), "p_fold_fmt": mc["fold"]["p_up_fmt"],
            "p_pat": float(mc["patient"]["p_up"]), "p_pat_fmt": mc["patient"]["p_up_fmt"],
            "double_sig_005": int(mc["fold"]["p_up"] < 0.05 and mc["patient"]["p_up"] < 0.05),
            "null_mean_fa_fold": float(mc["fold"]["null_mean_fa"]),
            "null_mean_far_fold": float(mc["fold"]["null_mean_far"]),
        })
        print(f"  [Part1 MC {cell}] hits={agg['hits']}/{agg['n_folds']} ({100*agg['sn_fold_micro']:.2f}%), FA={agg['total_false_events']} "
              f"FAR={agg['far_pooled']:.4f}/h, p={mc['fold']['p_up_fmt']}/{mc['patient']['p_up_fmt']}", flush=True)

    max_fh_diff = 0.0
    for pi in range(len(pairs)):
        h_s_A = cell_recs["A_strict"][pi]["fh"]
        h_o_A = cell_recs["A_overlap"][pi]["fh"]
        h_s_B = cell_recs["B_strict"][pi]["fh"]
        h_o_B = cell_recs["B_overlap"][pi]["fh"]
        assert abs(h_s_A - h_o_A) < 1e-9 and abs(h_s_B - h_o_B) < 1e-9 and abs(h_s_A - h_s_B) < 1e-9
        max_fh_diff = max(max_fh_diff, abs(h_s_A - h_o_A), abs(h_s_B - h_o_B))

    match_rows = [{"pair_index": pi, "p": pair["p"], "ka": pair["ka"], "kb": pair["kb"],
                   "onset": pair["onset"], "end": pair["end"]} for pi, pair in enumerate(pairs)]
    unmatched_rows = ([{"side": label_A, "p": pk[0], "k": pk[1]} for pk in unmatched_a]
                      + [{"side": label_B, "p": pk[0], "k": pk[1]} for pk in unmatched_b])
    return {
        "label_A": label_A, "label_B": label_B,
        "n_matched_pairs": len(pairs), "n_pairs_exact_interval_before_domain_filter": n_exact_interval_pairs_before_domain_filter,
        "n_skipped_sparse_common_domain_pairs": len(skipped_sparse_rows), "n_common_patients": n_common_pats,
        "n_total_A_folds": len(a_items), "n_total_B_folds": len(b_items),
        "n_unmatched_A_folds": len(unmatched_a), "n_unmatched_B_folds": len(unmatched_b),
        "unmatched_A_keys": [list(x) for x in unmatched_a], "unmatched_B_keys": [list(x) for x in unmatched_b],
        "common_domain_rule": "Scheme A local concatenated clock mapped to Scheme B epoch clock per EDF file by exact constant offset (clean abs_start minus legacy offset) matched by EDF basename, then sorted chronologically by epoch window-end time; exact [onset,end] matched target pairs (tol 1e-3 s, endpoints taken from Scheme B); common monitored window timestamps present in BOTH fold test streams (match tol 1e-3 s, times taken from Scheme B); piece ids seg_c split at spacing > 2.0001 s; identical dom_c and identical false_domain (= dom_c minus all_global_seizures_abs) for all 4 cells.",
        "max_fh_diff_across_cells_per_pair_h": max_fh_diff,
        "cells": summary_cells,
        "server_formal_B_full98_anchors": (
            {"strict": {k: v for k, v in server_anchors["formal_B_full98_strict"].items() if k != "per_patient"},
             "overlap": {k: v for k, v in server_anchors["formal_B_full98_overlap"].items() if k != "per_patient"}}
            if server_anchors else None
        ),
        "_tables": {
            "part1_common_2x2_summary.csv": (list(summary_cells[0].keys()), summary_cells),
            "part1_common_per_pair_per_cell.csv": (["cell", "p", "ka", "kb", "pair_index", "hit", "fa", "fh"], pair_rows),
            "part1_matched_pairs.csv": (["pair_index", "p", "ka", "kb", "onset", "end"], match_rows),
            "part1_unmatched_folds.csv": (["side", "p", "k"], unmatched_rows),
            "part1_skipped_sparse_common_pairs.csv": (["p", "ka", "kb", "reason"], skipped_sparse_rows),
        },
    }


def _qstats(vals):
    if not vals:
        return {"n": 0, "mean": None, "std": None, "median": None, "p25": None, "p75": None, "min": None, "max": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(len(arr)), "mean": float(np.mean(arr)), "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(np.median(arr)), "p25": float(np.percentile(arr, 25)), "p75": float(np.percentile(arr, 75)),
        "min": float(np.min(arr)), "max": float(np.max(arr)),
    }


def _len_sec(ivs, C):
    return float(C.interval_hours(ivs) * 3600.0)


def part1b_overlap_light_wash(OV, PA, C, streams_B, dom_B, all_seiz_B, fold_keys_B, server_anchors=True):
    rows = []
    tot_fh_h = 0.0
    tot_fa_strict = 0
    tot_fa_ov = 0
    tot_env_nonict_s = 0.0
    tot_fa_env_nonict_s = 0.0
    tot_ex_env_nonict_s = 0.0
    tot_ex_env_pre_onset_nonict_s = 0.0
    tot_ex_env_nonpre_nonict_s = 0.0

    for fk in fold_keys_B:
        p, k = fk
        st = streams_B[fk]
        dom = dom_B[fk]
        all_ict = all_seiz_B[p]
        ons, end = float(st["onset"]), float(st["end"])
        r = OV.eval_overlap_fold(st, dom, all_ict, "argmax_ictal", 0.5, 30.0, event_gap=2.0)
        _ts, m_st = PA.official_det_eval(st, dom, all_ict, 2.0, 30.0, "argmax_ictal", 0.5)
        fd = r["false_domain"]
        fh_h = float(r["fh"])
        envs = r["envs_dom"]

        sum_env_nonict_s = 0.0
        fa_env_s = 0.0
        ex_env_s = 0.0
        ex_pre_s = 0.0
        ex_after_s = 0.0
        first_hit = None
        for (a, b) in envs:
            e_iv = [(float(a), float(b))]
            ov_t = _len_sec(C.intersect_intervals(e_iv, r["target_iv"]), C)
            ov_i = _len_sec(C.intersect_intervals(e_iv, all_ict), C)
            e_fd = C.intersect_intervals(e_iv, fd)
            e_nonict_s = _len_sec(e_fd, C)
            sum_env_nonict_s += e_nonict_s
            if ov_i <= 1e-6:
                fa_env_s += e_nonict_s
            else:
                ex_env_s += e_nonict_s
                pre_part = [(x0, min(x1, ons)) for (x0, x1) in e_fd if min(x1, ons) > x0]
                pre_s = _len_sec(pre_part, C)
                assert pre_s <= e_nonict_s + 1e-6
                ex_pre_s += pre_s
                ex_after_s += max(0.0, e_nonict_s - pre_s)
            if ov_t > 1e-6 and first_hit is None:
                pre_env_dur = max(0.0, min(float(b), ons) - float(a))
                pre_nonict_s = _len_sec([(x0, min(x1, ons)) for (x0, x1) in e_fd if x0 < ons and min(x1, ons) > x0], C)
                first_hit = (float(a), float(b), float(ons - a), float(pre_env_dur), float(pre_nonict_s))

        u_envs = C.merge_intervals(envs, gap=0.0)
        u_nonict_s = _len_sec(C.intersect_intervals(u_envs, fd), C)
        assert abs(sum_env_nonict_s - u_nonict_s) < 1e-3, ("envelope union non-ictal sum mismatch", fk, sum_env_nonict_s, u_nonict_s)
        assert abs((fa_env_s + ex_env_s) - sum_env_nonict_s) < 1e-6
        assert abs((ex_pre_s + ex_after_s) - ex_env_s) < 1e-6

        tot_fh_h += fh_h
        tot_fa_strict += int(m_st["fa"])
        tot_fa_ov += int(r["fa"])
        tot_env_nonict_s += sum_env_nonict_s
        tot_fa_env_nonict_s += fa_env_s
        tot_ex_env_nonict_s += ex_env_s
        tot_ex_env_pre_onset_nonict_s += ex_pre_s
        tot_ex_env_nonpre_nonict_s += ex_after_s

        rows.append({
            "p": p, "k": k, "strict_hit": int(m_st["hit"]), "strict_fa": int(m_st["fa"]),
            "ov_hit": int(r["hit"]), "ov_fa": int(r["fa"]), "fh_h": fh_h,
            "env_nonict_light_h": sum_env_nonict_s / 3600.0,
            "env_nonict_light_pct_of_fh": (100.0 * sum_env_nonict_s / (fh_h * 3600.0)) if fh_h > 0 else None,
            "exempt_env_nonict_h": ex_env_s / 3600.0, "fa_env_nonict_h": fa_env_s / 3600.0,
            "hit_env_first_pre_dur_s": first_hit[3] if first_hit else None,
            "hit_env_first_lead_start_s": first_hit[2] if first_hit else None,
            "hit_env_first_pre_nonict_s": first_hit[4] if first_hit else None,
        })

    if server_anchors:
        assert tot_fa_strict == 8324 and tot_fa_ov == 8241
    hit_first_dur = [r["hit_env_first_pre_dur_s"] for r in rows if r["hit_env_first_pre_dur_s"] is not None]
    hit_first_lead = [r["hit_env_first_lead_start_s"] for r in rows if r["hit_env_first_lead_start_s"] is not None]
    hit_first_prenon = [r["hit_env_first_pre_nonict_s"] for r in rows if r["hit_env_first_pre_nonict_s"] is not None]
    n_ex = sum(1 for r in rows if r["ov_hit"])

    summary = {
        "definition": "Envelope = [e.t - step, e.t_end]. Non-ictal domain = dom - all_global_seizures_abs (no internal-gap splitting). Non-exempt envelope light fraction = non-ictal seconds covered by all event envelopes divided by non-ictal monitored hours fh (BEFORE ictal-touch FA exemption). Exempt envelopes = envelopes overlapping all_ictal > 1e-6 s (not counted as FA); their non-ictal seconds (and pre-onset part before first merged onset) are explicitly quantified.",
        "n_folds": len(rows), "n_hit_folds_overlap": int(n_ex),
        "strict_fa_count": int(tot_fa_strict), "overlap_fa_count": int(tot_fa_ov),
        "fa_hours_pooled_summed": float(tot_fh_h),
        "non_exempt_envelope_light_hours": tot_env_nonict_s / 3600.0,
        "non_exempt_envelope_light_pct_of_nonictal_domain": 100.0 * (tot_env_nonict_s / 3600.0) / tot_fh_h,
        "non_exempt_envelope_FA_equiv_per_h_if_envelopes_counted": None,
        "fa_envelope_nonictal_hours": tot_fa_env_nonict_s / 3600.0,
        "exempt_envelope_nonictal_hours": tot_ex_env_nonict_s / 3600.0,
        "share_of_nonictal_envelope_hours_exempted_pct": (100.0 * tot_ex_env_nonict_s / tot_env_nonict_s) if tot_env_nonict_s > 0 else None,
        "exempt_envelope_nonictal_pre_first_onset_hours": tot_ex_env_pre_onset_nonict_s / 3600.0,
        "exempt_envelope_nonictal_after_first_onset_hours": tot_ex_env_nonpre_nonict_s / 3600.0,
        "per_hit_fold_first_hit_envelope_pre_onset_duration_s": _qstats(hit_first_dur),
        "per_hit_fold_first_hit_envelope_lead_start_to_onset_s": _qstats(hit_first_lead),
        "per_hit_fold_first_hit_envelope_pre_onset_nonictal_s": _qstats(hit_first_prenon),
        "frac_hit_folds_first_env_pre_nonict_gt_30s": (float(np.mean(np.asarray(hit_first_prenon) > 30.0)) if hit_first_prenon else None),
        "frac_hit_folds_first_env_pre_nonict_gt_60s": (float(np.mean(np.asarray(hit_first_prenon) > 60.0)) if hit_first_prenon else None),
        "frac_hit_folds_first_env_pre_nonict_gt_300s": (float(np.mean(np.asarray(hit_first_prenon) > 300.0)) if hit_first_prenon else None),
    }
    summary.pop("non_exempt_envelope_FA_equiv_per_h_if_envelopes_counted")
    return {
        "summary": summary,
        "_tables": {
            "part1b_pd_overlap_light_per_fold.csv": (list(rows[0].keys()), rows),
        },
    }


def part2_compute_mmcd_ablation(R, C, contexts, summary, n_rep, seed, server_anchors=True):
    mmcd_d = int(summary["mmcd_D"])
    k_pred, n_pred = int(summary["k_of_n"][0]), int(summary["k_of_n"][1])
    mode_fns = {
        "mmcd_causal_mc": lambda st: C.apply_mmcd(st["pred_mc1"], st["seg"], D=mmcd_d, causal=True),
        "mmcd_paper_mc": lambda st: C.apply_mmcd(st["pred_mc1"], st["seg"], D=mmcd_d, causal=False),
        "mmcd_causal_eval": lambda st: C.apply_mmcd(st["pred_eval"], st["seg"], D=mmcd_d, causal=True),
        "mmcd_paper_eval": lambda st: C.apply_mmcd(st["pred_eval"], st["seg"], D=mmcd_d, causal=False),
    }
    mode_desc = {
        "mmcd_causal_mc": "input=pred_mc1 (1 stochastic MC-dropout pass per window, dropout ON); smoothing=causal trailing D=2 window mean",
        "mmcd_paper_mc": "input=pred_mc1 (1 stochastic MC-dropout pass per window, dropout ON); smoothing=non-overlap block D=2 mean broadcast",
        "mmcd_causal_eval": "input=pred_eval (deterministic forward pass with model.eval(), dropout OFF); smoothing=causal trailing D=2 window mean",
        "mmcd_paper_eval": "input=pred_eval (deterministic forward pass with model.eval(), dropout OFF); smoothing=non-overlap block D=2 mean broadcast (original paper Eq.4-6 MMCD)",
    }
    probs_by_mode = {m: {c["key"]: fn(c["st"]) for c in contexts} for m, fn in mode_fns.items()}

    raw_cache = {}
    def get_raw(c, m, thr):
        key = (c["key"], m, round(float(thr), 8))
        if key not in raw_cache:
            raw_cache[key] = R._verify_cond_against_official(
                c["st"], probs_by_mode[m][c["key"]], k_pred, n_pred, float(thr), c["refractory"])
        return raw_cache[key]

    rows_out, jobs_mc_models = [], []
    for m in mode_fns:
        for conv in ("C0", "C1"):
            rows, me_list = [], []
            for c in contexts:
                raw = get_raw(c, m, 0.5)
                met, me = R.score_convention(conv, c, raw)
                row = dict(met)
                row["patient"] = c["p"]
                rows.append(row)
                me_list.append(me)
            obs = R.summarize_fold_metrics(rows)
            if server_anchors and conv == "C0":
                sm = summary["systems"]["fixed"][m]
                assert obs["folds"] == int(sm["folds"])
                assert obs["hits"] == int(sm["hits"]), ("C0 anchor hits mismatch", m, obs["hits"], sm["hits"])
                assert obs["fa_count"] == int(sm["false_events_clean_interictal"]), ("C0 anchor FA mismatch", m)
                assert abs(obs["fa_hours"] - float(sm["false_hours_clean_interictal"])) < 1e-6
                assert abs(obs["sn_patient_macro"] - float(sm["sn_patient_macro"])) < 1e-12
                assert abs(obs["far_patient_macro_per_h"] - float(sm["fpr_patient_macro_per_h"])) < 1e-12
            jobs_mc_models.append((m, conv, obs, me_list))

    # All 8 jobs x 100 folds pre-verified BEFORE any Monte Carlo
    for m, conv, obs, me_list in jobs_mc_models:
        R._verify_point_models(me_list)
    print(f"  [Part2 pre-verify OK] all {len(jobs_mc_models)} jobs x {len(contexts)} folds point circles brute-verified before MC", flush=True)

    for ji, (m, conv, obs, me_list) in enumerate(jobs_mc_models):
        sc, _ = R._make_point_random(me_list, int(n_rep), int(seed) + 4001 * (ji + 1))
        rf, rp = sc["fold"], sc["patient"]
        rows_out.append({
            "mode": m, "criterion": conv, "threshold": 0.5, "k": k_pred, "n": n_pred,
            "refractory_s": float(contexts[0]["refractory"]), "mmcd_D": mmcd_d,
            "definition": mode_desc[m],
            "n_folds": int(obs["n_targets"]), "hits": int(obs["hits"]),
            "sn_fold_micro": float(obs["sn_fold_micro"]), "sn_patient_macro": float(obs["sn_patient_macro"]),
            "clean_fa_count": int(obs["fa_count"]), "fa_hours_clean": float(obs["fa_hours"]),
            "far_pooled_per_h": float(obs["far_pooled_per_h"]), "far_patient_macro_per_h": float(obs["far_patient_macro_per_h"]),
            "state_time_pct_clean_pooled": float(obs["state_time_pct_pooled"]),
            "target_cov_pct_pooled": float(obs["target_cov_pct_pooled"]),
            "null_exp_hits_fold": float(rf["null_expected_hits"]), "null_exp_hits_pat": float(rp["null_expected_hits"]),
            "null_sn_fold": float(rf["null_expected_sn_micro"]), "null_sn_pat": float(rp["null_expected_sn_micro"]),
            "p_fold": float(rf["p_upper_better_than_random"]), "p_fold_fmt": rf["p_upper_formatted"],
            "p_pat": float(rp["p_upper_better_than_random"]), "p_pat_fmt": rp["p_upper_formatted"],
            "double_sig_005": int(rf["p_upper_better_than_random"] < 0.05 and rp["p_upper_better_than_random"] < 0.05),
        })
        print(f"  [Part2 {m}/{conv}] hits={obs['hits']}, FA={obs['fa_count']}, p={rf['p_upper_formatted']}/{rp['p_upper_formatted']}", flush=True)

    # C2 alarm-time exact partition across target window / clean far-interictal fa_iv / non-target SIH blind zone / outside stream_iv
    c2_part_rows = []
    main_m = "mmcd_causal_mc"
    for th, anchor in ((0.5, (79, 90, 0.941998456826649)), (0.05, (87, 243, 3.7823525977540373))):
        rows_c2 = []
        acc = np.zeros(5, dtype=np.float64)  # total, target, clean_fa, sih_blind, outside_stream (seconds)
        for c in contexts:
            raw = get_raw(c, main_m, th)
            met, me = R.score_convention("C2", c, raw)
            row = dict(met)
            row["patient"] = c["p"]
            rows_c2.append(row)
            cond_iv = raw["cond_iv"]
            tot_s = _len_sec(cond_iv, C)
            t_h = _len_sec(C.intersect_intervals(cond_iv, c["P_lab_mon"]), C)
            cf_h = _len_sec(C.intersect_intervals(cond_iv, c["fa_iv"]), C)
            non_target_sih_iv = C.subtract_intervals(c["stream_iv"], C.merge_intervals(c["d_c2"], gap=0.0))
            sih_s = _len_sec(C.intersect_intervals(cond_iv, non_target_sih_iv), C)
            out_s = _len_sec(C.subtract_intervals(cond_iv, C.merge_intervals(c["stream_iv"], gap=0.0)), C)
            assert abs((t_h + cf_h + sih_s + out_s) - tot_s) < 1e-4, ("C2 alarm-time partition sum mismatch", c["key"])
            assert abs(cf_h - float(me["fa_state_sec"])) < 1e-3
            acc += np.array([tot_s, t_h, cf_h, sih_s, out_s], dtype=np.float64)
        obs_c2 = R.summarize_fold_metrics(rows_c2)
        if server_anchors:
            assert obs_c2["hits"] == anchor[0] and obs_c2["fa_count"] == anchor[1], ("C2 clean anchor mismatch", th, obs_c2["hits"], obs_c2["fa_count"])
            assert abs(obs_c2["state_time_pct_pooled"] - anchor[2]) < 1e-9
        tot_s, t_s, cf_s, sih_s, out_s = [float(x) for x in acc]
        c2_part_rows.append({
            "threshold": th, "post_hoc": int(th < 0.5),
            "clean_hits": int(obs_c2["hits"]), "clean_sn_micro": float(obs_c2["sn_fold_micro"]),
            "clean_fa_segments": int(obs_c2["fa_count"]), "clean_far_segments_per_h": float(obs_c2["far_pooled_per_h"]),
            "clean_light_pct_of_fa_iv": float(obs_c2["state_time_pct_pooled"]),
            "total_cond_state_hours": tot_s / 3600.0,
            "target_window_cond_hours": t_s / 3600.0,
            "clean_fa_iv_cond_hours": cf_s / 3600.0,
            "sih_blind_zone_cond_hours": sih_s / 3600.0,
            "outside_stream_cond_hours": out_s / 3600.0,
            "share_of_total_cond_hours_in_target_pct": (100.0 * t_s / tot_s if tot_s > 0 else None),
            "share_of_total_cond_hours_in_clean_fa_iv_pct": (100.0 * cf_s / tot_s if tot_s > 0 else None),
            "share_of_total_cond_hours_in_sih_blind_zone_pct": (100.0 * sih_s / tot_s if tot_s > 0 else None),
            "partition_max_sum_err_s": abs((t_s + cf_s + sih_s + out_s) - tot_s),
        })
        print(f"  [Part2 C2 partition th={th}] clean light={obs_c2['state_time_pct_pooled']:.3f}%, cond hours split target/clean/sih = "
              f"{100*t_s/tot_s:.2f}% / {100*cf_s/tot_s:.2f}% / {100*sih_s/tot_s:.2f}%", flush=True)

    return {
        "mmcd_mode_definitions": mode_desc,
        "official_summary_fixed_tieouts": {
            m: {k: summary["systems"]["fixed"][m][k] for k in ("hits", "false_events_clean_interictal", "false_hours_clean_interictal", "sn_patient_macro", "fpr_patient_macro_per_h")}
            for m in mode_fns if server_anchors and m in summary.get("systems", {}).get("fixed", {})
        },
        "results": rows_out,
        "c2_alarm_time_partition": c2_part_rows,
        "_tables": {
            "part2_mmcd_input_smoothing_ablation.csv": (list(rows_out[0].keys()), rows_out),
            "part2_c2_alarm_time_partition.csv": (list(c2_part_rows[0].keys()), c2_part_rows),
        },
    }


def part3_collect_rows_models(mets_pairs, mods_pairs, p_list):
    """Mirror HP.run_pipeline row assembly: attach patient 'p' and 'pair_key' to each system row."""
    methods = sorted(mets_pairs[0].keys())
    rows_by_m = {m: [] for m in methods}
    models_by_m = {m: [] for m in methods}
    assert len(mets_pairs) == len(mods_pairs) == len(p_list)
    for pi, (mets, mods) in enumerate(zip(mets_pairs, mods_pairs)):
        pk = None
        for m in methods:
            row = dict(mets[m])
            row["p"] = p_list[pi]
            pk = mods[m].get("pair_key", None)
            row["pair_key"] = pk if pk is not None else f"{p_list[pi]}_{pi}"
            assert "p" in row and "gate_duty_pct" in row
            rows_by_m[m].append(row)
            models_by_m[m].append(mods[m])
        assert pk is not None
    return rows_by_m, models_by_m


def part3_verify_and_summarize(HP, rows_by_m, models_by_m, server_anchors=True):
    anchor_totals = {
        "S1_official": (33, 40, 155), "S1_raw": (38, 44, 304), "Strategy_A": (22, 28, 104),
        "Strategy_B": (39, 50, 970), "PD_det_alone": (57, 72, 2017),
    }
    methods = sorted(rows_by_m.keys())
    for m in methods:
        HP.verify_dual_models(models_by_m[m])
    obs_summary = {}
    for m in methods:
        obs = HP.summarize_users(rows_by_m[m])
        assert "per_patient" in obs and math.isfinite(float(obs["far_pooled_per_h"]))
        obs_summary[m] = {k: v for k, v in obs.items() if k != "per_patient"}
        if server_anchors:
            eh, es, efa = anchor_totals[m]
            assert (obs["hit_pre"], obs["hit_sys"], obs["fa"]) == (eh, es, efa), (
                "hetero 75-pair formal anchor mismatch", m, (obs["hit_pre"], obs["hit_sys"], obs["fa"]), (eh, es, efa))
        assert abs(obs["far_pooled_per_h"] - (obs["fa"] / obs["fa_hours"])) < 1e-12
    return obs_summary


def part3_paired_mc(HP, models_by_method, comps, n_rep, seed):
    """Paired circular-shift test: on every draw b, apply the SAME shift d_i to every compared stream on pair i.

    Ring geometry of HP._build_dual_circle depends only on (M, t_pre, t_sys, false_domain), which are identical
    across methods on the same pair; we assert bit-level equality of ring pieces before sampling.
    Scopes:
      - pair: independent uniform phase u_i per pair, shift d_i = u_i * L_i (shared across methods).
      - patient: shared phase u_p per patient across folds of that patient, shift d_i = u_p * L_i (shared across methods).
    Two-sided p reported via conservative doubled one-sided empirical tail: min(1, 2*min(p_up, p_lo)).
    """
    methods = sorted(models_by_method.keys())
    ref_m = "Strategy_B" if "Strategy_B" in models_by_method else methods[0]
    ref_list = models_by_method[ref_m]
    n_items = len(ref_list)
    assert n_items >= 1
    for m in methods:
        ml = models_by_method[m]
        assert len(ml) == n_items
        for i in range(n_items):
            assert ml[i]["pair_key"] == ref_list[i]["pair_key"] and ml[i]["p"] == ref_list[i]["p"]
            f1, f0 = ml[i]["fc"], ref_list[i]["fc"]
            assert abs(float(f1["L"]) - float(f0["L"])) < 1e-9
            assert np.allclose(f1["p_starts"], f0["p_starts"], atol=1e-9, rtol=0.0)
            assert np.array_equal(f1["p_tpre"], f0["p_tpre"])
            assert np.array_equal(f1["p_tsys"], f0["p_tsys"])
            assert np.array_equal(f1["p_fa"], f0["p_fa"])

    pats = sorted({ref_list[i]["p"] for i in range(n_items)})
    pat_cols = [np.array([i for i in range(n_items) if ref_list[i]["p"] == p], dtype=np.int64) for p in pats]
    pmap = {p: idx for idx, p in enumerate(pats)}

    def macro_of(arr2d):
        return np.stack([arr2d[:, cols].mean(axis=1) for cols in pat_cols], axis=1).mean(axis=1)

    out_rows = []
    per_scope_detail = {}
    for si, scope in enumerate(("pair", "patient")):
        rng = np.random.default_rng(int(seed) + 1000003 * si)
        B = int(n_rep)
        if scope == "pair":
            U = rng.random(size=(B, n_items))
        else:
            pu = rng.random(size=(B, len(pats)))
            U = pu[:, [pmap[ref_list[i]["p"]] for i in range(n_items)]]

        # Per-draw totals for each method under shared U
        tot_pre, tot_sys, tot_fa, mac_pre, mac_sys = {}, {}, {}, {}, {}
        for m in methods:
            ml = models_by_method[m]
            hp_mat = np.zeros((B, n_items), dtype=np.int8)
            hs_mat = np.zeros((B, n_items), dtype=np.int8)
            fa_mat = np.zeros((B, n_items), dtype=np.int32)
            chunk = 200
            for b0 in range(0, B, chunk):
                b1 = min(B, b0 + chunk)
                for i in range(n_items):
                    L = float(ml[i]["fc"]["L"])
                    hp, hs, fa = HP._score_dual_circle(ml[i]["fc"], U[b0:b1, i] * L)
                    hp_mat[b0:b1, i] = hp
                    hs_mat[b0:b1, i] = hs
                    fa_mat[b0:b1, i] = fa
            assert np.all(hp_mat >= 0) and np.all(hp_mat <= 1)
            tot_pre[m] = hp_mat.sum(axis=1).astype(np.int64)
            tot_sys[m] = hs_mat.sum(axis=1).astype(np.int64)
            tot_fa[m] = fa_mat.sum(axis=1).astype(np.int64)
            mac_pre[m] = macro_of(hp_mat)
            mac_sys[m] = macro_of(hs_mat)

        # Observed values through the exact same macro/total formulas
        obs_pre_o, obs_sys_o, obs_fa_o = {}, {}, {}
        obs_prem_o, obs_sysm_o = {}, {}
        for m in methods:
            ml = models_by_method[m]
            arr_hp = np.array([[int(ml[i]["hit_pre"]) for i in range(n_items)]], dtype=np.int64)
            arr_hs = np.array([[int(ml[i]["hit_sys"]) for i in range(n_items)]], dtype=np.int64)
            obs_pre_o[m] = int(arr_hp.sum())
            obs_sys_o[m] = int(arr_hs.sum())
            obs_fa_o[m] = int(sum(int(ml[i]["fa"]) for i in range(n_items)))
            obs_prem_o[m] = float(macro_of(arr_hp)[0])
            obs_sysm_o[m] = float(macro_of(arr_hs)[0])

        scope_rows_before = len(out_rows)
        for comp_idx, (mA, mB) in enumerate(comps):
            metrics_spec = [
                ("pre_micro_hits_diff", tot_pre[mA], tot_pre[mB], float(obs_pre_o[mA] - obs_pre_o[mB]), "count"),
                ("sys_micro_hits_diff", tot_sys[mA], tot_sys[mB], float(obs_sys_o[mA] - obs_sys_o[mB]), "count"),
                ("pre_patient_macro_diff", mac_pre[mA], mac_pre[mB], float(obs_prem_o[mA] - obs_prem_o[mB]), "rate"),
                ("sys_patient_macro_diff", mac_sys[mA], mac_sys[mB], float(obs_sysm_o[mA] - obs_sysm_o[mB]), "rate"),
                ("fa_count_diff", tot_fa[mA], tot_fa[mB], float(obs_fa_o[mA] - obs_fa_o[mB]), "count"),
            ]
            for mkey, ta, tb, d_obs, kind in metrics_spec:
                tol = 1e-12 if kind == "rate" else 1e-9
                D = ta - tb
                mean_D = float(np.mean(D))
                assert abs(mean_D - (float(np.mean(ta)) - float(np.mean(tb)))) < 1e-8, "paired mean linearity failed"
                if mA == mB:
                    assert np.all(D == 0.0) and abs(d_obs) < 1e-12
                ge_up = int(np.sum(D >= (d_obs - tol if kind == "rate" else d_obs)))
                ge_lo = int(np.sum(D <= (d_obs + tol if kind == "rate" else d_obs)))
                p_up = (1.0 + ge_up) / float(B + 1)
                p_lo = (1.0 + ge_lo) / float(B + 1)
                p_two = min(1.0, 2.0 * min(p_up, p_lo))
                sd_D = float(np.std(D, ddof=1)) if B > 1 else 0.0
                corr_ab = float(np.corrcoef(ta, tb)[0, 1]) if B > 1 and np.std(ta) > 0 and np.std(tb) > 0 else None
                out_rows.append({
                    "scope": scope, "method_A": mA, "method_B": mB, "comparison": f"{mA} minus {mB}",
                    "metric": mkey, "value_kind": kind,
                    "obs_A": (obs_pre_o if mkey.startswith("pre_micro") else obs_sys_o if mkey.startswith("sys_micro") else obs_prem_o if mkey == "pre_patient_macro_diff" else obs_sysm_o if mkey == "sys_patient_macro_diff" else obs_fa_o)[mA],
                    "obs_B": (obs_pre_o if mkey.startswith("pre_micro") else obs_sys_o if mkey.startswith("sys_micro") else obs_prem_o if mkey == "pre_patient_macro_diff" else obs_sysm_o if mkey == "sys_patient_macro_diff" else obs_fa_o)[mB],
                    "obs_diff": d_obs,
                    "null_mean_A": float(np.mean(ta)), "null_mean_B": float(np.mean(tb)),
                    "null_mean_diff": mean_D, "null_sd_diff": sd_D, "null_se_mean_diff_mc": sd_D / math.sqrt(float(B)),
                    "draw_corr_AB": corr_ab,
                    "ge_up_count": ge_up, "ge_lo_count": ge_lo, "B": int(B),
                    "p_up": float(p_up), "p_lo": float(p_lo), "p_two_doubled": float(p_two),
                    "p_two_fmt": f"{p_two:.4g}", "p_up_fmt": f"{p_up:.4g}",
                    "p_two_holm_within_comparisons": None,
                    "p_two_holm_across_scopes_and_comparisons": None,
                })

        # Holm within metric & scale across the len(comps) comparisons (matched by metric name)
        new_rows = out_rows[scope_rows_before:]
        metrics_names = sorted({r["metric"] for r in new_rows})
        for mk in metrics_names:
            sub_idx = [i for i in range(scope_rows_before, len(out_rows)) if out_rows[i]["metric"] == mk]
            # key by comparison to order deterministically
            sub_idx = sorted(sub_idx, key=lambda i: (out_rows[i]["method_B"]))
            ps = [out_rows[i]["p_two_doubled"] for i in sub_idx]
            hs = holm_adjust(ps)
            for i, hv in zip(sub_idx, hs):
                out_rows[i]["p_two_holm_within_comparisons"] = float(hv)
        # Also conservative Holm across (2 scopes x len(comps)) per metric -> compute after both scopes done later
        per_scope_detail[scope] = {
            "n_pairs": n_items, "B": B,
            "null_pre_hits_mean": {m: float(np.mean(tot_pre[m])) for m in methods},
            "null_sys_hits_mean": {m: float(np.mean(tot_sys[m])) for m in methods},
        }

    # Global Holm across (2 scopes x len(comps)) per metric for extra-conservative reporting
    metrics_names = sorted({r["metric"] for r in out_rows})
    for mk in metrics_names:
        sub_idx = sorted([i for i in range(len(out_rows)) if out_rows[i]["metric"] == mk],
                         key=lambda i: (out_rows[i]["scope"], out_rows[i]["method_B"]))
        hs = holm_adjust([out_rows[i]["p_two_doubled"] for i in sub_idx])
        for i, hv in zip(sub_idx, hs):
            out_rows[i]["p_two_holm_across_scopes_and_comparisons"] = float(hv)

    return {"rows": out_rows, "scopes_detail": per_scope_detail}


def part3_hetero_paired(HP, C, rep_run_dir, pd_run_dir, rep_cache, pd_cache, n_rep, seed, server_anchors=True):
    rep_run, pd_run = Path(rep_run_dir), Path(pd_run_dir)
    rs = json.loads((rep_run / "summary.json").read_text(encoding="utf-8"))
    ps = json.loads((pd_run / "summary.json").read_text(encoding="utf-8"))
    if server_anchors:
        assert int(rs["total_folds"]) == 100 and not rs["allow_partial"], "expect complete RepNet 100-fold main_v4 summary"
        assert int(ps["total_folds"]) == 98 and not ps["allow_partial_pilot_flag"], "expect complete PDNet 98-fold summary"
    lc = rs["label_config"]
    sph_c, sop_c = float(lc["sph_sec"]), float(lc["sop_sec"])
    k_p, n_p = int(rs["k_of_n"][0]), int(rs["k_of_n"][1])
    refr_r = float(rs["refractory_sec"])
    mmcd_d = int(rs["mmcd_D"])
    assert (k_p, n_p) == (8, 10) and abs(refr_r - 1800.0) < 1e-6 and mmcd_d == 2

    rep_pats = list(rs["patients_requested"])
    pd_pats = sorted({str(json.loads(f.read_text(encoding="utf-8"))["patient"]) for f in (pd_run / "folds").glob("*.json")})
    common_pats = sorted(set(rep_pats) & set(pd_pats))
    if server_anchors:
        assert len(common_pats) == 17

    rep_idx = HP.load_fold_index(rep_run, "rep", rep_pats, int(rs["total_folds"]))
    pd_idx = HP.load_fold_index(pd_run, "pd", pd_pats, int(ps["total_folds"]))
    rep_metas = {p: C.load_clean_cache_meta(Path(rep_cache) / p) for p in rep_pats}
    pd_metas = {p: C.load_clean_cache_meta(Path(pd_cache) / p) for p in pd_pats}
    pairs_info = HP.find_strict_pairs(rep_idx, pd_idx, rep_metas, pd_metas, common_pats)
    if server_anchors:
        assert len(pairs_info) == 75, f"expect 75 strict pairs, got {len(pairs_info)}"
        got_pp = {}
        for m in pairs_info:
            got_pp[m["p"]] = got_pp.get(m["p"], 0) + 1
        assert got_pp == HP.AUDIT_EXPECT_PAIRS_PER_PATIENT

    pbs = []
    rep_probs = []
    for i, pi in enumerate(pairs_info):
        rst = HP._load_rep_stream(pi["rep_npz"])
        pst = HP._load_pd_stream(pi["pd_npz"])
        assert abs(rst["win"] - rst["step"]) < 1e-6 and abs(pst["step_sec"] - 2.0) < 1e-6
        pb = HP.build_pair_base(pi, rst, pst, rep_metas[pi["p"]], pd_metas[pi["p"]], sph_c, sop_c)
        pb["idx"] = i
        pbs.append(pb)
        rep_probs.append(C.apply_mmcd(rst["pred_mc1"], rst["seg"], D=mmcd_d, causal=True))

    thr_r, gate_sec = 0.5, 1800.0
    mets_pairs, mods_pairs = [], []
    for pb, rp_arr in zip(pbs, rep_probs):
        mets, mods = HP.run_gating_for_pair(pb, rp_arr, k_p, n_p, thr_r, refr_r, gate_sec, sph_c)
        mets_pairs.append(mets)
        mods_pairs.append(mods)
    rows_by_m, models_by_m = part3_collect_rows_models(mets_pairs, mods_pairs, [pb["p"] for pb in pbs])
    obs_summary = part3_verify_and_summarize(HP, rows_by_m, models_by_m, server_anchors=server_anchors)
    methods = tuple(sorted(rows_by_m.keys()))

    comps = [("Strategy_B", "S1_raw"), ("Strategy_B", "S1_official")]
    paired = part3_paired_mc(HP, models_by_method= {m: models_by_m[m] for m in methods}, comps=comps, n_rep=n_rep, seed=seed)
    rows = paired["rows"]
    print("  [Part3 pre-verify & MC OK] paired shift tests completed on", len(pbs), "strict pairs", flush=True)
    return {
        "design": "Shared-shift paired circular time-shift test on common monitored domain M_k and common false_domain_k of the 75 strict interval-exact pairs. On every draw b, both streams are shifted by the SAME d_i on pair i; patient scale shares phase u_p across folds of patient p for BOTH streams. Observed difference compared with null distribution of paired differences. p_up/p_lo are one-sided (1+count)/(B+1); p_two_doubled = min(1, 2*min(p_up, p_lo)); Holm columns adjust p_two across stated families.",
        "gate_params": {"threshold": thr_r, "G_sec": gate_sec, "k": k_p, "n": n_p, "refr_r_s": refr_r, "MMCD_D": mmcd_d, "rmode": "causal MMCD (pred_mc1, D=2)"},
        "n_pairs": len(pbs), "n_unobservable_pre_pairs": int(sum(1 for pb in pbs if pb["pre_mon_h"] <= 0.0)),
        "observed_systems_75": obs_summary,
        "paired_scopes_detail": paired["scopes_detail"],
        "paired_comparisons": rows,
        "_tables": {
            "part3_hetero_paired_differences.csv": (list(rows[0].keys()), rows),
            "part3_hetero_observed_systems.csv": (
                ["system"] + [k for k in next(iter(obs_summary.values())).keys()],
                [{"system": m, **obs_summary[m]} for m in methods],
            ),
        },
    }


def _strip_tables(d):
    return {k: v for k, v in d.items() if k != "_tables"}


def build_summary_md(res):
    L = []
    L.append("# Offline gap / MMCD / paired-test summary (offline pure-CPU rescoring)\n")
    L.append(f"- Seed = {res['params']['seed']}, B = {res['params']['n_rep']} (where MC enabled). Script SHA-256 = `{res['script_sha256']}`.\n")
    L.append("- This archive uses NEW standalone code and writes only to its own new out directory. Locked scripts, run dirs, caches and old zips were not modified.\n")
    L.append("- Interpretation guardrails: p values on saved probabilities test phase-locking under the stated conditional null model; they do NOT remove training-test overlap or lookahead bias in Scheme A original protocol, and do NOT make an oracle offline gate causally deployable. Pooled FA hour denominators across folds sum per-fold model evaluation hours (overlapping physical clock time counted more than once).\n")

    if "part1" in res:
        p1 = res["part1"]
        L.append("\n## Part 1 — Common-domain 2x2 PD bridge (same matched target pairs, same common window/FA domain, same fh)\n")
        L.append(f"- Matched exact [onset,end] pairs: **{p1['n_matched_pairs']}** across {p1['n_common_patients']} patients "
                 f"(unmatched {p1['label_A']} folds = {p1['n_unmatched_A_folds']}, unmatched {p1['label_B']} folds = {p1['n_unmatched_B_folds']}; see `part1_unmatched_folds.csv`).\n")
        L.append("- Rule: " + p1["common_domain_rule"] + "\n")
        if "part1_clock_alignment" in res:
            ca = res["part1_clock_alignment"]
            n_al = sum(int(r["n_a_folds_aligned"]) for r in ca["per_patient"])
            L.append(f"- Per-EDF clock mapping aligned A folds = {n_al} (skipped host-missing folds = {ca['n_skipped_clock_folds']}); see `part1_clock_alignment.csv` and `part1_edf_file_offsets.csv`.\n")
        L.append(f"- Exact [onset,end] pairs before common-domain filter = {p1.get('n_pairs_exact_interval_before_domain_filter', p1['n_matched_pairs'])}; skipped sparse common-domain pairs = {p1.get('n_skipped_sparse_common_domain_pairs', 0)}.\n")
        L.append("| Cell | Scheme | Criterion | n | Sn micro | Sn macro | FA | FA hours | FAR pooled/h | Null hits (fold/pat) | p (fold/pat) | Dual sig |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
        for c in p1["cells"]:
            L.append(f"| {c['cell']} | {c['scheme']} | {c['criterion']} | {c['n_pairs']} | {100*c['sn_fold_micro']:.2f}% | {100*c['sn_patient_macro']:.2f}% | "
                     f"{c['total_false_events']} | {c['fa_hours']:.4f} | {c['far_pooled']:.4f} | {c['null_exp_hits_fold']:.2f}/{c['null_exp_hits_pat']:.2f} | "
                     f"{c['p_fold_fmt']}/{c['p_pat_fmt']} | {c['double_sig_005']} |")

    if "part1b" in res:
        s = res["part1b"]["summary"]
        L.append("\n## Part 1b — PD overlap-exemption envelope light-time and exemption wash (full 98 folds)\n")
        L.append(f"- Strict FA count = {s['strict_fa_count']}, overlap FA count = {s['overlap_fa_count']}, non-ictal denominator (summed fold hours) = {s['fa_hours_pooled_summed']:.4f} h.\n")
        L.append(f"- Non-exempt envelope light fraction of non-ictal domain (before ictal-touch exemption) = **{s['non_exempt_envelope_light_pct_of_nonictal_domain']:.2f}%** "
                 f"({s['non_exempt_envelope_light_hours']:.3f} h of envelope non-ictal coverage).\n")
        L.append(f"- Of non-ictal envelope hours, **{s['share_of_nonictal_envelope_hours_exempted_pct']:.2f}%** are in ictal-touch-exempt envelopes "
                 f"({s['exempt_envelope_nonictal_hours']:.3f} h) vs non-exempt FA envelopes ({s['fa_envelope_nonictal_hours']:.3f} h). "
                 f"Within exempt envelopes, {s['exempt_envelope_nonictal_pre_first_onset_hours']:.3f} h lie before first onset and {s['exempt_envelope_nonictal_after_first_onset_hours']:.3f} h after it.\n")
        q = s["per_hit_fold_first_hit_envelope_pre_onset_nonictal_s"]
        L.append(f"- First hit envelope non-ictal pre-onset seconds per hit fold (n={q['n']}): median {q['median']}, IQR [{q['p25']}, {q['p75']}], mean {q['mean']:.2f}; "
                 f"fraction >30s = {s['frac_hit_folds_first_env_pre_nonict_gt_30s']}, >60s = {s['frac_hit_folds_first_env_pre_nonict_gt_60s']}, >300s = {s['frac_hit_folds_first_env_pre_nonict_gt_300s']}.\n")

    if "part2" in res:
        p2 = res["part2"]
        L.append("\n## Part 2 — MMCD input/smoothing ablation at fixed th=0.5 (k=8/n=10, refr=1800 s)\n")
        L.append("- Note: `mmcd_causal_mc` and `mmcd_paper_mc` use `pred_mc1` (one MC-dropout stochastic pass per window, dropout ON); `mmcd_causal_eval` and `mmcd_paper_eval` use `pred_eval` (dropout OFF). None of these equals `MCD T=5` cascaded into MMCD.\n")
        L.append("| Mode | Criterion | Hits | Sn micro | Clean FA | FAR pool/h | Null hits (fold/pat) | p (fold/pat) | Dual sig |\n|---|---|---|---|---|---|---|---|---|")
        for r in p2["results"]:
            L.append(f"| {r['mode']} | {r['criterion']} | {r['hits']}/{r['n_folds']} | {100*r['sn_fold_micro']:.2f}% | {r['clean_fa_count']} | "
                     f"{r['far_pooled_per_h']:.4f} | {r['null_exp_hits_fold']:.2f}/{r['null_exp_hits_pat']:.2f} | {r['p_fold_fmt']}/{r['p_pat_fmt']} | {r['double_sig_005']} |")
        L.append("\n### Part 2 C2 alarm-state time partition (exact disjoint domain hours decomposition)\n")
        L.append("| th | Clean hits | Clean FA seg | Clean light % (fa_iv) | Cond hours target/clean/SIH-blind/out | Share of cond hours target/clean/SIH-blind |\n|---|---|---|---|---|---|")
        for r in p2["c2_alarm_time_partition"]:
            L.append(f"| {r['threshold']} | {r['clean_hits']} | {r['clean_fa_segments']} | {r['clean_light_pct_of_fa_iv']:.3f}% | "
                     f"{r['target_window_cond_hours']:.2f}/{r['clean_fa_iv_cond_hours']:.2f}/{r['sih_blind_zone_cond_hours']:.2f}/{r['outside_stream_cond_hours']:.4f} h | "
                     f"{r['share_of_total_cond_hours_in_target_pct']:.2f}% / {r['share_of_total_cond_hours_in_clean_fa_iv_pct']:.2f}% / {r['share_of_total_cond_hours_in_sih_blind_zone_pct']:.2f}% |")

    if "part3" in res:
        p3 = res["part3"]
        L.append("\n## Part 3 — Hetero 75-pair PAIRED difference tests (Strategy B minus RepNet-alone under shared shifts)\n")
        L.append("- Same shift d_i on pair i applied simultaneously to both streams on every draw. Two-sided p = min(1, 2*min(p_up, p_lo)); Holm columns adjust these two-sided p's over stated families.\n")
        L.append("| Comparison | Scope | Metric | Obs A | Obs B | Obs diff | Null mean diff | p_two | Holm (within metric/scope) | Holm (across scopes & comps) |\n|---|---|---|---|---|---|---|---|---|---|")
        for r in p3["paired_comparisons"]:
            L.append(f"| {r['comparison']} | {r['scope']} | {r['metric']} | {r['obs_A']:.4g} | {r['obs_B']:.4g} | {r['obs_diff']:.4g} | "
                     f"{r['null_mean_diff']:.4g} | {r['p_two_fmt']} | {r['p_two_holm_within_comparisons']:.4g} | {r['p_two_holm_across_scopes_and_comparisons']:.4g} |")
    return "\n".join(L) + "\n"


def run_server(args):
    t0 = time.time()
    out_dir = Path(args.out).expanduser().resolve()
    zip_out = Path(args.zip_out).expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"--out exists and is non-empty (refusing overwrite): {out_dir}")
    if zip_out.exists():
        raise FileExistsError(f"--zip-out already exists (refusing overwrite): {zip_out}")

    req_parts = set(args.parts.split(",")) if args.parts != "all" else {"1", "2", "3"}
    assert req_parts == {"1"}, f"This v5 revision executes Part 1 and Part 1b ONLY (Parts 2 and 3 belong to the v2 run); got parts={args.parts}"
    mods = import_modules()
    C, PA, OV, R, HP, V5 = mods["C"], mods["PA"], mods["OV"], mods["R"], mods["HP"], mods["V5"]
    script_path = Path(__file__).resolve()
    script_sha = hashlib.sha256(script_path.read_bytes()).hexdigest()
    n_rep, seed = int(args.n_rep), int(args.seed)

    res = {
        "script_sha256": script_sha,
        "params": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "pinned_modules_sha256": {fn: hashlib.sha256((HERE / fn).read_bytes()).hexdigest() for fn in LOCK_SHA},
        "n_rep": n_rep, "seed": seed,
    }

    # ---------- Load & pre-verify Part 1 ----------
    if args.parts in ("all", "1") or "1" in args.parts.split(","):
        print("[Part 1] loading formal Scheme B PD streams and running full-domain formal tie-outs...", flush=True)
        summary_B, per_csv_B, streams_B, dom_B, all_seiz_B, fold_keys_B = OV.load_formal_pd(args.pd_b_run_dir, args.pd_cache)
        anchors1 = part1_server_formal_anchors(OV, PA, streams_B, dom_B, all_seiz_B, fold_keys_B, summary_B, per_csv_B)
        print("[Part 1] formal Scheme B strict (55/98, FA 8324) & overlap (97/98, FA 8241) anchors PASSED.", flush=True)
        pd_a_dir = Path(args.schemeA_base_dir).expanduser() / "pdnet_runs"
        streams_A, seg_sources, _npz_map = load_schemeA_pd_streams(V5, C, pd_a_dir, 101)
        print(f"[Part 1] loaded Scheme A PD streams ({len(streams_A)} folds) from {pd_a_dir}; seg sources = {seg_sources}", flush=True)
        res["part1_seg_source_counts"] = seg_sources
        meta_dir = Path(args.schemeA_meta_dir).expanduser() if args.schemeA_meta_dir else (Path(args.schemeA_base_dir).expanduser() / "pdnet")
        pats_sorted = sorted({st["p"] for st in streams_A})
        meta_A_by_p = load_schemeA_legacy_metas(meta_dir, pats_sorted)
        meta_C_by_p = load_clean_meta_by_p(OV, args.pd_b_run_dir, args.pd_cache, all_seiz_B, pats_sorted)
        print(f"[Part 1] loaded legacy Scheme A metas from {meta_dir} and clean cache metas; mapping per-EDF file offsets...", flush=True)
        b_targets_by_p = {}
        for (p0, k0), stB0 in streams_B.items():
            b_targets_by_p.setdefault(p0, []).append({"p": p0, "k": int(k0), "onset": float(stB0["onset"]), "end": float(stB0["end"])})
        streams_A_aligned, clock_rows, file_clock_rows, skipped_clock_rows = align_schemeA_by_edf_files(
            streams_A, meta_A_by_p, meta_C_by_p, all_seiz_B, b_targets_by_p, C)
        assert len(streams_A_aligned) == 101 and len(skipped_clock_rows) == 0, (
            "expected all 101 Scheme A folds mapped to clean-cached host EDFs", len(streams_A_aligned), len(skipped_clock_rows))
        assert sum(int(r["n_exact_interval_pairs_in_patient"]) for r in clock_rows) == 95, (
            "exact interval pair total anchor mismatch (expected 95 measured)",
            [(r["p"], r["n_exact_interval_pairs_in_patient"]) for r in clock_rows])
        print(f"[Part 1] per-EDF clock mapping PASSED: aligned A folds={len(streams_A_aligned)}/{len(streams_A)}, "
              f"skipped host-missing folds={len(skipped_clock_rows)}, "
              f"sum exact interval pairs={sum(int(r['n_exact_interval_pairs_in_patient']) for r in clock_rows)}", flush=True)
        res["part1_clock_alignment"] = {
            "rule": "Per-EDF-file exact offset (epoch minus local) = clean cache abs_start minus legacy cumulative offset, matched by EDF basename; window epoch gend = abs_start + st/fs + 2.0 s and fold epoch onset/end = host abs_start + (local onset/end - legacy offset); shared windows sorted chronologically by exact epoch gend with identical permutation applied to det/pred/labels (legacy filename order has abs_start inversions on chb02 and chb03). Pre-MC gates: local times reconstruction <1e-6 s, n_samples equality per shared EDF, strictly increasing sorted epoch times with no duplicates, 100% target containment in all_global_seizures_abs, >=99.9% is_ictal midpoint containment, 101 aligned folds and 95 exact pairs anchors.",
            "schemeA_legacy_meta_dir": str(meta_dir.resolve()),
            "n_skipped_clock_folds": len(skipped_clock_rows),
            "per_patient": clock_rows,
            "skipped_folds": skipped_clock_rows,
        }
        p1 = part1_compute(OV, PA, C, streams_A_aligned, streams_B, all_seiz_B, n_rep, seed,
                           label_A="Scheme A (pdnet_runs)", label_B="Scheme B (main_classbal_eq9)",
                           server_anchors=anchors1, min_pairs=50)
        assert int(p1["n_pairs_exact_interval_before_domain_filter"]) == sum(int(r["n_exact_interval_pairs_in_patient"]) for r in clock_rows)
        assert int(p1["n_matched_pairs"]) <= int(p1["n_pairs_exact_interval_before_domain_filter"])
        p1b = part1b_overlap_light_wash(OV, PA, C, streams_B, dom_B, all_seiz_B, fold_keys_B, server_anchors=True)
        p1["_tables"]["part1_clock_alignment.csv"] = (list(clock_rows[0].keys()), clock_rows)
        p1["_tables"]["part1_edf_file_offsets.csv"] = (list(file_clock_rows[0].keys()), file_clock_rows)
        p1["_tables"]["part1_skipped_clock_folds.csv"] = (["p", "k", "onset_local", "end_local", "reason"], skipped_clock_rows)
        res["part1"] = p1
        res["part1b"] = p1b
        # Free heavy PD npz arrays from Part 1 only after Part 1 and Part 1b finished (memory hygiene)
        del streams_A, streams_B

    # ---------- Load & pre-verify Part 2 ----------
    if args.parts in ("all", "2") or "2" in args.parts.split(","):
        print("[Part 2] loading RepNet main_v4 guarded contexts and scoring 4 MMCD modes...", flush=True)
        rep_b_run = Path(args.rep_b_run_dir).expanduser().resolve()
        summary_r = json.loads((rep_b_run / "summary.json").read_text(encoding="utf-8"))
        contexts, _folds_by_p, _meta = R.build_fold_contexts(summary_r, rep_b_run, str(args.rep_cache), 100)
        res["part2"] = part2_compute_mmcd_ablation(R, C, contexts, summary_r, n_rep, seed, server_anchors=True)
        del contexts

    # ---------- Load & pre-verify Part 3 ----------
    if args.parts in ("all", "3") or "3" in args.parts.split(","):
        print("[Part 3] loading hetero 75 strict pairs, verifying circles and running paired MC...", flush=True)
        res["part3"] = part3_hetero_paired(
            HP, C, args.rep_b_run_dir, args.pd_b_run_dir, args.rep_cache, args.pd_cache,
            n_rep, seed, server_anchors=True)

    # ---------- Publish outputs ONLY after all computations & anchors succeeded ----------
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    if out_dir.exists():
        assert not any(out_dir.iterdir()), f"--out became non-empty during run: {out_dir}"
        out_dir.rmdir()
    out_dir.mkdir(parents=True, exist_ok=False)

    written = []
    for part_key in ("part1", "part1b", "part2", "part3"):
        if part_key not in res:
            continue
        tbls = res[part_key].get("_tables", {})
        for fname, (fields, rows) in tbls.items():
            fp = out_dir / fname
            write_csv_strict(fp, fields, rows)
            written.append(fp)
    summary_json = {k: _strip_tables(v) if isinstance(v, dict) and "_tables" in v else v for k, v in res.items()}
    jp = out_dir / "offline_gap_mmcd_pair_summary.json"
    atomic_write_json(jp, summary_json)
    written.append(jp)
    mp = out_dir / "SUMMARY.md"
    mp.write_text(build_summary_md(res), encoding="utf-8")
    written.append(mp)

    # Self-source copy into archive for full provenance (source copy in out dir as .py record)
    src_copy = out_dir / (script_path.name + ".txt")
    src_copy.write_text(script_path.read_text(encoding="utf-8"), encoding="utf-8")
    written.append(src_copy)

    manifest = {}
    for fp in sorted(written):
        manifest[fp.name] = hashlib.sha256(fp.read_bytes()).hexdigest()
    manifest_path = out_dir / "sha256_manifest.json"
    atomic_write_json(manifest_path, manifest)
    written.append(manifest_path)

    zip_out.parent.mkdir(parents=True, exist_ok=True)
    zip_tmp = Path(str(zip_out) + ".tmp")
    if zip_tmp.exists():
        zip_tmp.unlink()
    with zipfile.ZipFile(zip_tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(written):
            zf.write(str(fp), arcname=fp.name)
    with zipfile.ZipFile(zip_tmp) as zf:
        assert zf.testzip() is None, "zip CRC test failed"
    os.replace(str(zip_tmp), str(zip_out))
    zip_sha = hashlib.sha256(zip_out.read_bytes()).hexdigest()

    print("\n================ ALL PARTS COMPLETED & ARCHIVED ================", flush=True)
    print(f"OUT_DIR={out_dir}")
    print(f"ZIP_OUT={zip_out}")
    print(f"ZIP_BYTES={zip_out.stat().st_size}")
    print(f"ZIP_SHA256={zip_sha}")
    print(f"ELAPSED_SEC={time.time() - t0:.2f}")
    print("STATUS=OK")


def _syn_pd_st(s, e, seed, drop_mod=7):
    t0 = float(s) - 9000.0
    grid = np.arange(t0, float(e) + 6000.0, 2.0, dtype=np.float64)
    keep = np.ones(len(grid), dtype=bool)
    # A few physical block gaps (like whole interictal blocks / files); different seeds drop different whole blocks.
    shift = (int(seed) % 5) * 300.0
    keep[(grid > s - 5600.0 + shift) & (grid < s - 5400.0 + shift)] = False
    keep[(grid > s + 3200.0 + shift) & (grid < s + 3400.0 + shift)] = False
    times = grid[keep]
    n = len(times)
    det = np.tile(np.array([0.2, 0.05, 0.05, 0.05, 0.12, 0.12, 0.12, 0.05, 0.05, 0.05, 0.12]), (n, 1)).astype(np.float64)
    # Ictal burst starting 20 s before onset to 100 s after onset
    m_ict = (times >= s - 20.0) & (times <= e + 40.0)
    det[m_ict, 4] = 0.9
    # Pre-onset burst near s-120s that touches ictal only via long envelope? Add clean far-interictal false burst at s-6000s
    m_fa = (times >= s - 6300.0) & (times <= s - 6230.0)
    det[m_fa, 5] = 0.85
    seg = np.zeros(n, dtype=np.int64)
    if n > 1:
        seg[1:] = np.cumsum(np.diff(times) > 2.0 + 1e-4)
    return {"times": times, "seg": seg, "seg_raw": seg, "det": det, "step_sec": 2.0, "step": 2.0, "onset": float(s), "end": float(e)}


def _syn_rep_st(s, e, seed):
    rng = np.random.default_rng(int(seed))
    t0 = float(s) - 100000.0
    grid = np.arange(t0, float(s) + 30000.0, 15.0, dtype=np.float64)
    keep = np.ones(len(grid), dtype=bool)
    keep[(grid > s - 50000) & (grid < s - 49900)] = False
    keep[(grid > s - 20000) & (grid < s - 19860)] = False
    times = grid[keep]
    n = len(times)
    seg = np.zeros(n, dtype=np.int64)
    if n > 1:
        seg[1:] = np.cumsum(np.diff(times) > 15.0 + 1e-4)
    base_p = np.full(n, 0.05, dtype=np.float64)
    # Pre-ictal hump inside [-30min, -5min] = [s-1800, s-300]
    m_pre = (times >= s - 1750.0) & (times <= s - 500.0)
    base_p[m_pre] = 0.85
    # Background false-positive hump in far clean region
    m_fp = (times >= s - 60000.0) & (times <= s - 59200.0)
    base_p[m_fp] = 0.88
    p_eval = base_p
    p_mc1 = np.clip(base_p + rng.normal(0.0, 0.08, size=n), 0.01, 0.99)
    p_mcd = np.clip(0.5 * base_p + 0.5 * np.roll(base_p, 1), 0.01, 0.99)
    return {
        "times": times, "t_start": times - 15.0, "win": 15.0, "step": 15.0, "seg": seg, "pred_label": np.zeros(n, dtype=np.int8),
        "pred_eval": p_eval, "pred_mc1": p_mc1, "pred_mcd": p_mcd, "onset": float(s), "end": float(e),
    }


def _syn_fctx_from_st(st, C, R, sih_c=14400.0, sph_c=300.0, sop_c=1800.0, k_p=8, n_p=10, refr=1800.0):
    merge_touching = R.merge_touching
    merge_intervals = C.merge_intervals
    intersect_intervals = C.intersect_intervals
    subtract_intervals = C.subtract_intervals
    p, k, s_k = st["p"], int(st["k"]), float(st["onset"])
    stream_iv = merge_touching(list(zip(st["t_start"].tolist(), st["times"].tolist())))
    fa_iv = subtract_intervals(stream_iv, merge_touching([(s - sih_c, e + sih_c) for s, e in st["seiz_all"]]))
    P_old = [(s_k - sop_c, s_k - sph_c)]
    P_lab = [(s_k - sph_c - sop_c, s_k - sph_c)]
    d_old = merge_touching(intersect_intervals(stream_iv, P_old) + fa_iv)
    d_lab = merge_touching(intersect_intervals(stream_iv, P_lab) + fa_iv)
    P_old_mon = intersect_intervals(stream_iv, P_old)
    P_lab_mon = intersect_intervals(stream_iv, P_lab)
    d_c2 = merge_intervals(P_lab_mon + fa_iv)
    fd_c2 = subtract_intervals(d_c2, P_lab_mon)
    prev_sop = [(float(s) - sph_c - sop_c, float(s) - sph_c) for s, _ in st["seiz_all"] if float(s) < s_k - 1e-6]
    T_attr_k = merge_touching(subtract_intervals(P_lab, prev_sop))
    T_attr_mon = intersect_intervals(stream_iv, T_attr_k)
    d_s2a = merge_touching(intersect_intervals(stream_iv, T_attr_mon) + fa_iv)
    fd_s2a = subtract_intervals(d_s2a, T_attr_mon)
    all_sop_win = merge_touching([(float(s) - sph_c - sop_c, float(s) - sph_c) for s, _ in st["seiz_all"]])
    all_sph_ict = merge_touching([(float(s) - sph_c, float(e)) for s, e in st["seiz_all"]])
    fd_s2b = subtract_intervals(stream_iv, merge_touching(all_sop_win + all_sph_ict))
    return {
        "p": p, "k": k, "key": f"{p}_k{k:03d}", "patient": p, "st": st, "s_k": s_k,
        "k_pred": k_p, "n_pred": n_p, "refractory": refr,
        "stream_iv": stream_iv, "fa_iv": fa_iv, "P_old": P_old, "P_lab": P_lab,
        "d_old": d_old, "d_lab": d_lab, "P_old_mon": P_old_mon, "P_lab_mon": P_lab_mon,
        "d_c2": d_c2, "fd_c2": fd_c2, "T_attr_k": T_attr_k, "T_attr_mon": T_attr_mon,
        "d_s2a": d_s2a, "fd_s2a": fd_s2a, "fd_s2b": fd_s2b,
    }


def run_self_test():
    t0 = time.time()
    print("[SELF-TEST] importing pinned production modules in CPU-only mode...", flush=True)
    mods = import_modules()
    C, PA, OV, R, HP, V5 = mods["C"], mods["PA"], mods["OV"], mods["R"], mods["HP"], mods["V5"]

    # 1) holm & matching unit checks
    ha = holm_adjust([0.01, 0.04, 0.03])
    assert all(abs(a - b) < 1e-12 for a, b in zip(ha, [0.03, 0.06, 0.06])), ha

    # 2) Part 1 & Part 1b end-to-end on realistic multi-EDF concatenated local clock WITH filename-vs-epoch inversions
    streams_A_local = []
    streams_B = {}
    dom_B, all_seiz_B = {}, {}
    meta_A_all, meta_C_all = {}, {}
    b_targets_by_p = {}
    gt_a_items_all, gt_b_items_all = [], []
    # Store per-patient independent ground-truth epoch times per legacy window row for row-alignment verification
    gt_ep_unsorted_by_p = {}

    def _syn_det11(ts, s, e, rng, extra_fp=True):
        ts = np.asarray(ts, dtype=np.float64)
        d = np.full((len(ts), 11), 0.01, dtype=np.float64)
        d[:, 0] = 0.95
        pos_mask = (ts >= s - 8.0) & (ts <= e + 4.0)
        idx_pos = np.flatnonzero(pos_mask)
        if len(idx_pos):
            sel = idx_pos[::2]
            d[sel, 5] = 0.88
            d[sel, 0] = 0.05
        if extra_fp:
            fp_base = s - 6000.0
            fp_sel = (ts >= fp_base) & (ts <= fp_base + 24.0)
            d[fp_sel, 4] = 0.90
            d[fp_sel, 0] = 0.05
        return d

    for pi, p in enumerate(("syn01", "syn02", "syn03", "syn04")):
        durs = [3600.0, 3601.0, 3600.25, 3599.0, 3600.0, 3602.0, 3600.5, 3600.0]
        # Filenames in filename-sorted order: index 5 is "_05+.edf", index 6 is "_05.edf" ('+' < '.' in ASCII).
        names_sorted = [f"{p}_00.edf", f"{p}_01.edf", f"{p}_02.edf", f"{p}_03.edf",
                        f"{p}_04.edf", f"{p}_05+.edf", f"{p}_05.edf", f"{p}_06.edf"]
        assert sorted(names_sorted) == names_sorted
        # Chronological epoch order of list positions puts pos 6 BEFORE pos 5 -> abs0[5] > abs0[6]
        # (exact replica of chb02_16+.edf sorting before chb02_16.edf while being recorded later).
        chrono_pos_order = [0, 1, 2, 3, 4, 6, 5, 7]
        wall_gaps_seq = [8.0, 92.0, 7.0, 15.0, 257.0, 36.0, 12.0]
        abs0_files = [0.0] * len(durs)
        off_files = [0.0] * len(durs)
        a0 = 3371880000.0 + pi * 1000000.0
        for r, pos in enumerate(chrono_pos_order):
            abs0_files[pos] = a0
            a0 += durs[pos] + (wall_gaps_seq[r] if r < len(wall_gaps_seq) else 0.0)
        off = 0.0
        for pos in range(len(durs)):  # legacy local offset accumulates in filename-sorted order
            off_files[pos] = off
            off += durs[pos]
        # Confirm fixture reproduces epoch jump backwards at legacy boundary pos5 -> pos6
        assert abs0_files[5] > abs0_files[6]

        # Local seizures by list position (pos): cross-file pair in positions 1 & 2 (<30m epoch gap -> merged in B only),
        # within-file <30m pair in position 4 (merged in both -> exact match), extra single-file in 5 and 7.
        local_sz_by_file = {pos: [] for pos in range(len(durs))}
        local_sz_by_file[1] = [(3480.0, 3525.0)]
        local_sz_by_file[2] = [(60.0, 95.0)]
        local_sz_by_file[4] = [(200.0, 230.0), (900.0, 935.0)]
        local_sz_by_file[5] = [(1200.0, 1244.0)]
        if pi != 3:
            local_sz_by_file[7] = [(500.0, 542.0)]

        files_A_meta = []
        for pos in range(len(durs)):  # in filename order (list index fi == pos)
            files_A_meta.append({
                "file": names_sorted[pos], "offset": off_files[pos], "duration": durs[pos],
                "seizures": [[s, e] for s, e in local_sz_by_file[pos]],
            })
        fs = 256.0
        win_samples = 512
        exp_gend_loc = []
        win_fi_arr = []
        for pos in range(len(durs)):  # legacy build_windows iterates files in meta["files"] (filename) order
            n = int(round(durs[pos] * fs))
            for st_s in range(0, max(0, n - win_samples + 1), win_samples):
                gs = off_files[pos] + st_s / fs
                exp_gend_loc.append(gs + 2.0)
                win_fi_arr.append(pos)
        exp_gend_loc = np.asarray(exp_gend_loc, dtype=np.float64)
        win_fi_arr = np.asarray(win_fi_arr, dtype=np.int64)
        assert np.all(np.diff(exp_gend_loc) > 0), "local gend must be strictly increasing in legacy order"

        # Independent ground-truth epoch gend for each local window row (in legacy list order, unsorted)
        ep_gt_unsorted = np.full(len(exp_gend_loc), np.nan, dtype=np.float64)
        for pos in range(len(durs)):
            n = int(round(durs[pos] * fs))
            starts = np.arange(0, max(0, n - win_samples + 1), win_samples, dtype=np.int64)
            m = win_fi_arr == pos
            ge_ep = (abs0_files[pos] + starts.astype(np.float64) / fs) + 2.0
            assert int(np.sum(m)) == len(ge_ep)
            ep_gt_unsorted[m] = ge_ep
        gt_ep_unsorted_by_p[p] = (exp_gend_loc.copy(), ep_gt_unsorted.copy(), win_fi_arr.copy())

        fold_pairs_host = []
        for pos in range(len(durs)):
            loc_f = [(off_files[pos] + s, off_files[pos] + e) for s, e in local_sz_by_file[pos]]
            for iv in C.merge_intervals(loc_f, gap=1800.0):
                fold_pairs_host.append((iv, pos))
        fold_pairs_host.sort(key=lambda x: x[0][0])
        folds_local_iv = [x[0] for x in fold_pairs_host]
        folds_host_fi = [x[1] for x in fold_pairs_host]

        raw_ep_seiz = []
        for pos in range(len(durs)):
            for s, e in local_sz_by_file[pos]:
                raw_ep_seiz.append((abs0_files[pos] + s, abs0_files[pos] + e))
        all_seiz_p = C.merge_intervals(raw_ep_seiz, gap=1800.0)
        all_seiz_B[p] = all_seiz_p

        files_C_meta = []
        for pos in range(len(durs)):
            if p == "syn04" and pos == 6:
                continue  # skipped non-seizure EDF in clean cache
            n_samp = int(round(durs[pos] * fs))
            files_C_meta.append({"file": names_sorted[pos], "npy_name": f"f{pos}.npy",
                                 "abs_start": abs0_files[pos], "duration": durs[pos], "n_samples": n_samp})

        meta_A_all[p] = {"paper": "pdnet", "patient": p, "fs": fs, "files": files_A_meta}
        meta_C_all[p] = {"paper": "pdnet", "patient": p, "fs": fs, "files": files_C_meta,
                         "all_global_seizures_abs": [list(x) for x in all_seiz_p],
                         "evaluable_seizures_abs": [list(x) for x in all_seiz_p]}

        rng = np.random.default_rng(1234 + pi)
        is_ictal_arr = np.zeros(len(exp_gend_loc), dtype=bool)
        mid_loc_arr = exp_gend_loc - 1.0
        for s_m, e_m in folds_local_iv:
            is_ictal_arr |= (mid_loc_arr >= s_m) & (mid_loc_arr < e_m)

        for ka, ((on_l, end_l), fi_h) in enumerate(zip(folds_local_iv, folds_host_fi)):
            det_a = _syn_det11(exp_gend_loc, on_l, end_l, rng)
            stA = {
                "p": p, "heldout": ka, "k": ka, "onset": float(on_l), "end": float(end_l),
                "times": exp_gend_loc.copy(), "det": det_a, "pred": rng.random(len(exp_gend_loc)),
                "auc_labels": np.zeros(len(exp_gend_loc), dtype=np.int64), "is_ictal": is_ictal_arr.copy(),
                "seg": np.zeros(len(exp_gend_loc), dtype=np.int64), "seg_raw": win_fi_arr.copy(),
                "step_sec": 2.0, "step": 2.0, "L": len(exp_gend_loc),
            }
            stA["seg"] = C.contiguous_segment_ids(stA["times"], stA["seg_raw"], expected_dt=2.0)
            streams_A_local.append(stA)
            gt_a_items_all.append({"p": p, "k": ka, "onset": abs0_files[fi_h] + (on_l - off_files[fi_h]),
                                  "end": abs0_files[fi_h] + (end_l - off_files[fi_h])})

        b_targets_by_p[p] = []
        for kb, (s_b, e_b) in enumerate(all_seiz_p):
            ts_b_parts, seg_b_parts = [], []
            for pos in range(len(durs)):
                if p == "syn04" and pos == 6:
                    continue
                n = int(round(durs[pos] * fs))
                starts = np.arange(0, max(0, n - win_samples + 1), win_samples, dtype=np.int64)
                gs = abs0_files[pos] + starts.astype(np.float64) / fs
                ge = gs + 2.0
                in_sih = (ge > s_b - 7200.0 + 1e-9) & (gs < e_b + 7200.0 - 1e-9)
                keep_f = in_sih | ((pos % 3) == (kb % 3))
                if np.any(keep_f):
                    ts_b_parts.append(ge[keep_f])
                    seg_b_parts.append(np.full(int(np.sum(keep_f)), pos, dtype=np.int64))
            times_b = np.concatenate(ts_b_parts)
            seg_raw_b = np.concatenate(seg_b_parts)
            order = np.argsort(times_b)
            times_b = times_b[order]
            seg_raw_b = seg_raw_b[order]
            det_b = _syn_det11(times_b, s_b, e_b, rng)
            stB = {"times": times_b, "seg_raw": seg_raw_b, "det": det_b, "onset": float(s_b), "end": float(e_b),
                   "step_sec": 2.0, "step": 2.0, "p": p, "k": kb}
            stB["seg"] = C.contiguous_segment_ids(times_b, seg_raw_b, expected_dt=2.0)
            streams_B[(p, kb)] = stB
            dom_B[(p, kb)] = C.domain_intervals_from_mask(times_b, np.ones(len(times_b), dtype=bool), 2.0)
            b_targets_by_p[p].append({"p": p, "k": kb, "onset": float(s_b), "end": float(e_b)})
            gt_b_items_all.append({"p": p, "k": kb, "onset": float(s_b), "end": float(e_b)})

    exp_pairs_gt, exp_un_a_gt, exp_un_b_gt = match_exact_interval_pairs(gt_a_items_all, gt_b_items_all, tol=1e-3)
    n_expected_kept_pairs = len(exp_pairs_gt)
    assert n_expected_kept_pairs >= 8 and len(exp_un_a_gt) >= 4 and len(exp_un_b_gt) >= 4, (
        "fixture must exercise both exact matches and cross-file merge mismatches",
        n_expected_kept_pairs, len(exp_un_a_gt), len(exp_un_b_gt))

    # Prove fixture raw legacy-order epoch times are NON-monotonic (would trip v4's pre-sort gate)
    tl0, te0_raw, _wf0 = gt_ep_unsorted_by_p["syn01"]
    assert np.all(np.diff(tl0) > 0) and not np.all(np.diff(te0_raw) > 0), (
        "fixture must have non-monotonic epoch times in legacy filename order", np.min(np.diff(te0_raw)))

    # 2 s lattice alias demo on a single segment
    stA_demo = next(s for s in streams_A_local if s["p"] == "syn01" and s["k"] == 0)
    stB_demo = streams_B[("syn01", 0)]
    clean_by_name_demo = {Path(f["file"]).name: f for f in meta_C_all["syn01"]["files"]}
    fn1 = meta_A_all["syn01"]["files"][1]["file"]
    off_demo = meta_A_all["syn01"]["files"][1]["offset"]
    d_single = float(clean_by_name_demo[fn1]["abs_start"]) - float(off_demo)
    w_at_d = count_close_window_matches(stA_demo["times"] + d_single, stB_demo["times"], tol=1e-3)
    w_at_d_p2 = count_close_window_matches(stA_demo["times"] + d_single + 2.0, stB_demo["times"], tol=1e-3)
    assert w_at_d > 1000 and abs(w_at_d - w_at_d_p2) < 0.05 * w_at_d, (
        "demonstrate 2 s lattice alias exists on single segment", w_at_d, w_at_d_p2)

    snap_times_0 = streams_A_local[0]["times"].copy()
    snap_det_0 = streams_A_local[0]["det"].copy()
    snap_on_0 = float(streams_A_local[0]["onset"])

    aligned_A, clock_rows, file_clock_rows, skipped_clock_rows = align_schemeA_by_edf_files(
        streams_A_local, meta_A_all, meta_C_all, all_seiz_B, b_targets_by_p, C)
    assert np.array_equal(streams_A_local[0]["times"], snap_times_0) and np.array_equal(streams_A_local[0]["det"], snap_det_0)
    assert float(streams_A_local[0]["onset"]) == snap_on_0
    assert len(aligned_A) == len(streams_A_local) and not skipped_clock_rows
    assert all(int(r["n_epoch_reordered_windows"]) > 0 and int(r["n_adjacent_legacy_abs0_inversions"]) == 1 for r in clock_rows if r["p"] != "syn04"), clock_rows
    r_syn04 = next(r for r in clock_rows if r["p"] == "syn04")
    assert int(r_syn04["n_shared_edf_files"]) == 7 and int(r_syn04["n_windows_kept_shared_edf"]) == 12600

    # Row-exact det permutation check on syn01 fold 0 (all 8 files shared in syn01)
    stA_0_in = next(s for s in streams_A_local if s["p"] == "syn01" and int(s["k"]) == 0)
    ns0 = next(s for s in aligned_A if s["p"] == "syn01" and int(s["k"]) == 0)
    perm_gt = np.argsort(te0_raw, kind="mergesort")
    gt_t_sorted = te0_raw[perm_gt]
    gt_det_sorted = stA_0_in["det"][perm_gt]
    assert float(np.max(np.abs(ns0["times"] - gt_t_sorted))) < 1e-9
    assert np.array_equal(ns0["det"], gt_det_sorted), "det rows not permuted identically with sorted epoch times"

    p1_out = part1_compute(OV, PA, C, aligned_A, streams_B, all_seiz_B, n_rep=96, seed=777,
                           label_A="synA", label_B="synB", server_anchors=None, min_pairs=4)
    assert int(p1_out["n_matched_pairs"]) == n_expected_kept_pairs, (p1_out["n_matched_pairs"], n_expected_kept_pairs)
    assert int(p1_out["n_pairs_exact_interval_before_domain_filter"]) == sum(int(r["n_exact_interval_pairs_in_patient"]) for r in clock_rows)
    assert int(p1_out["n_matched_pairs"]) <= int(p1_out["n_pairs_exact_interval_before_domain_filter"])
    assert len(p1_out["unmatched_A_keys"]) == len(exp_un_a_gt) and len(p1_out["unmatched_B_keys"]) == len(exp_un_b_gt)
    assert "part1_skipped_sparse_common_pairs.csv" in p1_out["_tables"]
    p1b_out = part1b_overlap_light_wash(OV, PA, C, streams_B, dom_B, all_seiz_B, sorted(streams_B.keys()), server_anchors=False)
    assert 0.0 <= p1b_out["summary"]["share_of_nonictal_envelope_hours_exempted_pct"] <= 100.0

    # Negative test A: corrupted legacy offset -> local times reconstruction gate must reject pre-MC
    bad_meta_A = json.loads(json.dumps(meta_A_all))
    bad_meta_A["syn01"]["files"][2]["offset"] = float(bad_meta_A["syn01"]["files"][2]["offset"]) + 50.0
    rej_a = False
    try:
        align_schemeA_by_edf_files(streams_A_local, bad_meta_A, meta_C_all, all_seiz_B, b_targets_by_p, C)
    except AssertionError:
        rej_a = True
    assert rej_a, "corrupted legacy offset was NOT rejected"

    # Negative test B: corrupted stream times -> local times reconstruction gate must reject
    bad_streams = [dict(s) for s in streams_A_local]
    t_mod = bad_streams[3]["times"].copy()
    t_mod[100] += 2.0
    bad_streams[3]["times"] = t_mod
    rej_b = False
    try:
        align_schemeA_by_edf_files(bad_streams, meta_A_all, meta_C_all, all_seiz_B, b_targets_by_p, C)
    except AssertionError:
        rej_b = True
    assert rej_b, "corrupted stream times was NOT rejected"

    # Negative test C: perturbed clean abs_start on seizure host EDF -> all_seiz_B target containment gate rejects
    bad_meta_C = json.loads(json.dumps(meta_C_all))
    c_files_syn02 = bad_meta_C["syn02"]["files"]
    f01_abs0 = next(f["abs_start"] for f in c_files_syn02 if f["file"] == "syn02_01.edf")
    next(f for f in c_files_syn02 if f["file"] == "syn02_01.edf")["abs_start"] = float(f01_abs0) + 12345.0
    rej_c = False
    try:
        align_schemeA_by_edf_files(streams_A_local, meta_A_all, bad_meta_C, all_seiz_B, b_targets_by_p, C)
    except AssertionError:
        rej_c = True
    assert rej_c, "perturbed clean abs_start was NOT rejected by containment gate"

    # Positive branch test D: missing host EDF (_06.edf at pos 7, hosts 1 fold in syn03) puts fold into skipped_clock_rows
    miss_meta_C = json.loads(json.dumps(meta_C_all))
    miss_meta_C["syn03"]["files"] = [f for f in miss_meta_C["syn03"]["files"] if f["file"] != "syn03_06.edf"]
    al_d, rows_d, _f_d, sk_d = align_schemeA_by_edf_files(streams_A_local, meta_A_all, miss_meta_C, all_seiz_B, b_targets_by_p, C)
    assert len(al_d) == len(streams_A_local) - 1 and len(sk_d) == 1 and sk_d[0]["p"] == "syn03", (len(al_d), sk_d)

    # Negative test E: two non-seizure EDFs forced to identical abs_start -> duplicate epoch times rejected after sort
    coll_meta_C = json.loads(json.dumps(meta_C_all))
    cf0 = next(f for f in coll_meta_C["syn01"]["files"] if f["file"] == "syn01_00.edf")
    cf3 = next(f for f in coll_meta_C["syn01"]["files"] if f["file"] == "syn01_03.edf")
    cf3["abs_start"] = cf0["abs_start"]
    rej_e = False
    try:
        align_schemeA_by_edf_files(streams_A_local, meta_A_all, coll_meta_C, all_seiz_B, b_targets_by_p, C)
    except AssertionError:
        rej_e = True
    assert rej_e, "duplicate epoch timestamps across EDFs were NOT rejected"

    print(f"[SELF-TEST] Part 1 per-EDF clock mapping (filename-vs-epoch inversion sort, det row-exact alignment, "
          f"2 s lattice alias immunity, cross-file merge mismatches, 5 guards) "
          f"+ Part 1 (matched={p1_out['n_matched_pairs']}, unmatched A={len(exp_un_a_gt)}, B={len(exp_un_b_gt)}) & Part 1b OK ({time.time()-t0:.2f}s)", flush=True)

    # 3) Part 2 end-to-end on synthetic Rep contexts through REAL R verification, scoring, circle brute verify & MC
    syn_ctx = []
    idx = 0
    for pi, p in enumerate(("rp1", "rp2", "rp3")):
        s_a = 10000000.0 + pi * 800000.0
        s_b = s_a + 300000.0
        seiz_all = [(s_a, s_a + 60.0), (s_b, s_b + 60.0)]
        for k, (s, e) in enumerate(((s_a, s_a + 60.0), (s_b, s_b + 60.0))):
            st = _syn_rep_st(s, e, seed=2000 + idx)
            st["p"], st["k"], st["seiz_all"] = p, k, seiz_all
            fctx = _syn_fctx_from_st(st, C, R)
            syn_ctx.append(fctx)
            idx += 1
    syn_summary = {"mmcd_D": 2, "k_of_n": [8, 10], "refractory_sec": 1800.0, "systems": {"fixed": {}}}
    p2_out = part2_compute_mmcd_ablation(R, C, syn_ctx, syn_summary, n_rep=64, seed=4242, server_anchors=False)
    assert len(p2_out["results"]) == 8 and len(p2_out["c2_alarm_time_partition"]) == 2
    for r in p2_out["results"]:
        assert 0.0 < r["p_fold"] <= 1.0 and 0.0 < r["p_pat"] <= 1.0
    for r in p2_out["c2_alarm_time_partition"]:
        assert r["partition_max_sum_err_s"] < 1e-4
    print(f"[SELF-TEST] Part 2 (4-mode MMCD ablation + C2 partition) OK ({time.time()-t0:.2f}s)", flush=True)

    # 4) Part 3 paired core on real HP gating/circle models built on synthetic streams
    pbs, rep_probs = [], []
    for i in range(4):
        s = 30000000.0 + i * 400000.0
        e = s + 80.0
        stR = _syn_rep_st(s, e, seed=700 + i)
        stR["seg"] = C.contiguous_segment_ids(stR["times"], np.zeros(len(stR["times"]), dtype=np.int64), expected_dt=15.0)
        stP0 = _syn_pd_st(s, e, seed=900 + i, drop_mod=1)
        stP = {"times": stP0["times"], "t_start": stP0["times"] - 2.0, "step": 2.0, "step_sec": 2.0,
               "seg": stP0["seg"], "det": stP0["det"], "onset": s, "end": e}
        pi_d = {"p": f"hp{i % 3}", "rep_heldout": i, "pd_heldout": i, "onset": s, "end": e}
        rep_m = {"evaluable_seizures_abs": [(s, e)]}
        pd_m = {"evaluable_seizures_abs": [(s, e)], "all_global_seizures_abs": [(s, e)]}
        pb = HP.build_pair_base(pi_d, stR, stP, rep_m, pd_m, 300.0, 1800.0)
        pbs.append(pb)
        rep_probs.append(C.apply_mmcd(stR["pred_mc1"], stR["seg"], D=2, causal=True))
    mets_pairs, mods_pairs = [], []
    for pb, rp_arr in zip(pbs, rep_probs):
        _mets, mods = HP.run_gating_for_pair(pb, rp_arr, 8, 10, 0.5, 1800.0, 1800.0, 300.0)
        mets_pairs.append(_mets)
        mods_pairs.append(mods)
    rows_by_m, models_by_m = part3_collect_rows_models(mets_pairs, mods_pairs, [pb["p"] for pb in pbs])
    syn_obs_summary = part3_verify_and_summarize(HP, rows_by_m, models_by_m, server_anchors=False)
    assert len(syn_obs_summary) == len(HP.METHODS) and all("hit_pre" in v for v in syn_obs_summary.values())

    out3 = part3_paired_mc(HP, models_by_m, comps=[("Strategy_B", "S1_raw"), ("Strategy_B", "S1_official")], n_rep=128, seed=2027)
    for r in out3["rows"]:
        assert 0.0 < r["p_two_doubled"] <= 1.0
        assert r["p_two_holm_within_comparisons"] is not None
    id_out = part3_paired_mc(HP, models_by_m, comps=[("Strategy_B", "Strategy_B")], n_rep=64, seed=2027)
    for r in id_out["rows"]:
        assert r["obs_diff"] == 0.0 and r["p_two_doubled"] == 1.0, ("identity paired test failed", r)
    print(f"[SELF-TEST] Part 3 (shared-shift paired MC + identity check p=1) OK ({time.time()-t0:.2f}s)", flush=True)

    # 5) Verify writer, manifest and zip round-trip in temp dir
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        jp = td_p / "s.json"
        atomic_write_json(jp, {"part1": _strip_tables(p1_out), "part2": _strip_tables(p2_out)})
        assert jp.is_file()
        cp = td_p / "c.csv"
        flds, rws = p1_out["_tables"]["part1_common_2x2_summary.csv"]
        write_csv_strict(cp, flds, rws)
        zp = td_p / "z.zip"
        with zipfile.ZipFile(zp, "w") as zf:
            zf.write(str(jp), arcname=jp.name)
            zf.write(str(cp), arcname=cp.name)
        ep = td_p / "empty.csv"
        write_csv_strict(ep, ["p", "ka", "kb", "reason"], [])
        assert len(ep.read_text(encoding="utf-8-sig").splitlines()) == 1
        with zipfile.ZipFile(zp) as zf:
            assert zf.testzip() is None and set(zf.namelist()) == {"s.json", "c.csv"}

    print(f"SELF-TEST PASSED in {time.time() - t0:.2f} seconds", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Offline CPU-only rescoring (2x2 bridge, dropout-free MMCD, paired hetero test)")
    home = Path.home()
    sim = home / "simulation" / "epilepsy_fix_20261229"
    ap.add_argument("--schemeA-base-dir", default=str(home / "simulation" / "epilepsy_repro_full"))
    ap.add_argument("--schemeA-meta-dir", default="", help="dir containing <patient>/meta.json for Scheme A legacy npy cache; default <schemeA-base-dir>/pdnet")
    ap.add_argument("--rep-b-run-dir", default=str(sim / "repnet_r1_loso" / "main_v4"))
    ap.add_argument("--pd-b-run-dir", default=str(sim / "p05_pdnet" / "main_classbal_eq9"))
    ap.add_argument("--rep-cache", default=str(sim / "p07_data" / "cache" / "repnet"))
    ap.add_argument("--pd-cache", default=str(sim / "p07_data" / "cache" / "pdnet"))
    ap.add_argument("--out", default=str(sim / "offline_gap_mmcd_pair_20270101_p1_v5"))
    ap.add_argument("--zip-out", default=str(sim / "offline_gap_mmcd_pair_20270101_p1_v5_review.zip"))
    ap.add_argument("--n-rep", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20270101)
    ap.add_argument("--parts", default="1", help="this v5 script executes Part 1 + Part 1b only (must be 1)")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    run_server(args)


if __name__ == "__main__":
    main()

