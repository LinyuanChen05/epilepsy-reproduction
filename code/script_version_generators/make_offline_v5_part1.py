#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate standalone offline_gap_mmcd_pair_20270101_v5.py from v4 without modifying v1/v2/v3/v4."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "offline_gap_mmcd_pair_20270101_v4.py"
DST = HERE / "offline_gap_mmcd_pair_20270101_v5.py"

V4_SHA_EXPECT = "d6d757866f6323f0c84f2373f2587ac080726f0a2564b29bc56c654d4f2ee5a7"
V3_SHA_EXPECT = "ce4f3d5fa57a68327eb4786630f734fd40da392855844098f0535925fde65c61"


def replace_once(text, old, new):
    cnt = text.count(old)
    assert cnt == 1, ("expected exactly 1 occurrence, got", cnt, old[:90])
    return text.replace(old, new, 1)


NEW_SELFTEST_PART1 = r'''    # 2) Part 1 & Part 1b end-to-end on realistic multi-EDF concatenated local clock WITH filename-vs-epoch inversions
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

'''



def main():
    raw_v4 = SRC.read_bytes()
    sha_v4 = hashlib.sha256(raw_v4).hexdigest()
    assert sha_v4 == V4_SHA_EXPECT, (sha_v4, V4_SHA_EXPECT)
    text = raw_v4.decode("utf-8").replace("\r\n", "\n")

    # Docstring header
    old_doc = '''"""Standalone offline CPU-only rescoring v4: Part 1 (2x2 PD bridge with per-EDF epoch clock mapping) + Part 1b ONLY.

Parts 2 and 3 were executed by offline_gap_mmcd_pair_20270101_v2.py (separate run, separate archive).
This v4 script refuses --parts other than "1" and writes only to new _p1_v4 paths.
Scheme A early streams use a concatenated local clock (sum of EDF durations without inter-file wall gaps);
v4 maps each window and target to epoch time via exact per-EDF file offsets (clean abs_start minus legacy offset)
matched by EDF basename, with hard pre-MC physical containment and exact local-times reconstruction checks.'''
    new_doc = '''"""Standalone offline CPU-only rescoring v5: Part 1 (2x2 PD bridge with per-EDF epoch clock mapping) + Part 1b ONLY.

Parts 2 and 3 were executed by offline_gap_mmcd_pair_20270101_v2.py (separate run, separate archive).
This v5 script refuses --parts other than "1" and writes only to new _p1_v5 paths.
Scheme A early streams use a concatenated local clock (sum of EDF durations in filename order, without wall gaps);
v5 maps each window and target to epoch time via exact per-EDF file offsets (clean abs_start minus legacy offset)
matched by EDF basename, then sorts shared windows chronologically by epoch timestamp (handling filename-vs-epoch
inversions such as + supplementary files) with identical row permutations on det/pred/labels, under hard pre-MC checks.'''
    text = replace_once(text, old_doc, new_doc)

    # Aligner docstring note
    text = replace_once(
        text,
        "    Non-mutating. Hard pre-MC gates: exact local times reconstruction, exact n_samples match per shared EDF,",
        "    Shared windows are sorted chronologically by exact epoch gend (legacy filename order can invert abs_start);\n    the same permutation is applied to det/pred/auc_labels/is_ictal/seg_raw. Non-mutating.\n    Hard pre-MC gates: exact local times reconstruction, exact n_samples match per shared EDF,",
    )

    # Insert once-per-patient sorted permutation after ep_gend_all build
    old_ep_block = '''        ep_gend_all = np.full(n_win_total, np.nan, dtype=np.float64)
        for fi in sorted(shared_fi):
            i0, i1 = file_spans[fi]
            sl_st = win_sample[i0:i1].astype(np.float64)
            gs_ep = abs0_by_fi[fi] + sl_st / float(fs)
            ep_gend_all[i0:i1] = gs_ep + win_sec
'''
    new_ep_block = old_ep_block + '''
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
'''
    text = replace_once(text, old_ep_block, new_ep_block)

    # Fold loop sorted subset
    old_fold_sub = '''            keep_idx = np.flatnonzero(keep_win)
            t_ep = ep_gend_all[keep_idx].astype(np.float64).copy()
            assert np.all(np.isfinite(t_ep)) and np.all(np.diff(t_ep) > 0), ("mapped epoch times not strictly increasing", p, k)'''
    new_fold_sub = '''            keep_idx = keep_idx_sorted
            t_ep = t_ep_sorted.copy()'''
    text = replace_once(text, old_fold_sub, new_fold_sub)

    # Patient row extra provenance fields and print
    old_prow = '''            "n_windows_kept_shared_edf": int(np.sum(keep_win)),'''
    new_prow = '''            "n_windows_kept_shared_edf": int(np.sum(keep_win)),
            "n_epoch_reordered_windows": n_reordered_win,
            "n_adjacent_legacy_abs0_inversions": n_abs0_inv,'''
    text = replace_once(text, old_prow, new_prow)

    old_pprint = '''              f"local_times_max_err={max_local_recon_err:.2e}s ict_mid_frac_min={min_ict_mid_frac:.6f}", flush=True)'''
    new_pprint = '''              f"local_times_max_err={max_local_recon_err:.2e}s ict_mid_frac_min={min_ict_mid_frac:.6f} "
              f"reordered_win={n_reordered_win} abs0_inv={n_abs0_inv}", flush=True)'''
    text = replace_once(text, old_pprint, new_pprint)

    # common_domain_rule text
    old_rule_part = "Scheme A local concatenated clock mapped to Scheme B epoch clock per EDF file by exact constant offset (clean abs_start minus legacy offset) matched by EDF basename;"
    new_rule_part = "Scheme A local concatenated clock mapped to Scheme B epoch clock per EDF file by exact constant offset (clean abs_start minus legacy offset) matched by EDF basename, then sorted chronologically by epoch window-end time;"
    text = replace_once(text, old_rule_part, new_rule_part)

    # run_server parts assert message
    text = replace_once(
        text,
        'assert req_parts == {"1"}, f"This v4 revision executes Part 1 and Part 1b ONLY (Parts 2 and 3 belong to the v2 run); got parts={args.parts}"',
        'assert req_parts == {"1"}, f"This v5 revision executes Part 1 and Part 1b ONLY (Parts 2 and 3 belong to the v2 run); got parts={args.parts}"',
    )

    # run_server pre-MC anchors & rule description
    old_rs_call = '''        streams_A_aligned, clock_rows, file_clock_rows, skipped_clock_rows = align_schemeA_by_edf_files(
            streams_A, meta_A_by_p, meta_C_by_p, all_seiz_B, b_targets_by_p, C)
        print(f"[Part 1] per-EDF clock mapping PASSED: aligned A folds={len(streams_A_aligned)}/{len(streams_A)}, "'''
    new_rs_call = '''        streams_A_aligned, clock_rows, file_clock_rows, skipped_clock_rows = align_schemeA_by_edf_files(
            streams_A, meta_A_by_p, meta_C_by_p, all_seiz_B, b_targets_by_p, C)
        assert len(streams_A_aligned) == 101 and len(skipped_clock_rows) == 0, (
            "expected all 101 Scheme A folds mapped to clean-cached host EDFs", len(streams_A_aligned), len(skipped_clock_rows))
        assert sum(int(r["n_exact_interval_pairs_in_patient"]) for r in clock_rows) == 95, (
            "exact interval pair total anchor mismatch (expected 95 measured)",
            [(r["p"], r["n_exact_interval_pairs_in_patient"]) for r in clock_rows])
        print(f"[Part 1] per-EDF clock mapping PASSED: aligned A folds={len(streams_A_aligned)}/{len(streams_A)}, "'''
    text = replace_once(text, old_rs_call, new_rs_call)

    old_rule_str = '"rule": "Per-EDF-file exact offset (epoch minus local) = clean cache abs_start minus legacy cumulative offset, matched by EDF basename; window epoch gend = abs_start + st/fs + 2.0 s and fold epoch onset/end = host abs_start + (local onset/end - legacy offset). Verified pre-MC by exact local times reconstruction (<1e-6 s), n_samples equality per shared EDF, 100% target containment in all_global_seizures_abs, and >=99.9% is_ictal midpoint containment."'
    new_rule_str = '"rule": "Per-EDF-file exact offset (epoch minus local) = clean cache abs_start minus legacy cumulative offset, matched by EDF basename; window epoch gend = abs_start + st/fs + 2.0 s and fold epoch onset/end = host abs_start + (local onset/end - legacy offset); shared windows sorted chronologically by exact epoch gend with identical permutation applied to det/pred/labels (legacy filename order has abs_start inversions on chb02 and chb03). Pre-MC gates: local times reconstruction <1e-6 s, n_samples equality per shared EDF, strictly increasing sorted epoch times with no duplicates, 100% target containment in all_global_seizures_abs, >=99.9% is_ictal midpoint containment, 101 aligned folds and 95 exact pairs anchors."'
    text = replace_once(text, old_rule_str, new_rule_str)

    # Self-test section 2 replacement
    s2_start = "    # 2) Part 1 & Part 1b end-to-end on realistic multi-EDF concatenated local clock (per-EDF exact mapping)"
    s2_end = "    # 3) Part 2 end-to-end on synthetic Rep contexts through REAL R verification, scoring, circle brute verify & MC"
    assert text.count(s2_start) == 1 and text.count(s2_end) == 1
    j0, j1 = text.index(s2_start), text.index(s2_end)
    assert j0 < j1
    text = text[:j0] + NEW_SELFTEST_PART1 + text[j1:]

    # main defaults
    text = replace_once(
        text,
        '    ap.add_argument("--out", default=str(sim / "offline_gap_mmcd_pair_20270101_p1_v4"))',
        '    ap.add_argument("--out", default=str(sim / "offline_gap_mmcd_pair_20270101_p1_v5"))',
    )
    text = replace_once(
        text,
        '    ap.add_argument("--zip-out", default=str(sim / "offline_gap_mmcd_pair_20270101_p1_v4_review.zip"))',
        '    ap.add_argument("--zip-out", default=str(sim / "offline_gap_mmcd_pair_20270101_p1_v5_review.zip"))',
    )
    text = replace_once(
        text,
        '    ap.add_argument("--parts", default="1", help="this v4 script executes Part 1 + Part 1b only (must be 1)")',
        '    ap.add_argument("--parts", default="1", help="this v5 script executes Part 1 + Part 1b only (must be 1)")',
    )

    assert "_p1_v4" not in text, "old _p1_v4 path still referenced"
    assert text.encode("utf-8").decode("utf-8") == text

    out_bytes = text.encode("utf-8")
    DST.write_bytes(out_bytes)
    assert hashlib.sha256(SRC.read_bytes()).hexdigest() == V4_SHA_EXPECT, "v4 was modified!"
    v3_p = HERE / "offline_gap_mmcd_pair_20270101_v3.py"
    if v3_p.is_file():
        assert hashlib.sha256(v3_p.read_bytes()).hexdigest() == V3_SHA_EXPECT, "v3 was modified!"
    print(f"Wrote {DST.name}: {len(out_bytes)} bytes, SHA256={hashlib.sha256(out_bytes).hexdigest()}")
    print("v4 untouched SHA256 verified:", V4_SHA_EXPECT)


if __name__ == "__main__":
    main()
