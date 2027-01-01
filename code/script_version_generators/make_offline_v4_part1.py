#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate standalone offline_gap_mmcd_pair_20270101_v4.py from v3 without modifying v1/v2/v3."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "offline_gap_mmcd_pair_20270101_v3.py"
DST = HERE / "offline_gap_mmcd_pair_20270101_v4.py"

V3_SHA_EXPECT = "ce4f3d5fa57a68327eb4786630f734fd40da392855844098f0535925fde65c61"
V2_SHA_PREFIX = "95574d60"


def replace_once(text, old, new):
    cnt = text.count(old)
    assert cnt == 1, ("expected exactly 1 occurrence, got", cnt, old[:90])
    return text.replace(old, new, 1)


NEW_ALIGN = r'''def _point_frac_in_intervals(vals, ivs, tol):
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
    Non-mutating. Hard pre-MC gates: exact local times reconstruction, exact n_samples match per shared EDF,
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

            keep_idx = np.flatnonzero(keep_win)
            t_ep = ep_gend_all[keep_idx].astype(np.float64).copy()
            assert np.all(np.isfinite(t_ep)) and np.all(np.diff(t_ep) > 0), ("mapped epoch times not strictly increasing", p, k)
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
            "min_file_offset_s": d_min,
            "max_file_offset_s": d_max,
            "file_offset_spread_s": float(d_max - d_min) if shared_d_list else 0.0,
            "max_local_times_reconstruction_err_s": max_local_recon_err,
            "min_ictal_midpoint_in_all_seiz_frac": min_ict_mid_frac,
        })
        print(f"  [Per-EDF clock {p}] folds aligned={len(aligned_p)}/{len(a_sts)} exact_pairs={len(mp_p)} "
              f"shared_EDF={len(shared_fi)}/{len(files_A)} file_offset_spread={d_max - d_min:.1f}s "
              f"local_times_max_err={max_local_recon_err:.2e}s ict_mid_frac_min={min_ict_mid_frac:.6f}", flush=True)

    aligned.sort(key=lambda ns: (ns["p"], int(ns["k"])))
    return aligned, patient_rows, file_rows, skipped_fold_rows


'''

NEW_SELFTEST_PART1 = r'''    # 2) Part 1 & Part 1b end-to-end on realistic multi-EDF concatenated local clock (per-EDF exact mapping)
    streams_A_local = []
    streams_B = {}
    dom_B, all_seiz_B = {}, {}
    meta_A_all, meta_C_all = {}, {}
    b_targets_by_p = {}
    gt_a_items_all, gt_b_items_all = [], []
    n_expected_kept_pairs = 0

    def _syn_det11(ts, s, e, rng, extra_fp=True):
        ts = np.asarray(ts, dtype=np.float64)
        d = np.full((len(ts), 11), 0.01, dtype=np.float64)
        d[:, 0] = 0.95
        pos_mask = (ts >= s - 8.0) & (ts <= e + 4.0)
        # Keep first ~40% of ictal windows positive so both strict & overlap detect with realistic hits/FAs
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
        gaps_wall = [0.0, 8.0, 92.0, 7.0, 15.0, 257.0, 36.0, 12.0]
        abs0_files = []
        off_files = []
        a0 = 3371880000.0 + pi * 1000000.0
        off = 0.0
        for fi in range(len(durs)):
            abs0_files.append(a0)
            off_files.append(off)
            wall_step = durs[fi] + (gaps_wall[fi + 1] if fi + 1 < len(gaps_wall) else 0.0)
            a0 += wall_step
            off += durs[fi]

        # Local seizures inside EDF files: cross-file pair in files 1 & 2 (<30m epoch gap -> merged in B only),
        # within-file <30m pair in file 4 (merged in both -> exact match), extra single-file seizures in 5 & 7.
        local_sz_by_file = {fi: [] for fi in range(len(durs))}
        local_sz_by_file[1] = [(3480.0, 3525.0)]
        local_sz_by_file[2] = [(60.0, 95.0)]
        local_sz_by_file[4] = [(200.0, 230.0), (900.0, 935.0)]
        local_sz_by_file[5] = [(1200.0, 1244.0)]
        if pi != 3:
            local_sz_by_file[7] = [(500.0, 542.0)]

        files_A_meta = []
        for fi in range(len(durs)):
            files_A_meta.append({
                "file": f"{p}_{fi:02d}.edf", "offset": off_files[fi], "duration": durs[fi],
                "seizures": [[s, e] for s, e in local_sz_by_file[fi]],
            })
        # Build Scheme A patient windows exactly like legacy build_windows (stride = WIN = 512 samples)
        fs = 256.0
        win_samples = 512
        exp_gend_loc = []
        win_fi_arr = []
        for fi in range(len(durs)):
            n = int(round(durs[fi] * fs))
            for st_s in range(0, max(0, n - win_samples + 1), win_samples):
                gs = off_files[fi] + st_s / fs
                exp_gend_loc.append(gs + 2.0)
                win_fi_arr.append(fi)
        exp_gend_loc = np.asarray(exp_gend_loc, dtype=np.float64)
        win_fi_arr = np.asarray(win_fi_arr, dtype=np.int64)

        fold_pairs_host = []
        for fi in range(len(durs)):
            loc_f = [(off_files[fi] + s, off_files[fi] + e) for s, e in local_sz_by_file[fi]]
            for iv in C.merge_intervals(loc_f, gap=1800.0):
                fold_pairs_host.append((iv, fi))
        fold_pairs_host.sort(key=lambda x: x[0][0])
        folds_local_iv = [x[0] for x in fold_pairs_host]
        folds_host_fi = [x[1] for x in fold_pairs_host]

        raw_ep_seiz = []
        for fi in range(len(durs)):
            for s, e in local_sz_by_file[fi]:
                raw_ep_seiz.append((abs0_files[fi] + s, abs0_files[fi] + e))
        all_seiz_p = C.merge_intervals(raw_ep_seiz, gap=1800.0)
        all_seiz_B[p] = all_seiz_p

        files_C_meta = []
        for fi in range(len(durs)):
            # syn04 clean cache skips EDF index 6 (non-seizure file) to test window dropping on non-shared EDFs
            if p == "syn04" and fi == 6:
                continue
            n_samp = int(round(durs[fi] * fs))
            files_C_meta.append({"file": f"{p}_{fi:02d}.edf", "npy_name": f"f{fi}.npy",
                                 "abs_start": abs0_files[fi], "duration": durs[fi], "n_samples": n_samp})

        meta_A_all[p] = {"paper": "pdnet", "patient": p, "fs": fs, "files": files_A_meta}
        meta_C_all[p] = {"paper": "pdnet", "patient": p, "fs": fs, "files": files_C_meta,
                         "all_global_seizures_abs": [list(x) for x in all_seiz_p],
                         "evaluable_seizures_abs": [list(x) for x in all_seiz_p]}

        rng = np.random.default_rng(1234 + pi)
        is_ictal_arr = np.zeros(len(exp_gend_loc), dtype=bool)
        gstart_loc_arr = exp_gend_loc - 2.0
        mid_loc_arr = gstart_loc_arr + 1.0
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

        # Scheme B streams: target SIH zone fully monitored + alternating non-target EDF files per fold
        b_targets_by_p[p] = []
        for kb, (s_b, e_b) in enumerate(all_seiz_p):
            ts_b_parts, seg_b_parts = [], []
            for fi in range(len(durs)):
                if p == "syn04" and fi == 6:
                    continue
                n = int(round(durs[fi] * fs))
                starts = np.arange(0, max(0, n - win_samples + 1), win_samples, dtype=np.int64)
                gs = abs0_files[fi] + starts.astype(np.float64) / fs
                ge = gs + 2.0
                in_sih = (ge > s_b - 7200.0 + 1e-9) & (gs < e_b + 7200.0 - 1e-9)
                keep_f = in_sih | ((fi % 3) == (kb % 3))
                if np.any(keep_f):
                    ts_b_parts.append(ge[keep_f])
                    seg_b_parts.append(np.full(int(np.sum(keep_f)), fi, dtype=np.int64))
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
    # Check fixture reproduces 2 s lattice non-uniqueness under constant per-patient shift:
    stA_demo = next(s for s in streams_A_local if s["p"] == "syn01" and s["k"] == 0)
    stB_demo = streams_B[("syn01", 0)]
    # Pick single-file constant offset for fold 0 host file:
    off_demo = meta_A_all["syn01"]["files"][1]["offset"]
    d_single = float(meta_C_all["syn01"]["files"][1]["abs_start"]) - float(off_demo)
    w_at_d = count_close_window_matches(stA_demo["times"] + d_single, stB_demo["times"], tol=1e-3)
    w_at_d_p2 = count_close_window_matches(stA_demo["times"] + d_single + 2.0, stB_demo["times"], tol=1e-3)
    assert w_at_d > 1000 and abs(w_at_d - w_at_d_p2) < 0.05 * w_at_d, (
        "demonstrate 2 s lattice alias exists on single segment", w_at_d, w_at_d_p2)

    # Non-mutation snapshot
    snap_times_0 = streams_A_local[0]["times"].copy()
    snap_on_0 = float(streams_A_local[0]["onset"])

    aligned_A, clock_rows, file_clock_rows, skipped_clock_rows = align_schemeA_by_edf_files(
        streams_A_local, meta_A_all, meta_C_all, all_seiz_B, b_targets_by_p, C)
    assert np.array_equal(streams_A_local[0]["times"], snap_times_0) and float(streams_A_local[0]["onset"]) == snap_on_0
    assert len(aligned_A) == len(streams_A_local) and not skipped_clock_rows

    # Independent exact epoch times verification on aligned A fold 0 of syn01
    ns0 = aligned_A[0]
    p0_meta_c = {Path(f["file"]).name: f for f in meta_C_all["syn01"]["files"]}
    exp_ep0 = []
    for fi, fA in enumerate(meta_A_all["syn01"]["files"]):
        fn = Path(fA["file"]).name
        if fn not in p0_meta_c:
            continue
        abs0 = float(p0_meta_c[fn]["abs_start"])
        n = int(round(float(fA["duration"]) * 256.0))
        st_s = np.arange(0, max(0, n - 512 + 1), 512, dtype=np.int64)
        ge_ep = (abs0 + st_s.astype(np.float64) / 256.0) + 2.0
        exp_ep0.append(ge_ep)
    exp_ep0 = np.concatenate(exp_ep0)
    assert len(exp_ep0) == len(ns0["times"]) and float(np.max(np.abs(ns0["times"] - exp_ep0))) < 1e-9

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
    bad_meta_C["syn02"]["files"][1]["abs_start"] = float(bad_meta_C["syn02"]["files"][1]["abs_start"]) + 12345.0
    rej_c = False
    try:
        align_schemeA_by_edf_files(streams_A_local, meta_A_all, bad_meta_C, all_seiz_B, b_targets_by_p, C)
    except AssertionError:
        rej_c = True
    assert rej_c, "perturbed clean abs_start was NOT rejected by containment gate"

    # Positive branch test D: missing host EDF in clean meta puts affected fold into skipped_clock_rows cleanly
    miss_meta_C = json.loads(json.dumps(meta_C_all))
    miss_meta_C["syn03"]["files"] = [f for f in miss_meta_C["syn03"]["files"] if not f["file"].endswith("_05.edf")]
    al_d, rows_d, _f_d, sk_d = align_schemeA_by_edf_files(streams_A_local, meta_A_all, miss_meta_C, all_seiz_B, b_targets_by_p, C)
    assert len(al_d) == len(streams_A_local) - 1 and len(sk_d) == 1 and sk_d[0]["p"] == "syn03", (len(al_d), sk_d)

    print(f"[SELF-TEST] Part 1 per-EDF clock mapping (2 s lattice alias immunity, cross-file merge mismatches, 4 guards) "
          f"+ Part 1 (matched={p1_out['n_matched_pairs']}, unmatched A={len(exp_un_a_gt)}, B={len(exp_un_b_gt)}) & Part 1b OK ({time.time()-t0:.2f}s)", flush=True)

'''



def main():
    raw_v3 = SRC.read_bytes()
    sha_v3 = hashlib.sha256(raw_v3).hexdigest()
    assert sha_v3 == V3_SHA_EXPECT, (sha_v3, V3_SHA_EXPECT)
    v2_p = HERE / "offline_gap_mmcd_pair_20270101_v2.py"
    if v2_p.is_file():
        sha_v2 = hashlib.sha256(v2_p.read_bytes()).hexdigest()
        assert sha_v2.startswith(V2_SHA_PREFIX), sha_v2
        print("v2 sha256 prefix verified untouched:", sha_v2[:16])
    text = raw_v3.decode("utf-8").replace("\r\n", "\n")

    text = replace_once(
        text,
        '"""Standalone offline CPU-only rescoring v3: Part 1 (2x2 PD bridge with epoch clock alignment) + Part 1b ONLY.\n\nParts 2 and 3 were executed by offline_gap_mmcd_pair_20270101_v2.py (separate run, separate archive).\nThis v3 script refuses --parts other than "1" and writes only to new _p1_v3 paths.',
        '"""Standalone offline CPU-only rescoring v4: Part 1 (2x2 PD bridge with per-EDF epoch clock mapping) + Part 1b ONLY.\n\nParts 2 and 3 were executed by offline_gap_mmcd_pair_20270101_v2.py (separate run, separate archive).\nThis v4 script refuses --parts other than "1" and writes only to new _p1_v4 paths.\nScheme A early streams use a concatenated local clock (sum of EDF durations without inter-file wall gaps);\nv4 maps each window and target to epoch time via exact per-EDF file offsets (clean abs_start minus legacy offset)\nmatched by EDF basename, with hard pre-MC physical containment and exact local-times reconstruction checks.',
    )

    start_m = "def align_schemeA_to_epoch_clock(streams_A_list, streams_B, tol_onset=1e-3, min_exact_per_patient=2, min_win_matches=50):"
    end_m = "def match_exact_interval_pairs(a_items, b_items, tol=1e-3):"
    assert text.count(start_m) == 1 and text.count(end_m) == 1
    i0, i1 = text.index(start_m), text.index(end_m)
    assert i0 < i1
    text = text[:i0] + NEW_ALIGN + text[i1:]

    old_rule = '        "common_domain_rule": "Scheme A local clock aligned per patient to Scheme B epoch clock by pre-verified constant offsets; exact [onset,end] matched target pairs (tol 1e-3 s, endpoints taken from Scheme B); common monitored window timestamps present in BOTH fold test streams (match tol 1e-3 s, times taken from Scheme B); piece ids seg_c split at spacing > 2.0001 s; identical dom_c and identical false_domain (= dom_c minus all_global_seizures_abs) for all 4 cells.",'
    new_rule = '        "common_domain_rule": "Scheme A local concatenated clock mapped to Scheme B epoch clock per EDF file by exact constant offset (clean abs_start minus legacy offset) matched by EDF basename; exact [onset,end] matched target pairs (tol 1e-3 s, endpoints taken from Scheme B); common monitored window timestamps present in BOTH fold test streams (match tol 1e-3 s, times taken from Scheme B); piece ids seg_c split at spacing > 2.0001 s; identical dom_c and identical false_domain (= dom_c minus all_global_seizures_abs) for all 4 cells.",'
    text = replace_once(text, old_rule, new_rule)

    text = replace_once(
        text,
        'assert req_parts == {"1"}, f"This v3 revision executes Part 1 and Part 1b ONLY (Parts 2 and 3 belong to the v2 run); got parts={args.parts}"',
        'assert req_parts == {"1"}, f"This v4 revision executes Part 1 and Part 1b ONLY (Parts 2 and 3 belong to the v2 run); got parts={args.parts}"',
    )

    old_rs = '''        streams_A_aligned, clock_rows = align_schemeA_to_epoch_clock(streams_A, streams_B)
        res["part1_clock_alignment"] = {
            "rule": "Per-patient constant offset (epoch minus local clock) from pairwise fold-onset difference clusters, maximizing (exact [onset,end] pair count, mean common window-end matches); hard gates >=2 exact pairs, spread <1e-3 s, mean common windows >=50, min common windows >=20, unique winner.",
            "per_patient": clock_rows,
        }
        p1 = part1_compute(OV, PA, C, streams_A_aligned, streams_B, all_seiz_B, n_rep, seed,
                           label_A="Scheme A (pdnet_runs)", label_B="Scheme B (main_classbal_eq9)",
                           server_anchors=anchors1, min_pairs=50)
        assert int(p1["n_matched_pairs"]) == sum(int(r["n_exact_matched_pairs_in_patient"]) for r in clock_rows)
        p1b = part1b_overlap_light_wash(OV, PA, C, streams_B, dom_B, all_seiz_B, fold_keys_B, server_anchors=True)
        p1["_tables"]["part1_clock_alignment.csv"] = (list(clock_rows[0].keys()), clock_rows)'''
    new_rs = '''        meta_dir = Path(args.schemeA_meta_dir).expanduser() if args.schemeA_meta_dir else (Path(args.schemeA_base_dir).expanduser() / "pdnet")
        pats_sorted = sorted({st["p"] for st in streams_A})
        meta_A_by_p = load_schemeA_legacy_metas(meta_dir, pats_sorted)
        meta_C_by_p = load_clean_meta_by_p(OV, args.pd_b_run_dir, args.pd_cache, all_seiz_B, pats_sorted)
        print(f"[Part 1] loaded legacy Scheme A metas from {meta_dir} and clean cache metas; mapping per-EDF file offsets...", flush=True)
        b_targets_by_p = {}
        for (p0, k0), stB0 in streams_B.items():
            b_targets_by_p.setdefault(p0, []).append({"p": p0, "k": int(k0), "onset": float(stB0["onset"]), "end": float(stB0["end"])})
        streams_A_aligned, clock_rows, file_clock_rows, skipped_clock_rows = align_schemeA_by_edf_files(
            streams_A, meta_A_by_p, meta_C_by_p, all_seiz_B, b_targets_by_p, C)
        print(f"[Part 1] per-EDF clock mapping PASSED: aligned A folds={len(streams_A_aligned)}/{len(streams_A)}, "
              f"skipped host-missing folds={len(skipped_clock_rows)}, "
              f"sum exact interval pairs={sum(int(r['n_exact_interval_pairs_in_patient']) for r in clock_rows)}", flush=True)
        res["part1_clock_alignment"] = {
            "rule": "Per-EDF-file exact offset (epoch minus local) = clean cache abs_start minus legacy cumulative offset, matched by EDF basename; window epoch gend = abs_start + st/fs + 2.0 s and fold epoch onset/end = host abs_start + (local onset/end - legacy offset). Verified pre-MC by exact local times reconstruction (<1e-6 s), n_samples equality per shared EDF, 100% target containment in all_global_seizures_abs, and >=99.9% is_ictal midpoint containment.",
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
        p1["_tables"]["part1_skipped_clock_folds.csv"] = (["p", "k", "onset_local", "end_local", "reason"], skipped_clock_rows)'''
    text = replace_once(text, old_rs, new_rs)

    # SUMMARY.md clock line
    old_md = '        L.append("- Rule: " + p1["common_domain_rule"] + "\\n")'
    new_md = old_md + '\n        if "part1_clock_alignment" in res:\n            ca = res["part1_clock_alignment"]\n            n_al = sum(int(r["n_a_folds_aligned"]) for r in ca["per_patient"])\n            L.append(f"- Per-EDF clock mapping aligned A folds = {n_al} (skipped host-missing folds = {ca[\'n_skipped_clock_folds\']}); see `part1_clock_alignment.csv` and `part1_edf_file_offsets.csv`.\\n")'
    text = replace_once(text, old_md, new_md)

    # Self-test section 2 replacement
    s2_start = "    # 2) Part 1 & Part 1b end-to-end with REALISTIC early local clock vs epoch clock and 2 s lattice alias traps"
    s2_end = "    # 3) Part 2 end-to-end on synthetic Rep contexts through REAL R verification, scoring, circle brute verify & MC"
    assert text.count(s2_start) == 1 and text.count(s2_end) == 1
    j0, j1 = text.index(s2_start), text.index(s2_end)
    assert j0 < j1
    text = text[:j0] + NEW_SELFTEST_PART1 + text[j1:]

    # main args
    text = replace_once(
        text,
        '    ap.add_argument("--schemeA-base-dir", default=str(home / "simulation" / "epilepsy_repro_full"))',
        '    ap.add_argument("--schemeA-base-dir", default=str(home / "simulation" / "epilepsy_repro_full"))\n    ap.add_argument("--schemeA-meta-dir", default="", help="dir containing <patient>/meta.json for Scheme A legacy npy cache; default <schemeA-base-dir>/pdnet")',
    )
    text = replace_once(
        text,
        '    ap.add_argument("--out", default=str(sim / "offline_gap_mmcd_pair_20270101_p1_v3"))',
        '    ap.add_argument("--out", default=str(sim / "offline_gap_mmcd_pair_20270101_p1_v4"))',
    )
    text = replace_once(
        text,
        '    ap.add_argument("--zip-out", default=str(sim / "offline_gap_mmcd_pair_20270101_p1_v3_review.zip"))',
        '    ap.add_argument("--zip-out", default=str(sim / "offline_gap_mmcd_pair_20270101_p1_v4_review.zip"))',
    )
    text = replace_once(
        text,
        '    ap.add_argument("--parts", default="1", help="this v3 script executes Part 1 + Part 1b only (must be 1)")',
        '    ap.add_argument("--parts", default="1", help="this v4 script executes Part 1 + Part 1b only (must be 1)")',
    )

    assert "align_schemeA_to_epoch_clock" not in text, "old aligner still referenced"
    assert "_p1_v3" not in text, "old _p1_v3 path still referenced"
    assert text.encode("utf-8").decode("utf-8") == text

    out_bytes = text.encode("utf-8")
    DST.write_bytes(out_bytes)
    assert hashlib.sha256(SRC.read_bytes()).hexdigest() == V3_SHA_EXPECT, "v3 was modified!"
    print(f"Wrote {DST.name}: {len(out_bytes)} bytes, SHA256={hashlib.sha256(out_bytes).hexdigest()}")
    print("v3 untouched SHA256 verified:", V3_SHA_EXPECT)


if __name__ == "__main__":
    main()
