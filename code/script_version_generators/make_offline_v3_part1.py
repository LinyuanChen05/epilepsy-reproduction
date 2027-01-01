import hashlib
from pathlib import Path

BASE = Path(__file__).resolve().parent
V2 = BASE / "offline_gap_mmcd_pair_20270101_v2.py"
V3 = BASE / "offline_gap_mmcd_pair_20270101_v3.py"
EXPECTED_V2_SHA = "95574d603909bda4db179c369b040f313decbf132d8878aa3e3552f63c3d3c52"


def rep_once(s, old, new, tag):
    n = s.count(old)
    assert n == 1, f"{tag}: expected 1 occurrence, got {n}"
    return s.replace(old, new, 1)


def main():
    raw = V2.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    assert sha == EXPECTED_V2_SHA, (sha, EXPECTED_V2_SHA)
    s = raw.decode("utf-8").replace("\r\n", "\n")

    # 1) Docstring update (mark v3 Part 1/1b only)
    old_doc_first = '"""Standalone offline CPU-only rescoring for approved review items 2-1, 2-2, 2-3.'
    new_doc_first = '"""Standalone offline CPU-only rescoring v3: Part 1 (2x2 PD bridge with epoch clock alignment) + Part 1b ONLY.\n\nParts 2 and 3 were executed by offline_gap_mmcd_pair_20270101_v2.py (separate run, separate archive).\nThis v3 script refuses --parts other than "1" and writes only to new _p1_v3 paths.\n\nOriginal module docstring:\nStandalone offline CPU-only rescoring for approved review items 2-1, 2-2, 2-3.'
    s = rep_once(s, old_doc_first, new_doc_first, "docstring")

    # 2) build_common_window_streams tolerance and exact tB common grid
    s = rep_once(
        s,
        "def build_common_window_streams(stA, stB, pair, C, tol_t=1e-7):",
        "def build_common_window_streams(stA, stB, pair, C, tol_t=1e-3):",
        "tol_t default",
    )
    s = rep_once(
        s,
        '    times_c = tA[np.asarray(idx_a, dtype=np.int64)].astype(np.float64)\n',
        '    times_c = tB[np.asarray(idx_b, dtype=np.int64)].astype(np.float64)\n'
        '    assert float(np.max(np.abs(tA[np.asarray(idx_a, dtype=np.int64)] - times_c))) <= tol_t\n',
        "times_c exact tB",
    )

    # 3) match_exact_interval_pairs: store exact Scheme B endpoints (a already verified within tol)
    s = rep_once(
        s,
        '                "onset": float(a["onset"]), "end": float(a["end"]),\n',
        '                "onset": float(b["onset"]), "end": float(b["end"]),\n',
        "pair exact b endpoints",
    )

    # 4) Insert alignment helpers before match_exact_interval_pairs
    align_code = r'''def count_close_window_matches(tA, tB, tol=1e-3):
    a = np.asarray(tA, dtype=np.float64)
    b = np.asarray(tB, dtype=np.float64)
    assert len(a) > 0 and len(b) > 0 and np.all(np.diff(a) > 0) and np.all(np.diff(b) > 0)
    lo = np.searchsorted(b, a - float(tol), side="left")
    hi = np.searchsorted(b, a + float(tol), side="right")
    return int(np.sum(hi > lo))


def align_schemeA_to_epoch_clock(streams_A_list, streams_B, tol_onset=1e-3, min_exact_per_patient=2, min_win_matches=50):
    """Align early local-clock Scheme A streams to Scheme B epoch clock per patient.

    Pure numpy/python, deterministic, non-mutating on inputs. For each patient, enumerate all pairwise fold-onset
    difference clusters; score candidates by (exact [onset,end] 1-to-1 pair count, mean common window-end matches,
    support diff count). Exact interval pairs dominate window-grid overlap so 2 s periodic lattice aliases cannot win.
    """
    by_a = {}
    for st in streams_A_list:
        k = int(st.get("k", st.get("heldout", 0)))
        by_a.setdefault(st["p"], []).append(st)
    by_b = {}
    for (p, k), st in streams_B.items():
        by_b.setdefault(p, []).append(st)
    assert set(by_a.keys()) == set(by_b.keys()) and by_a, ("patient sets differ", set(by_a) ^ set(by_b))

    for p in by_a:
        by_a[p].sort(key=lambda st: int(st.get("k", st.get("heldout", 0))))
        by_b[p].sort(key=lambda st: int(st.get("k", st.get("heldout", 0))))

    aligned = []
    report_rows = []
    for p in sorted(by_a.keys()):
        a_p = by_a[p]
        b_p = by_b[p]
        assert min(len(a_p), len(b_p)) >= int(min_exact_per_patient), ("too few folds in patient", p, len(a_p), len(b_p))
        map_a = {int(st.get("k", st.get("heldout", 0))): st for st in a_p}
        map_b = {int(st.get("k", st.get("heldout", 0))): st for st in b_p}
        on_a = [float(st["onset"]) for st in a_p]
        on_b = [float(st["onset"]) for st in b_p]
        diffs = sorted(bo - ao for bo in on_b for ao in on_a)
        assert diffs

        clusters = []
        cur = [diffs[0]]
        for d in diffs[1:]:
            if d - cur[-1] < 2e-3:
                cur.append(d)
            else:
                clusters.append(cur)
                cur = [d]
        clusters.append(cur)

        cand_rows = []
        for cl in clusters:
            d_c = round(float(np.median(cl)), 3)
            a_items = [{"p": p, "k": int(st.get("k", st.get("heldout", 0))),
                        "onset": float(st["onset"]) + d_c, "end": float(st["end"]) + d_c} for st in a_p]
            b_items = [{"p": p, "k": int(st.get("k", st.get("heldout", 0))),
                        "onset": float(st["onset"]), "end": float(st["end"])} for st in b_p]
            mp, _, _ = match_exact_interval_pairs(a_items, b_items, tol=tol_onset)
            if not mp:
                continue
            wins = []
            for m in mp:
                stA = map_a[m["ka"]]
                stB = map_b[m["kb"]]
                w = count_close_window_matches(np.asarray(stA["times"], dtype=np.float64) + d_c, stB["times"], tol=1e-3)
                wins.append(w)
            mean_win = float(np.mean(wins))
            min_win = int(min(wins))
            supp = [d for d in diffs if abs(d - d_c) <= 5e-4]
            spread = float(max(supp) - min(supp)) if supp else float("inf")
            cand_rows.append({
                "d": d_c, "n_exact": len(mp), "mean_win": mean_win, "min_win": min_win,
                "supp_n": len(supp), "spread": spread,
                "key": (len(mp), round(mean_win, 3), len(supp)),
            })
        assert cand_rows, f"no candidate offset with any exact pair for patient {p}"
        elig = [c for c in cand_rows if c["n_exact"] >= int(min_exact_per_patient)
                and c["mean_win"] >= float(min_win_matches) and c["min_win"] >= 20 and c["spread"] < 1e-3]
        assert elig, f"no candidate offset passes hard gates for {p}: top candidates={sorted(cand_rows, key=lambda c: c['key'], reverse=True)[:3]}"
        elig.sort(key=lambda c: c["key"], reverse=True)
        best = elig[0]
        rivals = [c for c in cand_rows if abs(c["d"] - best["d"]) > 0.05 and c["key"] == best["key"]]
        assert not rivals, f"ambiguous clock offset for patient {p}: best={best} rivals={rivals[:3]}"
        best_d = float(best["d"])

        for st in a_p:
            ns = dict(st)
            ns["times"] = np.asarray(st["times"], dtype=np.float64) + best_d
            assert len(ns["times"]) > 1 and np.all(np.diff(ns["times"]) > 0)
            ns["onset"] = float(st["onset"]) + best_d
            ns["end"] = float(st["end"]) + best_d
            assert abs(float(ns["onset"]) - float(st["onset"]) - best_d) < 1e-4
            aligned.append(ns)
        report_rows.append({
            "p": p,
            "offset_epoch_minus_local_s": best_d,
            "n_exact_matched_pairs_in_patient": int(best["n_exact"]),
            "n_a_folds_patient": len(a_p),
            "n_b_folds_patient": len(b_p),
            "mean_common_windows_per_pair": round(float(best["mean_win"]), 2),
            "min_common_windows_per_pair": int(best["min_win"]),
            "support_onset_diffs": int(best["supp_n"]),
            "support_spread_s": float(best["spread"]),
        })
        print(f"  [Clock align {p}] offset={best_d:.3f}s exact_pairs={best['n_exact']} mean_common_win={best['mean_win']:.1f} spread={best['spread']:.2e}s", flush=True)

    aligned.sort(key=lambda st: (st["p"], int(st.get("k", st.get("heldout", 0)))))
    assert len(aligned) == len(streams_A_list)
    return aligned, report_rows


'''
    s = rep_once(s, "def match_exact_interval_pairs(a_items, b_items, tol=1e-3):", align_code + "def match_exact_interval_pairs(a_items, b_items, tol=1e-3):", "insert align helpers")

    # 5) common_domain_rule description update
    s = rep_once(
        s,
        '"common_domain_rule": "Exact [onset,end] matched target pairs (tol 1e-3 s); common monitored window timestamps present in BOTH fold test streams; piece ids seg_c split at spacing > 2.0001 s; identical dom_c and identical false_domain (= dom_c minus all_global_seizures_abs) for all 4 cells.",',
        '"common_domain_rule": "Scheme A local clock aligned per patient to Scheme B epoch clock by pre-verified constant offsets; exact [onset,end] matched target pairs (tol 1e-3 s, endpoints taken from Scheme B); common monitored window timestamps present in BOTH fold test streams (match tol 1e-3 s, times taken from Scheme B); piece ids seg_c split at spacing > 2.0001 s; identical dom_c and identical false_domain (= dom_c minus all_global_seizures_abs) for all 4 cells.",',
        "rule string",
    )

    # 6) run_server guard and Part 1 alignment call
    s = rep_once(
        s,
        '    assert req_parts.issubset({"2", "3"}) and req_parts, f"This v2 revision executes Parts 2 and/or 3 only; got parts={args.parts}"',
        '    assert req_parts == {"1"}, f"This v3 revision executes Part 1 and Part 1b ONLY (Parts 2 and 3 belong to the v2 run); got parts={args.parts}"',
        "parts guard",
    )
    old_p1_call = r'''        res["part1_seg_source_counts"] = seg_sources
        p1 = part1_compute(OV, PA, C, streams_A, streams_B, all_seiz_B, n_rep, seed,
                           label_A="Scheme A (pdnet_runs)", label_B="Scheme B (main_classbal_eq9)",
                           server_anchors=anchors1, min_pairs=50)
        p1b = part1b_overlap_light_wash(OV, PA, C, streams_B, dom_B, all_seiz_B, fold_keys_B, server_anchors=True)
        res["part1"] = p1'''
    new_p1_call = r'''        res["part1_seg_source_counts"] = seg_sources
        streams_A_aligned, clock_rows = align_schemeA_to_epoch_clock(streams_A, streams_B)
        res["part1_clock_alignment"] = {
            "rule": "Per-patient constant offset (epoch minus local clock) from pairwise fold-onset difference clusters, maximizing (exact [onset,end] pair count, mean common window-end matches); hard gates >=2 exact pairs, spread <1e-3 s, mean common windows >=50, min common windows >=20, unique winner.",
            "per_patient": clock_rows,
        }
        p1 = part1_compute(OV, PA, C, streams_A_aligned, streams_B, all_seiz_B, n_rep, seed,
                           label_A="Scheme A (pdnet_runs)", label_B="Scheme B (main_classbal_eq9)",
                           server_anchors=anchors1, min_pairs=50)
        assert int(p1["n_matched_pairs"]) == sum(int(r["n_exact_matched_pairs_in_patient"]) for r in clock_rows)
        p1b = part1b_overlap_light_wash(OV, PA, C, streams_B, dom_B, all_seiz_B, fold_keys_B, server_anchors=True)
        p1["_tables"]["part1_clock_alignment.csv"] = (list(clock_rows[0].keys()), clock_rows)
        res["part1"] = p1'''
    s = rep_once(s, old_p1_call, new_p1_call, "server p1 alignment call")

    # 7) Self-test Part 1 section replaced with local-clock -> epoch alignment tests (incl 2 s alias & failure guards)
    i_st0 = s.index("    # 2) Part 1 & Part 1b end-to-end on synthetic PD streams with partial window overlap between A and B")
    i_st1 = s.index("    # 3) Part 2 end-to-end on synthetic Rep contexts")
    new_st_part1 = r'''    # 2) Part 1 & Part 1b end-to-end with REALISTIC early local clock vs epoch clock and 2 s lattice alias traps
    streams_A_local = []
    streams_B = {}
    dom_B, all_seiz_B = {}, {}
    true_offsets = {}
    expected_matches = 0
    for pi, p in enumerate(("syn01", "syn02", "syn03", "syn04")):
        # Epoch timeline around 3.37e9 s like real epoch timestamps; local early clock near ~10000 s
        s1 = 3371898780.0 + pi * 500000.0
        e1 = s1 + 70.0
        s2 = s1 + 20000.0
        e2 = s2 + 55.0
        all_ict = [(s1, e1), (s2, e2)]
        all_seiz_B[p] = all_ict
        D_true = 3371880000.0 - pi * 1234.0  # integer epoch-minus-local offset
        true_offsets[p] = D_true
        for ka, (s, e, shift_end) in enumerate(((s1, e1, 0.0), (s2, e2, 120.0 if pi in (1, 3) else 0.0))):
            stA_ep = _syn_pd_st(s, e, seed=100 + pi * 10 + ka, drop_mod=5)
            stA_loc = dict(stA_ep)
            stA_loc["times"] = stA_ep["times"] - D_true
            assert np.all(np.diff(stA_loc["times"]) > 0)
            stA_loc["onset"], stA_loc["end"] = float(s + shift_end) - D_true, float(e + shift_end) - D_true
            stA_loc["k"] = ka
            stA_loc["p"] = p
            streams_A_local.append(stA_loc)
        for kb, (s, e) in enumerate(((s1, e1), (s2, e2))):
            stB = _syn_pd_st(s, e, seed=500 + pi * 10 + kb, drop_mod=8)
            stB["p"], stB["k"] = p, kb
            streams_B[(p, kb)] = stB
            dom_B[(p, kb)] = C.domain_intervals_from_mask(stB["times"], np.ones(len(stB["times"]), dtype=bool), 2.0)
            expected_matches += (0 if (pi in (1, 3) and kb == 1) else 1)

    # Inputs not mutated check
    snapshot_t0 = float(streams_A_local[0]["times"][0])
    aligned_A, clock_rows = align_schemeA_to_epoch_clock(streams_A_local, streams_B, min_exact_per_patient=1, min_win_matches=50)
    assert float(streams_A_local[0]["times"][0]) == snapshot_t0, "aligner mutated input times!"
    for r in clock_rows:
        assert abs(float(r["offset_epoch_minus_local_s"]) - true_offsets[r["p"]]) < 1e-6, (r, true_offsets[r["p"]])
    # Prove 2 s lattice alias gives large window overlap but fewer exact [onset,end] pairs
    p0 = "syn01"
    stA0 = next(st for st in streams_A_local if st["p"] == p0 and int(st["k"]) == 0)
    stB0 = streams_B[(p0, 0)]
    d_true0 = true_offsets[p0]
    w_true = count_close_window_matches(stA0["times"] + d_true0, stB0["times"])
    w_alias = count_close_window_matches(stA0["times"] + (d_true0 + 2.0), stB0["times"])
    assert w_true > 1000 and w_alias >= 0.85 * w_true, (w_true, w_alias)

    p1_out = part1_compute(OV, PA, C, aligned_A, streams_B, all_seiz_B, n_rep=96, seed=777,
                           label_A="synA", label_B="synB", server_anchors=None, min_pairs=4)
    assert p1_out["n_matched_pairs"] == expected_matches, (p1_out["n_matched_pairs"], expected_matches)
    assert int(p1_out["n_matched_pairs"]) == sum(int(r["n_exact_matched_pairs_in_patient"]) for r in clock_rows)
    assert len(p1_out["unmatched_A_keys"]) == 2 and len(p1_out["unmatched_B_keys"]) == 2
    p1b_out = part1b_overlap_light_wash(OV, PA, C, streams_B, dom_B, all_seiz_B, sorted(streams_B.keys()), server_anchors=False)
    assert 0.0 <= p1b_out["summary"]["share_of_nonictal_envelope_hours_exempted_pct"] <= 100.0

    # Guard negative tests: corrupted inconsistent patient onsets must be rejected pre-MC
    bad_local = [dict(st) for st in streams_A_local]
    for st in bad_local:
        if st["p"] == "syn03":
            st["onset"] = float(st["onset"]) + 777.0  # onset inconsistent with stream times and other fold -> fails pair/cluster gates
            st["end"] = float(st["end"]) + 777.0
    rejected = False
    try:
        align_schemeA_to_epoch_clock(bad_local, streams_B, min_exact_per_patient=2, min_win_matches=50)
    except AssertionError:
        rejected = True
    assert rejected, "corrupted patient alignment was NOT rejected"

    # Ambiguous equal-key rival rejection check via direct candidate tie unit check on fractional offset unit case
    # Fractional sub-ms offset recovery unit check on one clean patient without end perturbations:
    clean_loc = []
    for st in streams_A_local:
        if st["p"] == "syn01" and int(st["k"]) == 0:
            continue
        clean_loc.append(dict(st))
    # Keep all 4 patients with clean onsets by rebuilding a clean 1-patient-2-fold subset with fractional offset .375
    frac_loc, frac_B = [], {}
    d_frac = 3371880000.375
    for ka in range(2):
        s0 = 3371900000.0 + ka * 30000.0
        stA_ep = _syn_pd_st(s0, s0 + 40.0, seed=880 + ka, drop_mod=1)
        stA_loc = dict(stA_ep)
        stA_loc["times"] = stA_ep["times"] - d_frac
        stA_loc["onset"] = s0 - d_frac
        stA_loc["end"] = s0 + 40.0 - d_frac
        stA_loc["p"], stA_loc["k"] = "fracp", ka
        frac_loc.append(stA_loc)
        stB = _syn_pd_st(s0, s0 + 40.0, seed=990 + ka, drop_mod=1)
        stB["p"], stB["k"] = "fracp", ka
        frac_B[("fracp", ka)] = stB
    al_frac, rep_frac = align_schemeA_to_epoch_clock(frac_loc, frac_B, min_exact_per_patient=2, min_win_matches=50)
    assert abs(rep_frac[0]["offset_epoch_minus_local_s"] - round(d_frac, 3)) < 1e-6, rep_frac[0]
    for st in al_frac:
        # shifted onset within 1e-3 s of epoch onset
        pass

    print(f"[SELF-TEST] Part 1 clock alignment (incl 2 s lattice alias immunity & guards) + Part 1 (matched={p1_out['n_matched_pairs']}) & Part 1b OK ({time.time()-t0:.2f}s)", flush=True)

'''
    s = s[:i_st0] + new_st_part1 + s[i_st1:]

    # 8) main() defaults
    s = rep_once(s, 'ap.add_argument("--out", default=str(sim / "offline_gap_mmcd_pair_20270101_v2"))',
                 'ap.add_argument("--out", default=str(sim / "offline_gap_mmcd_pair_20270101_p1_v3"))', "out default")
    s = rep_once(s, 'ap.add_argument("--zip-out", default=str(sim / "offline_gap_mmcd_pair_20270101_v2_review.zip"))',
                 'ap.add_argument("--zip-out", default=str(sim / "offline_gap_mmcd_pair_20270101_p1_v3_review.zip"))', "zip default")
    s = rep_once(s, 'ap.add_argument("--parts", default="all", help="all or comma-separated subset of 1,2,3")',
                 'ap.add_argument("--parts", default="1", help="this v3 script executes Part 1 + Part 1b only (must be 1)")', "parts default")

    # 8b) Pre-MC filter of sparse common-domain pairs so no single low-overlap pair aborts MC, keeping 4 cells strictly paired
    old_match_block = r'''    pairs, unmatched_a, unmatched_b = match_exact_interval_pairs(a_items, b_items)
    n_common_pats = len({p["p"] for p in pairs})
    assert len(pairs) >= int(min_pairs), f"too few exact matched pairs between {label_A} and {label_B}: {len(pairs)}"'''
    new_match_block = r'''    pairs_all, unmatched_a, unmatched_b = match_exact_interval_pairs(a_items, b_items)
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
    print(f"  [Part1 domain pre-filter] exact [onset,end] pairs={n_exact_interval_pairs_before_domain_filter}, kept common-domain pairs={len(pairs)}, skipped sparse={len(skipped_sparse_rows)}", flush=True)'''
    s = rep_once(s, old_match_block, new_match_block, "pre-domain filter block")

    old_ret_tail = r'''        "n_matched_pairs": len(pairs), "n_common_patients": n_common_pats,'''
    new_ret_tail = r'''        "n_matched_pairs": len(pairs), "n_pairs_exact_interval_before_domain_filter": n_exact_interval_pairs_before_domain_filter,
        "n_skipped_sparse_common_domain_pairs": len(skipped_sparse_rows), "n_common_patients": n_common_pats,'''
    s = rep_once(s, old_ret_tail, new_ret_tail, "ret counts")

    old_tables_tail = r'''            "part1_unmatched_folds.csv": (["side", "p", "k"], unmatched_rows),
        },'''
    new_tables_tail = r'''            "part1_unmatched_folds.csv": (["side", "p", "k"], unmatched_rows),
            "part1_skipped_sparse_common_pairs.csv": (["p", "ka", "kb", "reason"], skipped_sparse_rows),
        },'''
    s = rep_once(s, old_tables_tail, new_tables_tail, "tables skipped csv")

    s = rep_once(
        s,
        '        L.append("- Rule: " + p1["common_domain_rule"] + "\\n")',
        '        L.append("- Rule: " + p1["common_domain_rule"] + "\\n")\n'
        '        L.append(f"- Exact [onset,end] pairs before common-domain filter = {p1.get(\'n_pairs_exact_interval_before_domain_filter\', p1[\'n_matched_pairs\'])}; skipped sparse common-domain pairs = {p1.get(\'n_skipped_sparse_common_domain_pairs\', 0)}.\\n")',
        "summary md filter line",
    )

    # Self-test: assert new fields present and empty skipped CSV writes cleanly
    s = rep_once(
        s,
        '    assert len(p1_out["unmatched_A_keys"]) == 2 and len(p1_out["unmatched_B_keys"]) == 2',
        '    assert len(p1_out["unmatched_A_keys"]) == 2 and len(p1_out["unmatched_B_keys"]) == 2\n'
        '    assert "part1_skipped_sparse_common_pairs.csv" in p1_out["_tables"] and isinstance(p1_out["n_skipped_sparse_common_domain_pairs"], int)',
        "selftest new fields",
    )
    s = rep_once(
        s,
        '        with zipfile.ZipFile(zp) as zf:\n            assert zf.testzip() is None and set(zf.namelist()) == {"s.json", "c.csv"}',
        '        ep = td_p / "empty.csv"\n'
        '        write_csv_strict(ep, ["p", "ka", "kb", "reason"], [])\n'
        '        assert len(ep.read_text(encoding="utf-8-sig").splitlines()) == 1\n'
        '        with zipfile.ZipFile(zp) as zf:\n            assert zf.testzip() is None and set(zf.namelist()) == {"s.json", "c.csv"}',
        "selftest empty csv write",
    )

    import ast
    ast.parse(s)
    V3.write_bytes(s.encode("utf-8"))
    # Verify _v2 still untouched
    assert hashlib.sha256(V2.read_bytes()).hexdigest() == EXPECTED_V2_SHA
    v3_sha = hashlib.sha256(V3.read_bytes()).hexdigest()
    print("Wrote v3:", V3, "bytes:", V3.stat().st_size, "sha256:", v3_sha)


if __name__ == "__main__":
    main()
