#!/usr/bin/env python
"""Local exact circular time-shift randomization on already-downloaded review bundles.

Reconstructs one monitoring-time concatenated circle per (patient, fold_key) so each fold
has exactly ONE binary target event (hit if any rotated alert falls in any of that fold's
target pieces). Only monitoring-domain pieces (target pieces and false-domain pieces) are
concatenated onto the monitoring-time circle, so total length L_f = target + false hours
and FA hours denominator is fixed under every shift. At shift d=0, observed hits, false
events, and false hours are asserted equal to the main offline summary values.

PDNet bundles whose targets were clipped away are explicitly skipped (computed separately).
"""
import json
import math
from collections import OrderedDict
from pathlib import Path

import numpy as np

BASE = Path(r"C:\Users\天选5pro\Desktop\人工智能系统实践报告\fixes_20261229")
IN_DIR = BASE / "extracted_batch1" / "offline"
OUT_DIR = BASE / "exact_random_batch1_local"
N_REP = 5000
SEED = 20261229


def _load_bundle(tag):
    meta = json.loads((IN_DIR / f"{tag}.json").read_text(encoding="utf-8"))
    with np.load(IN_DIR / f"{tag}.npz") as z:
        a = z["alert_t_rel"].astype(np.float64)
        ptr = z["seg_ptr"].astype(np.int64)
    segs = meta["segments"]
    groups = OrderedDict()
    indices = {}
    for i, m in enumerate(segs):
        key = (m["patient"], str(m["fold_key"]))
        indices.setdefault(key, []).append(i)
        groups.setdefault(key, []).append((m, a[ptr[i]:ptr[i + 1]]))
    for key, idxs in indices.items():
        assert idxs == list(range(idxs[0], idxs[0] + len(idxs))), f"non-contiguous fold segments for {key}"
    return meta, groups


def _fold_concat_circle(pieces_with_alerts):
    """Build gapless partition circle [0, L_tot) of concatenated target/false pieces.

    Each element of pieces_with_alerts is (a_rel, b_rel, is_target, alerts_in_piece_rel).
    Pieces are laid end-to-end in given order; alerts inside each piece shift by its offset.
    """
    p_starts = []
    p_is_t = []
    a_out = []
    cursor = 0.0
    for a0, b0, is_t, ar in pieces_with_alerts:
        w = float(b0) - float(a0)
        if w <= 0:
            continue
        p_starts.append(cursor)
        p_is_t.append(bool(is_t))
        if len(ar):
            mapped = cursor + (np.asarray(ar, dtype=np.float64) - float(a0))
            mapped = np.clip(mapped, cursor, cursor + w - 1e-9)
            a_out.append(mapped)
        cursor += w
    p_starts_arr = np.asarray(p_starts, dtype=np.float64)
    p_t_arr = np.asarray(p_is_t, dtype=bool)
    a_arr = np.concatenate(a_out) if a_out else np.empty(0, dtype=np.float64)
    return cursor, p_starts_arr, p_t_arr, a_arr


def _build_fold_models(groups):
    models = []
    n_empty_target = 0
    for (p, fk), items in groups.items():
        concat_clean = []
        for m, ar in items:
            L = float(m["L"])
            tp = sorted([(float(x[0]), float(x[1])) for x in m["target_intervals_rel"]])
            fp = sorted([(float(x[0]), float(x[1])) for x in m["fa_intervals_rel"]])
            all_p = sorted([(a, b, True) for a, b in tp] + [(a, b, False) for a, b in fp])
            last_end = 0.0
            avail = np.ones(len(ar), dtype=bool)
            for a0, b0, is_t in all_p:
                a_eff = max(a0, last_end)
                b_eff = min(b0, L)
                if b_eff > a_eff + 1e-9:
                    if is_t:
                        sel = avail & (ar >= a_eff - 1e-6) & (ar < b_eff - 1e-6)
                    else:
                        sel = avail & (ar >= a_eff - 1e-6) & (ar <= b_eff + 1e-6)
                    concat_clean.append((a_eff, b_eff, is_t, ar[sel]))
                    avail = avail & ~sel
                last_end = max(last_end, b0)
        L_tot, pst, pt, ac = _fold_concat_circle(concat_clean)
        t_len = float(sum(b - a for (a, b, is_t, _ar) in concat_clean if is_t))
        if t_len <= 1e-6:
            n_empty_target += 1
        models.append({"patient": p, "fold_key": fk, "L": L_tot, "p_starts": pst, "p_is_t": pt, "alerts": ac, "t_len": t_len})
    return models, n_empty_target


def _score_models(models, U_matrix):
    """U_matrix shape (n_shifts, n_models) fractional positions in [0,1). Returns hits, fa per replicate row."""
    B = U_matrix.shape[0]
    hits = np.zeros(B, dtype=np.int64)
    fa = np.zeros(B, dtype=np.int64)
    for mi, m in enumerate(models):
        L = m["L"]
        ar = m["alerts"]
        if L <= 0 or len(ar) == 0 or len(m["p_starts"]) == 0:
            continue
        d = U_matrix[:, mi] * L
        rot = np.mod(ar[None, :] + d[:, None], L)
        idx = np.searchsorted(m["p_starts"], rot, side="right") - 1
        idx = np.clip(idx, 0, len(m["p_starts"]) - 1)
        ist = m["p_is_t"][idx]
        hits += ist.any(axis=1).astype(np.int64)
        fa += (~ist).sum(axis=1).astype(np.int64)
    return hits, fa


def _p_upper(null_vals, obs):
    n = len(null_vals)
    ge = int(np.sum(null_vals >= obs))
    return (1.0 + ge) / float(n + 1), ge, n


def run_one_bundle(tag, ref, n_rep=N_REP, seed=SEED):
    _, groups = _load_bundle(tag)
    models, n_empty_t = _build_fold_models(groups)
    n_folds = len(models)
    assert n_folds == int(ref["folds"]), (tag, n_folds, ref["folds"])
    rng = np.random.default_rng(seed)
    U0 = np.zeros((1, n_folds), dtype=np.float64)
    obs_h_arr, obs_fa_arr = _score_models(models, U0)
    obs_hits = int(obs_h_arr[0])
    obs_fa = int(obs_fa_arr[0])
    # Compute exact false hours from piece lengths in p_starts partition
    obs_fa_hours = 0.0
    tot_t_hours = 0.0
    for m in models:
        st = m["p_starts"]
        ist = m["p_is_t"]
        bounds = np.concatenate([st, [m["L"]]])
        lens = np.diff(bounds)
        tot_t_hours += float(lens[ist].sum()) / 3600.0
        obs_fa_hours += float(lens[~ist].sum()) / 3600.0
    ref_hits = int(ref["hits"]) if "hits" in ref else int(ref["total_hits"])
    ref_fa = int(ref["fa"]) if "fa" in ref else int(ref["total_assigned_false_events"])
    ref_fh = float(ref["fa_hours"]) if "fa_hours" in ref else float(ref["assigned_interictal_hours"])
    assert obs_hits == ref_hits, (tag, "hits mismatch", obs_hits, ref_hits)
    assert obs_fa == ref_fa, (tag, "fa mismatch", obs_fa, ref_fa)
    assert abs(obs_fa_hours - ref_fh) < 1e-6, (tag, "fh mismatch", obs_fa_hours, ref_fh)

    pats = sorted({m["patient"] for m in models})
    out_scopes = {}
    for scope, off in (("fold", 0), ("patient", 100000)):
        if scope == "fold":
            U = rng.random(size=(n_rep, n_folds))
        else:
            pu = rng.random(size=(n_rep, len(pats)))
            pmap = {p: i for i, p in enumerate(pats)}
            U = np.empty((n_rep, n_folds), dtype=np.float64)
            for mi, m in enumerate(models):
                U[:, mi] = pu[:, pmap[m["patient"]]]
        null_h, null_fa = _score_models(models, U)
        p_up, ge_up, nn = _p_upper(null_h, obs_hits)
        p_lo = (1.0 + int(np.sum(null_h <= obs_hits))) / float(nn + 1)
        exact_mask = (null_fa == obs_fa)
        n_exact = int(exact_mask.sum())
        p_exact = ((1.0 + int(np.sum(null_h[exact_mask] >= obs_hits)) / float(n_exact + 1)) if n_exact >= 30 else None)
        null_h_mean = float(null_h.mean())
        null_fa_mean = float(null_fa.mean())
        obs_fa_hours = float(obs_fa_hours)
        out_scopes[scope] = {
            "obs_hits": obs_hits, "n_targets": n_folds,
            "obs_sn": obs_hits / n_folds if n_folds else float("nan"),
            "null_expected_hits": null_h_mean,
            "null_expected_sn": null_h_mean / n_folds if n_folds else float("nan"),
            "p_upper_better_than_random": p_up,
            "p_upper_formatted": (f"<={1.0/(nn+1):.4g}" if ge_up == 0 else f"{p_up:.4g}"),
            "p_lower_worse_than_random": p_lo,
            "obs_fa": obs_fa, "fixed_fa_hours": obs_fa_hours,
            "obs_far_per_h": (obs_fa / obs_fa_hours) if obs_fa_hours > 0 else float("nan"),
            "null_mean_fa": null_fa_mean,
            "null_mean_far_per_h": (null_fa_mean / obs_fa_hours) if obs_fa_hours > 0 else float("nan"),
            "exact_same_fa_replicates": n_exact,
            "p_upper_exact_same_fa": p_exact,
            "n_rep": n_rep,
        }
    return {
        "tag": tag, "n_folds": n_folds, "folds_without_recorded_target_piece": n_empty_t,
        "target_hours_total": tot_t_hours, "false_hours_total": obs_fa_hours,
        "scopes": out_scopes,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    s = json.loads((IN_DIR / "offline_review_summary.json").read_text(encoding="utf-8"))
    jobs = []

    for lb, rdata in s["repnet_P0_8_by_run"].items():
        pcm = rdata["paper_convention_metrics"]["all_used_patients"]
        for mname, ref in pcm.items():
            tag = f"repnet_{lb}_{mname}"
            if (IN_DIR / f"{tag}.json").exists() and mname != "base_eval":
                jobs.append((tag, ref, "repnet_main_metrics"))

    pols = s["hetero_P0_3_and_rename"]["clean_causal_user_alert_policies"]
    for pol in pols:
        for key, suf in (("policyA_immediate_predictor_alert_to_user", "policyA_immediate"),
                         ("policyB_causal_gate_confirmed_user_alert", "policyB_confirmed")):
            tag = f"hetero_{pol['mode']}_{pol['gating']}_{suf}"
            if (IN_DIR / f"{tag}.json").exists():
                ref = dict(pol[key])
                ref["folds"] = int(ref["folds"])
                jobs.append((tag, ref, f"hetero_policy_{suf}"))

    results = []
    for i, (tag, ref, fam) in enumerate(jobs, 1):
        res = run_one_bundle(tag, ref, n_rep=N_REP, seed=SEED + i * 13)
        res["family"] = fam
        results.append(res)
        f = res["scopes"]["fold"]
        p = res["scopes"]["patient"]
        print(f"[{i}/{len(jobs)}] {tag}: obs={f['obs_hits']}/{f['n_targets']} (null_exp={f['null_expected_hits']:.1f}) "
              f"p_fold={f['p_upper_formatted']} p_pat={p['p_upper_formatted']} "
              f"FA={f['obs_fa']} (null_FA={f['null_mean_fa']:.1f}) exactFA_n={f['exact_same_fa_replicates']}", flush=True)

    # Cross-check independence: skip tags with same model/policy duplicated (saved_mmcd vs causal_mmcd)
    out = {
        "method": "Monitoring-time concatenated circular time-shift per fold; 1 binary target per fold; fixed FA-hour denominator; d=0 asserted equal to main summary hits/FA/false-hours.",
        "n_rep": N_REP, "seed": SEED,
        "skipped_pdnet_bundles_reason": "pdnet_det_clean_unseen and pdnet_pred_event_dedup_fixed had target intervals clipped to dom_u inside bundle builder; PDNet exact randomization computed directly on server from original NPZ/meta.",
        "verified_d0_exact_match_bundle_count": len(results),
        "results": results,
    }
    from fix_common_20261229 import atomic_write_json, atomic_write_text, write_csv, make_zip
    atomic_write_json(OUT_DIR / "exact_random_summary.json", out)

    rows = []
    md = ["# 精确循环时间平移随机检验（监测时间拼接圆环，d=0 已与主汇总逐项核验一致）", "",
          f"- 重复次数 B={N_REP}，fold 独立相位与 patient 共享相位两种尺度；每个 fold 严格 1 个二值命中目标。",
          "- 除总体优于随机 p 外，另给出 `p_exact_fa`：仅在随机平移产生**完全相同误报次数**的样本子集上的单侧 p（≥30 个匹配样本才报告，否则记 None 并列出样本数）。", ""]
    for r in results:
        for sc in ("fold", "patient"):
            s0 = r["scopes"][sc]
            pe = s0["p_upper_exact_same_fa"]
            pe_str = f"{pe:.4g}" if pe is not None else f"None(n={s0['exact_same_fa_replicates']})"
            md.append(f"- `{r['tag']}` [{sc}]: 观测 {s0['obs_hits']}/{s0['n_targets']} (Sn={100*s0['obs_sn']:.2f}%)，"
                      f"随机期望 {s0['null_expected_hits']:.2f} ({100*s0['null_expected_sn']:.2f}%)，单侧 p={s0['p_upper_formatted']}；"
                      f"FA={s0['obs_fa']}（随机均值 {s0['null_mean_fa']:.2f}），同误报次数子集 p={pe_str}（n={s0['exact_same_fa_replicates']}）")
            rows.append({"tag": r["tag"], "family": r["family"], "shift_scope": sc,
                         **{k: v for k, v in s0.items()}})
    atomic_write_text(OUT_DIR / "exact_random_summary.md", "\n".join(md) + "\n")
    write_csv(OUT_DIR / "exact_random_summary.csv", list(rows[0].keys()), rows)
    make_zip(OUT_DIR / "exact_random_local_review.zip", [
        OUT_DIR / "exact_random_summary.json", OUT_DIR / "exact_random_summary.md", OUT_DIR / "exact_random_summary.csv"])
    print("LOCAL EXACT RANDOM DONE ->", OUT_DIR)


if __name__ == "__main__":
    main()
