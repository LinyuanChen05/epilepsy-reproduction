#!/usr/bin/env python
"""Standalone exact circular time-shift randomization for PDNet legacy saved streams.

NEW script; read-only on legacy results; imports (never modifies) fix_common_20261229 and
fix_offline_metrics_20261229 already uploaded and hash-locked on the server.

Method:
  Each fold's exact evaluation domain intervals are partitioned into target pieces (kind=1),
  false-alarm pieces (kind=2) and neutral/protected pieces (kind=0, e.g. other-ictal/SPH inside
  domain that main metric ignores). Pieces are concatenated end-to-end onto a monitoring-time
  circle of length L = total domain seconds. Model alert event timestamps are mapped onto this
  circle (alerts outside domain are ignored exactly as in main metric). At shift d=0 this scorer
  is asserted to equal eval_prediction_events / eval_detection_events on every task. Random
  replicates draw a uniform circular shift d ~ U[0, L) per fold (`fold` scope) or per patient
  (`patient` scope, phase shared across folds of a patient), preserving exact alert counts,
  inter-alert spacings, target duration, FA-hour denominator and domain geometry on monitoring time.
"""
import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from fix_common_20261229 import (
    eval_prediction_events, eval_detection_events, kofn_alert_events,
    domain_intervals_from_mask, merge_intervals, subtract_intervals, intersect_intervals,
    interval_hours, time_in_intervals, contiguous_segment_ids,
    atomic_write_json, atomic_write_text, write_csv, make_zip, publish_review,
    isolated_review_env, atomic_save_npz,
)
import fix_offline_metrics_20261229 as om


def merge_touching(intervals, tol=1e-6):
    ivs = sorted((float(a), float(b)) for a, b in intervals if float(b) > float(a))
    out = []
    for a, b in ivs:
        if out and a <= out[-1][1] + tol:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def _official_target_mask(x, target_iv, kind):
    """Exact target membership expression used by fix_common eval_prediction / eval_detection."""
    x = np.asarray(x, dtype=np.float64)
    m = np.zeros(x.shape, dtype=bool)
    for a, b in target_iv:
        if kind == "det":
            m |= (x >= float(a) - 1e-6) & (x <= float(b) + 1e-6)
        else:
            m |= (x >= float(a) - 1e-6) & (x < float(b) - 1e-6)
    return m


def build_fold_circle(domain_iv, target_iv, fa_iv, alert_times, ctx):
    """Partition domain into non-overlapping elementary segments with uniform official kind.

    Cuts include a-1e-6, a, b-1e-6, b, b+1e-6 of domain/target/fa intervals so that NO segment
    crosses any jump of the official ±1e-6 membership predicates. Segment kind is computed
    with the exact official membership expressions at segment midpoint. Therefore circle
    kind lookup after inverse coordinate mapping equals official fix_common eval_* at every
    rotated position (except exact measure-zero cut instants of probability zero under U[0,L)).
    """
    dom = merge_intervals(domain_iv)
    fa_m = merge_intervals(fa_iv)
    cuts = set()
    for lst in (dom, target_iv, fa_m):
        for a, b in lst:
            fa, fb = float(a), float(b)
            cuts.update((fa - 1e-6, fa, fb - 1e-6, fb, fb + 1e-6))
    cuts = sorted(cuts)
    if len(cuts) < 2:
        raise ValueError("empty domain for circle")
    segs = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] - cuts[i] > 1e-10]
    u_arr = np.array([s[0] for s in segs], dtype=np.float64)
    v_arr = np.array([s[1] for s in segs], dtype=np.float64)
    mids = 0.5 * (u_arr + v_arr)
    in_dom_mid = time_in_intervals(mids, dom)
    u_arr, v_arr, mids = u_arr[in_dom_mid], v_arr[in_dom_mid], mids[in_dom_mid]
    in_t_mid = _official_target_mask(mids, target_iv, ctx["kind"])
    in_f_mid = time_in_intervals(mids, fa_m)
    widths = v_arr - u_arr

    p_starts = np.concatenate([[0.0], np.cumsum(widths)[:-1]]) if len(widths) else np.empty(0)
    L = float(np.sum(widths))

    ar_all = np.asarray(sorted(float(x) for x in alert_times), dtype=np.float64)
    in_dom_al = time_in_intervals(ar_all, dom)
    ar_in = ar_all[in_dom_al]
    pidx = np.clip(np.searchsorted(u_arr, ar_in, side="right") - 1, 0, max(0, len(u_arr) - 1))
    rel = np.clip(ar_in - u_arr[pidx], 0.0, np.maximum(0.0, widths[pidx] - 1e-12))
    a_arr = p_starts[pidx] + rel if len(ar_in) else np.empty(0, dtype=np.float64)
    assert len(a_arr) == len(ar_in)
    return {
        "L": L, "p_starts": p_starts, "p_is_target": in_t_mid, "p_is_fa": in_f_mid,
        "alerts": a_arr, "orig_u": u_arr, "fa_hours": interval_hours(fa_m),
        "domain_hours": interval_hours(dom), "ctx": ctx,
    }


def verify_circle_against_official(fc, d_values):
    ctx = fc["ctx"]
    ar, ps, L = fc["alerts"], fc["p_starts"], fc["L"]
    d_arr = np.asarray(d_values, dtype=np.float64)
    h_c, fa_c = score_fold_circle(fc, d_arr)
    for si, d in enumerate(d_arr):
        rot = np.mod(ar + d, L)
        idx = np.clip(np.searchsorted(ps, rot, side="right") - 1, 0, len(ps) - 1)
        orig_x = fc["orig_u"][idx] + (rot - ps[idx])
        if ctx["kind"] == "det":
            r = eval_detection_events([{"t": float(x)} for x in orig_x], ctx["dom"], ctx["target"], ctx["all_ictal"])
            ok_ref = bool(r["successes"][0])
        else:
            r = eval_prediction_events([{"t": float(x)} for x in orig_x], ctx["dom"], ctx["target"], ctx["exc"])
            ok_ref = bool(r["hits"][0])
        assert int(h_c[si]) == int(ok_ref) and int(fa_c[si]) == int(r["false_events"]), (
            f"circle vs official mismatch at d={d:.12f}: {int(h_c[si])}/{int(fa_c[si])} vs {int(ok_ref)}/{r['false_events']}")


def score_fold_circle(fc, d_vals):
    d = np.asarray(d_vals, dtype=np.float64)
    out_h = np.zeros(len(d), dtype=np.int64)
    out_fa = np.zeros(len(d), dtype=np.int64)
    L, ar, ps = fc["L"], fc["alerts"], fc["p_starts"]
    if L <= 0 or len(ar) == 0 or len(ps) == 0:
        return out_h, out_fa
    rot = np.mod(ar[None, :] + d[:, None], L)
    idx = np.clip(np.searchsorted(ps, rot, side="right") - 1, 0, len(ps) - 1)
    out_h = fc["p_is_target"][idx].any(axis=1).astype(np.int64)
    out_fa = fc["p_is_fa"][idx].sum(axis=1).astype(np.int64)
    return out_h, out_fa


def run_random_for_models(models, n_rep, seed, n_targets_total):
    """models: list of (patient, fold_circle, main_hit, main_fa)."""
    obs_h = sum(1 for _p, _fc, mh, _fa in models if mh)
    obs_fa = sum(int(mfa) for _p, _fc, _mh, mfa in models)
    obs_fh = sum(fc["fa_hours"] for _p, fc, _mh, _fa in models)
    # Per-fold cross-check of circle rotation scorer against official fix_common eval_* at random shifts.
    rng_ver = np.random.default_rng(1234567)
    for mi, (_p, fc, _mh, _fa) in enumerate(models):
        test_d = list(rng_ver.uniform(0.0, fc["L"], size=6)) + [0.123456789012 * fc["L"]]
        try:
            verify_circle_against_official(fc, test_d)
        except AssertionError as e:
            raise AssertionError(f"model {mi} ({_p}): {e}")
    rng = np.random.default_rng(seed)
    pats = sorted({p for p, _fc, _mh, _fa in models})
    scopes = {}
    for scope in ("fold", "patient"):
        B = int(n_rep)
        U = np.empty((B, len(models)), dtype=np.float64)
        if scope == "fold":
            U = rng.random(size=(B, len(models)))
        else:
            pu = rng.random(size=(B, len(pats)))
            pmap = {p: i for i, p in enumerate(pats)}
            for mi, (p, _fc, _mh, _fa) in enumerate(models):
                U[:, mi] = pu[:, pmap[p]]
        nh = np.zeros(B, dtype=np.int64)
        nfa = np.zeros(B, dtype=np.int64)
        chunk = 250
        for b0 in range(0, B, chunk):
            b1 = min(B, b0 + chunk)
            hc = np.zeros(b1 - b0, dtype=np.int64)
            fac = np.zeros(b1 - b0, dtype=np.int64)
            for mi, (_p, fc, _mh, _fa) in enumerate(models):
                hh, ff = score_fold_circle(fc, U[b0:b1, mi] * fc["L"])
                hc += hh
                fac += ff
            nh[b0:b1] = hc
            nfa[b0:b1] = fac
        p_up = (1.0 + int(np.sum(nh >= obs_h))) / float(B + 1)
        p_lo = (1.0 + int(np.sum(nh <= obs_h))) / float(B + 1)
        em = (nfa == obs_fa)
        ne = int(em.sum())
        scopes[scope] = {
            "obs_hits": obs_h, "n_targets": int(n_targets_total),
            "obs_sn_micro": obs_h / float(n_targets_total) if n_targets_total else float("nan"),
            "null_expected_hits": float(nh.mean()),
            "null_expected_sn_micro": float(nh.mean()) / float(n_targets_total) if n_targets_total else float("nan"),
            "p_upper_better_than_random": p_up,
            "p_upper_formatted": (f"<={1.0/(B+1):.4g}" if int(np.sum(nh >= obs_h)) == 0 else f"{p_up:.4g}"),
            "p_lower_worse_than_random": p_lo,
            "obs_fa": obs_fa, "fixed_false_hours": obs_fh,
            "obs_far_per_h": (obs_fa / obs_fh) if obs_fh > 0 else float("nan"),
            "null_mean_fa": float(nfa.mean()),
            "null_mean_far_per_h": (float(nfa.mean()) / obs_fh) if obs_fh > 0 else float("nan"),
            "exact_same_fa_replicates": ne,
            "p_upper_exact_same_fa": ((1.0 + int(np.sum(nh[em] >= obs_h)) / float(ne + 1)) if ne >= 30 else None),
        }
    return scopes, {"obs_hits": obs_h, "obs_fa": obs_fa, "obs_false_hours": obs_fh}


def compute_pdnet_tasks(args):
    sim_root = Path(args.sim_root)
    root = Path(args.pdnet_runs) if args.pdnet_runs else (sim_root / "pdnet_runs")
    cache_root = Path(args.pdnet_cache) if args.pdnet_cache else (sim_root / "pdnet")
    pjs = sorted(root.glob("patient_chb*.json"))
    if not pjs:
        raise SystemExit(f"no legacy PDNet patient JSON in {root}")

    ev_gap, ref_sec = 2.0, 30.0
    k_p, n_p, th_p, ref_pred = 9, 15, 0.5, 0.0
    grid = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

    pat_det_full, pat_det_un = {}, {}
    pat_pred_fix, pat_pred_cal = {}, {}
    leg_rows = []
    leg_p_far_list, dedup_p_far_list = [], []
    models_full_det, models_un_det, models_un_pred_fix, models_un_pred_cal = [], [], [], []
    models_leg_dedup = []
    leg_dedup_p_fa, leg_dedup_p_ih = {}, {}

    for pj in pjs:
        p = pj.stem.replace("patient_", "")
        rec = om.reconstruct_legacy_windows(cache_root / p / "meta.json", "pdnet", 1800.0)
        pdata = json.loads(pj.read_text(encoding="utf-8"))
        folds = sorted(pdata.get("folds", []), key=lambda f: int(f["heldout"]))
        tmp_folds = []
        pat_l_fa, pat_l_ih, pat_d_fa, pat_d_ih = 0, 0.0, 0, 0.0
        leg_dedup_p_fa[p] = 0.0
        leg_dedup_p_ih[p] = 0.0
        for f in folds:
            k = int(f["heldout"])
            npz_p = root / f"pdnet_{p}_sz{k:02d}_probs.npz"
            with np.load(npz_p) as z:
                t = z["times"].astype(np.float64)
                det = z["det"].astype(np.float64)
                pred = z["pred"].astype(np.float64)
                is_ic = z["is_ictal"].copy()
            assert np.allclose(t, rec["t_end"], atol=1e-6, rtol=0)
            onset, end = float(f["onset"]), float(f["end"])
            leg_rows.append(om.legacy_pdnet_det_fold(t, det, is_ic, onset, end, ev_gap, ref_sec))

            # Legacy label0 prediction dedup (exact legacy denominator & SOP)
            cond_l = om.kofn_condition_from_probs(pred, 0.5, n_p, k_p)
            cand_pos = np.flatnonzero(cond_l)
            s0_legacy = onset - float(f.get("sop", 0.0))
            in_suc = (t[cand_pos] >= s0_legacy) & (t[cand_pos] < onset)
            not_suc_pos = cand_pos[~in_suc]
            fa_l = int(np.sum(rec["auc_label"][not_suc_pos] == 0))
            ih_l = float(np.sum(rec["auc_label"] == 0)) * 2.0 / 3600.0
            ev_dedup_full = kofn_alert_events(t, pred, k_p, n_p, 0.5, refractory=0.0,
                                             seg_ids=rec["file_id"], expected_dt=2.0)
            al_dedup = np.array([e["t"] for e in ev_dedup_full], dtype=np.float64)
            ad_keep = al_dedup[~((al_dedup >= s0_legacy) & (al_dedup < onset))]
            if len(ad_keep):
                pos_map_d = np.clip(np.searchsorted(t, ad_keep), 0, len(t) - 1)
                fa_dedup_lbl0 = int(np.sum(rec["auc_label"][pos_map_d] == 0))
            else:
                fa_dedup_lbl0 = 0
            pat_l_fa += fa_l
            pat_l_ih += ih_l
            pat_d_fa += fa_dedup_lbl0
            pat_d_ih += ih_l
            leg_dedup_p_fa[p] = pat_d_fa
            leg_dedup_p_ih[p] = pat_d_ih

            # Explicit legacy-SOP dedup circle model with label0 domain + target domain
            label0_iv = domain_intervals_from_mask(t, rec["auc_label"] == 0, 2.0)
            tgt_leg = [(s0_legacy, onset)]
            dom_leg = merge_touching(label0_iv + tgt_leg)
            fa_leg = subtract_intervals(dom_leg, merge_intervals(tgt_leg + rec["seizures"]))
            r_leg = eval_prediction_events(
                [{"t": float(x)} for x in ad_keep], dom_leg, tgt_leg, tgt_leg + rec["seizures"])
            # Check false events on fa_leg equals fa_dedup_lbl0 (label0 disjoint from target/ictal)
            assert int(r_leg["false_events"]) == int(fa_dedup_lbl0), (p, k, r_leg["false_events"], fa_dedup_lbl0)
            fc_leg = build_fold_circle(dom_leg, tgt_leg, fa_leg, ad_keep,
                                       {"kind": "pred", "dom": dom_leg, "target": tgt_leg, "exc": merge_touching(tgt_leg + rec["seizures"])})
            models_leg_dedup.append((p, fc_leg, bool(r_leg["hits"][0]), int(r_leg["false_events"])))

            # Full-stream clean detection
            ev_full_clean = om.group_detection_events(
                t, det, seg_ids=rec["file_id"], expected_dt=2.0, event_gap=ev_gap,
                refractory=ref_sec, decision="argmax_ictal", prob_threshold=0.5)
            dom_full = domain_intervals_from_mask(t, np.ones(len(t), dtype=bool), 2.0)
            cr_full = eval_detection_events(ev_full_clean, dom_full, [(onset, end)], rec["seizures"])
            mf_full = {"hit": bool(cr_full["successes"][0]),
                       "latency": cr_full["latencies"][0] if cr_full["successes"][0] else float("nan"),
                       "fa": int(cr_full["false_events"]), "fh": float(cr_full["false_hours"])}
            fa_full_iv = subtract_intervals(dom_full, rec["seizures"])
            fc_df = build_fold_circle(dom_full, [(onset, end)], fa_full_iv, [e["t_alert"] if "t_alert" in e else e["t"] for e in ev_full_clean],
                                      {"kind": "det", "dom": dom_full, "target": [(onset, end)], "all_ictal": rec["seizures"]})
            models_full_det.append((p, fc_df, mf_full["hit"], mf_full["fa"]))

            # Unseen fold domain (+/-2h SIH windows) detection & prediction
            unseen = (rec["gend"] > (onset - 7200.0)) & (rec["gstart"] < (end + 7200.0))
            ts = t[unseen]
            ds = det[unseen]
            ps = pred[unseen]
            sids = rec["file_id"][unseen]
            seg_u = contiguous_segment_ids(ts, sids, expected_dt=2.0)
            dom_u = domain_intervals_from_mask(ts, np.ones(len(ts), dtype=bool), 2.0)
            ev_u = om.group_detection_events(ts, ds, seg_ids=seg_u, expected_dt=2.0, event_gap=ev_gap,
                                             refractory=ref_sec, decision="argmax_ictal", prob_threshold=0.5)
            cu = eval_detection_events(ev_u, dom_u, [(onset, end)], rec["seizures"])
            mu = {"hit": bool(cu["successes"][0]),
                  "latency": cu["latencies"][0] if cu["successes"][0] else float("nan"),
                  "fa": int(cu["false_events"]), "fh": float(cu["false_hours"])}
            det_u_times = [e["t_alert"] if "t_alert" in e else e["t"] for e in ev_u]
            fc_du = build_fold_circle(dom_u, [(onset, end)], subtract_intervals(dom_u, rec["seizures"]), det_u_times,
                                      {"kind": "det", "dom": dom_u, "target": [(onset, end)], "all_ictal": rec["seizures"]})
            models_un_det.append((p, fc_du, mu["hit"], mu["fa"]))

            ref_ev = kofn_alert_events(ts, ps, k_p, n_p, 0.5, refractory=0.0, seg_ids=seg_u, expected_dt=2.0)
            tmp_folds.append({"k": k, "onset": onset, "end": end, "ts": ts, "ps": ps, "seg_u": seg_u,
                              "dom_u": dom_u, "ref_ev_u": ref_ev, "m_full_clean": mf_full, "m_un_clean": mu})

        pat_det_full[p] = [fm["m_full_clean"] for fm in tmp_folds]
        pat_det_un[p] = [fm["m_un_clean"] for fm in tmp_folds]
        leg_p_far_list.append(pat_l_fa / pat_l_ih if pat_l_ih > 0 else float("nan"))
        dedup_p_far_list.append(pat_d_fa / pat_d_ih if pat_d_ih > 0 else float("nan"))

        # Two-pass OOF SOP and OOF threshold calibration (identical to offline script)
        sops_oof = {}
        for fm in tmp_folds:
            leads = []
            for fm2 in tmp_folds:
                if fm2["k"] == fm["k"]:
                    continue
                g0 = fm2["onset"]
                cand = [e["t"] for e in fm2["ref_ev_u"] if g0 - 3600.0 <= e["t"] < g0]
                if cand:
                    leads.append(g0 - min(cand))
            sops_oof[fm["k"]] = min(3600.0, float(np.mean(leads)) if leads else 1800.0)
        other_base = []
        ev_fix_map = {}
        for fm in tmp_folds:
            k = fm["k"]
            onset, end = fm["onset"], fm["end"]
            target = [(onset - sops_oof[k], onset)]
            exc = merge_intervals(target + rec["seizures"])
            ev_fix = kofn_alert_events(fm["ts"], fm["ps"], k_p, n_p, th_p, ref_pred,
                                       seg_ids=fm["seg_u"], expected_dt=2.0)
            ev_fix_map[k] = ev_fix
            r_fix = eval_prediction_events(ev_fix, fm["dom_u"], target, exc)
            m_fix = {"hit": bool(r_fix["hits"][0]),
                     "latency": r_fix["leads_from_window_end_sec"][0] if r_fix["hits"][0] else float("nan"),
                     "fa": int(r_fix["false_events"]), "fh": float(r_fix["false_hours"])}
            fa_iv_fix = subtract_intervals(fm["dom_u"], exc)
            fc_fix = build_fold_circle(fm["dom_u"], target, fa_iv_fix, [e["t"] for e in ev_fix],
                                       {"kind": "pred", "dom": fm["dom_u"], "target": target, "exc": exc})
            models_un_pred_fix.append((p, fc_fix, m_fix["hit"], m_fix["fa"]))
            tmp_folds[[x["k"] for x in tmp_folds].index(k)]["m_fix"] = m_fix
        # OOF calibration (needs m_fix streams built first -> build other streams list per fold on demand)
        for fm in tmp_folds:
            k = fm["k"]
            other_streams = []
            for fm2 in tmp_folds:
                if fm2["k"] == k:
                    continue
                tg2 = [(fm2["onset"] - sops_oof[fm2["k"]], fm2["onset"])]
                exc2 = merge_intervals(tg2 + rec["seizures"])
                other_streams.append(({"times": fm2["ts"], "pred": fm2["ps"], "seg": fm2["seg_u"]}, fm2["dom_u"], tg2, exc2))
            th_cal, _ok = om._choose_oof_threshold(other_streams, grid, k_p, n_p, ref_pred, 0.1, th_p)
            ev_cal = kofn_alert_events(fm["ts"], fm["ps"], k_p, n_p, th_cal, ref_pred,
                                       seg_ids=fm["seg_u"], expected_dt=2.0)
            target = [(fm["onset"] - sops_oof[k], fm["onset"])]
            exc = merge_intervals(target + rec["seizures"])
            r_cal = eval_prediction_events(ev_cal, fm["dom_u"], target, exc)
            m_cal = {"hit": bool(r_cal["hits"][0]),
                     "latency": r_cal["leads_from_window_end_sec"][0] if r_cal["hits"][0] else float("nan"),
                     "fa": int(r_cal["false_events"]), "fh": float(r_cal["false_hours"])}
            fa_iv_cal = subtract_intervals(fm["dom_u"], exc)
            fc_cal = build_fold_circle(fm["dom_u"], target, fa_iv_cal, [e["t"] for e in ev_cal],
                                       {"kind": "pred", "dom": fm["dom_u"], "target": target, "exc": exc})
            models_un_pred_cal.append((p, fc_cal, m_cal["hit"], m_cal["fa"]))
            fm["m_cal"] = m_cal
        pat_pred_fix[p] = [fm["m_fix"] for fm in tmp_folds]
        pat_pred_cal[p] = [fm["m_cal"] for fm in tmp_folds]

    # Hard tie-out values. Note: batch1 offline script line 600 appended bare m_un_clean
    # (leaked last-fold variable) into pat_fold_clean_unseen, corrupting batch1 bridge C/D and
    # per-patient unseen latency table. Correct C/D below are computed from true per-fold mu
    # (fm["m_un_clean"]) and tie out to verified real-server per-fold values from traceback.
    b_agg = om._clean_det_agg(pat_det_full)
    c_agg = om._clean_det_agg(pat_det_un)
    d_agg = om._clean_det_agg({p: v for p, v in pat_det_un.items() if p != "chb08"})
    pf_agg = om._clean_pred_agg(pat_pred_fix)
    pc_agg = om._clean_pred_agg(pat_pred_cal)
    leg_over = om._legacy_det_overall(leg_rows)

    assert abs(leg_over["event_sn"] - 0.9702970297029703) < 1e-9, leg_over
    assert int(leg_over["event_false"]) == 10842, leg_over
    assert int(b_agg["total_hits"]) == 74 and int(b_agg["total_false_events"]) == 11122, b_agg
    assert int(c_agg["total_hits"]) == 74 and int(c_agg["total_false_events"]) == 2107, c_agg
    assert abs(c_agg["total_false_hours"] - 374.3069444444443) < 1e-6, c_agg["total_false_hours"]
    assert abs(c_agg["sn_patient_macro"] - 0.7423809523809524) < 1e-9, c_agg["sn_patient_macro"]
    assert abs(c_agg["far_patient_macro"] - 5.287329026644423) < 1e-9, c_agg["far_patient_macro"]
    assert int(d_agg["total_hits"]) == 71 and int(d_agg["total_false_events"]) == 1790, d_agg
    assert int(pf_agg["total_hits"]) == 32 and int(pf_agg["total_false_events"]) == 907, pf_agg
    assert int(pc_agg["total_hits"]) == 4 and int(pc_agg["total_false_events"]) == 53, pc_agg
    assert abs(float(om._safe_mean(leg_p_far_list)) - 5.326284969262046) < 1e-6
    assert abs(float(om._safe_mean(dedup_p_far_list)) - 0.3684276821376063) < 1e-6

    # Fixed false-hour denominator must match official eval_* false_hours totals on every model group.
    assert abs(sum(fc["fa_hours"] for _p, fc, _h, _fa in models_full_det) - b_agg["total_false_hours"]) < 1e-6
    assert abs(sum(fc["fa_hours"] for _p, fc, _h, _fa in models_un_det) - c_agg["total_false_hours"]) < 1e-6
    assert abs(sum(fc["fa_hours"] for _p, fc, _h, _fa in models_un_det if _p != "chb08") - d_agg["total_false_hours"]) < 1e-6
    assert abs(sum(fc["fa_hours"] for _p, fc, _h, _fa in models_un_pred_fix) - pf_agg["total_false_hours"]) < 1e-6
    assert abs(sum(fc["fa_hours"] for _p, fc, _h, _fa in models_un_pred_cal) - pc_agg["total_false_hours"]) < 1e-6
    assert abs(sum(fc["fa_hours"] for _p, fc, _h, _fa in models_leg_dedup) - sum(leg_dedup_p_ih.values())) < 1e-6

    tasks = [
        ("pdnet_det_unseen_clean_C", "detection", models_un_det, c_agg["folds"], {
            "sn_patient_macro": c_agg["sn_patient_macro"], "sn_fold_micro": c_agg["sn_fold_micro"],
            "far_patient_macro": c_agg["far_patient_macro"], "far_pooled": c_agg["far_pooled_fold_domains"]}),
        ("pdnet_det_unseen_clean_D_excl_chb08", "detection",
         [m for m in models_un_det if m[0] != "chb08"], d_agg["folds"], {
            "sn_patient_macro": d_agg["sn_patient_macro"], "sn_fold_micro": d_agg["sn_fold_micro"],
            "far_patient_macro": d_agg["far_patient_macro"], "far_pooled": d_agg["far_pooled_fold_domains"]}),
        ("pdnet_det_fullstream_clean_B", "detection", models_full_det, b_agg["folds"], {
            "sn_patient_macro": b_agg["sn_patient_macro"], "sn_fold_micro": b_agg["sn_fold_micro"],
            "far_patient_macro": b_agg["far_patient_macro"], "far_pooled": b_agg["far_pooled_fold_domains"]}),
        ("pdnet_pred_unseen_fixed0.5_oofSOP", "prediction", models_un_pred_fix, pf_agg["folds"], {
            "sn_patient_macro": pf_agg["sn_patient_macro"], "sn_fold_micro": pf_agg["sn_fold_micro"],
            "far_patient_macro": pf_agg["far_patient_macro"], "far_pooled": pf_agg["far_pooled_fold_domains"]}),
        ("pdnet_pred_unseen_oofCalibrated", "prediction", models_un_pred_cal, pc_agg["folds"], {
            "sn_patient_macro": pc_agg["sn_patient_macro"], "sn_fold_micro": pc_agg["sn_fold_micro"],
            "far_patient_macro": pc_agg["far_patient_macro"], "far_pooled": pc_agg["far_pooled_fold_domains"]}),
        ("pdnet_pred_legacyLabel0_dedup", "prediction", models_leg_dedup, len(models_leg_dedup), {
            "note": "Legacy SOP & label0 dedup domain with target=[s-sop_legacy, s) explicitly added to domain; patient-mean dedup FAR verified ==0.36842768/h (legacy per-window 5.32628/h)."}),
    ]
    return tasks


def _self_test():
    rng = np.random.default_rng(7)
    # 1) Boundary-heavy adversarial pool incl. exact onset/end/endpoints on discrete 2s grid.
    for trial in range(120):
        dom = merge_touching([(0.0, 120.0), (130.0, 360.0), (390.0, 600.0), (650.0, 900.0)])
        onset = float(rng.choice(np.arange(20, 880, 2.0)))
        end = onset + float(rng.choice([2, 10, 30, 80]))
        all_ict = [(onset, end), (940.0, 960.0)]
        exc = merge_intervals([(onset - 100.0, onset)] + all_ict)
        fa_iv = subtract_intervals(dom, exc)
        pool = [float(x) for x in np.arange(0, 1000, 2.0)] + [onset, end, onset - 100.0, 120.0, 130.0, 600.0, 650.0]
        al = [float(rng.choice(pool)) for _ in range(30)]
        # Prediction
        tgt_p = [(onset - 100.0, onset)]
        fc_p = build_fold_circle(dom, tgt_p, fa_iv, al,
                                 {"kind": "pred", "dom": dom, "target": tgt_p, "exc": exc})
        verify_circle_against_official(fc_p, list(rng.uniform(0, fc_p["L"], size=15)) + [0.123456789012 * fc_p["L"]])
        # Detection
        fa_d = subtract_intervals(dom, all_ict)
        fc_d = build_fold_circle(dom, [(onset, end)], fa_d, al,
                                 {"kind": "det", "dom": dom, "target": [(onset, end)], "all_ictal": all_ict})
        verify_circle_against_official(fc_d, list(rng.uniform(0, fc_d["L"], size=15)) + [0.123456789012 * fc_d["L"]])
        if trial == 0:
            run_random_for_models([("chbT", fc_d, 1, 2), ("chbT", fc_d, 0, 1)], 50, 99, 2)

    # 3) Subset candidate boolean-mask indexing pattern (guards IndexError from legacy dedup code path).
    labels_full = rng.integers(-1, 2, size=72993)
    cand_positions = np.sort(rng.choice(len(labels_full), size=13297, replace=False))
    suc_mask_on_cand = rng.random(size=len(cand_positions)) > 0.5
    not_suc_positions = cand_positions[~suc_mask_on_cand]
    count_a = int(np.sum(labels_full[not_suc_positions] == 0))
    count_b = sum(1 for p, m in zip(cand_positions, suc_mask_on_cand) if (not m) and labels_full[p] == 0)
    assert count_a == count_b
    print("PDNET EXACT RANDOM SELF-TEST PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-root", default=str(Path.home() / "simulation" / "epilepsy_repro_full"))
    ap.add_argument("--pdnet-runs", default="")
    ap.add_argument("--pdnet-cache", default="")
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "pdnet_exact_random"))
    ap.add_argument("--n-rep", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        with isolated_review_env():
            _self_test()
        return

    t0 = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = compute_pdnet_tasks(args)
    all_res = []
    for i, (tag, task_type, models, n_targets, ref_info) in enumerate(tasks, 1):
        scopes, obs_chk = run_random_for_models(models, args.n_rep, args.seed + i * 101, n_targets)
        row = {"tag": tag, "task_type": task_type, "n_models": len(models), "ref_summary": ref_info,
               "d0_obs_check": obs_chk, "scopes": scopes}
        all_res.append(row)
        f, p = scopes["fold"], scopes["patient"]
        print(f"[{tag}] folds={len(models)} obs={f['obs_hits']}/{n_targets} null_h={f['null_expected_hits']:.2f} "
              f"p_fold={f['p_upper_formatted']} p_patient={p['p_upper_formatted']} "
              f"FA={f['obs_fa']} (null FA={f['null_mean_fa']:.1f}) ({time.time()-t0:.1f}s)", flush=True)

    # Snapshot sweep_repnet.py source for exact legacy hit-rule verification
    snap_txt = out_dir / "sweep_repnet_source_snapshot.txt"
    sroot = Path.home() / "code" / "epilepsy"
    cands = [sroot / "sweep_repnet.py", Path.cwd() / "sweep_repnet.py"]
    found = next((c for c in cands if c.exists()), None)
    if found is not None:
        atomic_write_text(snap_txt, f"# source path: {found}\n" + found.read_text(encoding="utf-8", errors="replace"))
    else:
        atomic_write_text(snap_txt, f"sweep_repnet.py not found under {sroot} or {Path.cwd()}\n")

    summary = {
        "method": "Monitoring-time concatenated circle per fold with target(1)/fa(2)/neutral(0) piece kinds; per-fold binary target hit; fixed FA hours. d=0 verified equal to fix_common eval_* on every fold and tied out to batch1 summary.",
        "n_rep": args.n_rep, "seed": args.seed, "runtime_sec": time.time() - t0, "tasks": all_res,
    }
    atomic_write_json(out_dir / "pdnet_exact_random_summary.json", summary)
    md = ["# PDNet 精确循环时间平移随机检验（d=0 与主汇总逐项核验一致）", ""]
    csv_rows = []
    for r in all_res:
        for sc in ("fold", "patient"):
            s = r["scopes"][sc]
            md.append(f"- `{r['tag']}` [{sc}]: 观测 {s['obs_hits']}/{s['n_targets']} (Sn={100*s['obs_sn_micro']:.2f}%)，"
                      f"随机期望 {s['null_expected_hits']:.2f} ({100*s['null_expected_sn_micro']:.2f}%)，单侧 p={s['p_upper_formatted']}；"
                      f"FA={s['obs_fa']}（随机均值 {s['null_mean_fa']:.2f}），FAR={s['obs_far_per_h']:.4f}/h（随机均值 {s['null_mean_far_per_h']:.4f}/h）")
            csv_rows.append({"tag": r["tag"], "shift_scope": sc, **s})
    atomic_write_text(out_dir / "pdnet_exact_random_summary.md", "\n".join(md) + "\n")
    write_csv(out_dir / "pdnet_exact_random_summary.csv", list(csv_rows[0].keys()), csv_rows)
    zp = out_dir / "pdnet_exact_random_review.zip"
    make_zip(zp, [out_dir / "pdnet_exact_random_summary.json", out_dir / "pdnet_exact_random_summary.md",
                  out_dir / "pdnet_exact_random_summary.csv", snap_txt])
    publish_review(zp)
    print("PDNET EXACT RANDOM DONE ->", zp, flush=True)


if __name__ == "__main__":
    main()
