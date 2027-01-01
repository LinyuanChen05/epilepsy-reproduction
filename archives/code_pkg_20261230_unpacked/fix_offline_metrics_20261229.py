#!/usr/bin/env python
"""Offline read-only re-evaluation of existing server NPZ/JSON for P0-2, P0-3 and P0-8.

No retraining, no modification of original files. Reads legacy caches' meta.json to
reconstruct exact window grids, verifies alignment with saved NPZ arrays, reproduces
legacy summaries first, then computes corrected metrics and exports compact bundles
for fix_random_baseline_20261229.py. Produces one small review zip (no window arrays).
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from fix_common_20261229 import (
    merge_intervals, intersect_intervals, subtract_intervals, interval_length, interval_hours,
    apply_mmcd, kofn_alert_events, group_detection_events, domain_intervals_from_mask,
    eval_prediction_events, eval_detection_events, binary_auc, contiguous_segment_ids,
    atomic_write_json, atomic_write_text, write_csv, make_zip, publish_review, time_in_intervals,
)
from fix_random_baseline_20261229 import save_bundle, load_bundle, run_randomization


def _pred_labels_vec(gstart, gend, seizures, pred_label_sec=300.0, sih_sec=7200.0):
    n = len(gstart)
    pl = np.zeros(n, dtype=np.int8)
    unlab = np.zeros(n, dtype=bool)
    m_pre = np.zeros(n, dtype=bool)
    m_un = np.zeros(n, dtype=bool)
    m_sih = np.zeros(n, dtype=bool)
    for onset, end in seizures:
        m_pre |= (gstart >= onset - pred_label_sec - 1e-9) & (gend <= onset + 1e-9)
        m_un |= (gstart >= onset - sih_sec - 1e-9) & (gend <= onset - pred_label_sec + 1e-9)
        m_sih |= (gend > onset - sih_sec + 1e-9) & (gstart < end + sih_sec - 1e-9)
    un = m_un & ~m_pre
    pl[m_pre] = 1
    pl[un] = -1
    unlab[un] = True
    other_sih = m_sih & ~m_pre & ~un
    pl[other_sih] = -1
    return pl, unlab


def _det_cat_vec(mid, seizures, pred_label_sec=300.0):
    cat = np.zeros(len(mid), dtype=np.int8)
    for onset, end in seizures:
        dur = max(1e-6, end - onset)
        pre = (mid >= onset - pred_label_sec) & (mid < onset)
        ict = (mid >= onset) & (mid < end)
        post = (mid >= end) & (mid < end + pred_label_sec)
        cat[pre] = (1 + np.minimum(2, np.floor((mid[pre] - (onset - pred_label_sec)) / (pred_label_sec / 3.0)).astype(int))).astype(np.int8)
        cat[ict] = (4 + np.minimum(2, np.floor((mid[ict] - onset) / (dur / 3.0)).astype(int))).astype(np.int8)
        cat[post] = (7 + np.minimum(2, np.floor((mid[post] - end) / (pred_label_sec / 3.0)).astype(int))).astype(np.int8)
    return cat


def reconstruct_legacy_windows(meta_path, paper, merge_gap_sec=1800.0):
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    fs = float(meta.get("fs", 256))
    win_sec = 15.0 if paper == "repnet" else 2.0
    win_samples = int(round(win_sec * fs))
    entries = meta["files"]
    seizures = []
    raw_count = 0
    file_spans = []
    for entry in entries:
        offset = float(entry["offset"])
        dur = float(entry["duration"])
        loc = [(offset + float(s), offset + float(e)) for s, e in entry.get("seizures", [])]
        raw_count += len(loc)
        seizures.extend(merge_intervals(loc, gap=merge_gap_sec))
    seizures.sort()

    gs_l, ge_l, fid_l = [], [], []
    for fi, entry in enumerate(entries):
        offset = float(entry["offset"])
        dur = float(entry["duration"])
        n = int(round(dur * fs))
        st = np.arange(0, max(0, n - win_samples + 1), win_samples, dtype=np.int64)
        gs = offset + st / fs
        ge = gs + win_sec
        gs_l.append(gs)
        ge_l.append(ge)
        fid_l.append(np.full(len(gs), fi, dtype=np.int64))
    gstart = np.concatenate(gs_l) if gs_l else np.empty(0)
    gend = np.concatenate(ge_l) if ge_l else np.empty(0)
    file_id = np.concatenate(fid_l) if fid_l else np.empty(0, dtype=np.int64)

    if paper == "pdnet":
        pl, unlab = _pred_labels_vec(gstart, gend, seizures)
        cat = _det_cat_vec(gstart + 1.0, seizures)
        is_ictal_cat = (cat >= 4) & (cat <= 6)
        auc_label = np.full(len(gstart), -1, dtype=np.int8)
        for onset, _ in seizures:
            auc_label[(gstart >= onset - 300.0 - 1e-9) & (gend <= onset + 1e-9)] = 1
        auc_label[(pl == 0)] = 0
        out = {"gstart": gstart, "gend": gend, "t_end": gend, "file_id": file_id,
               "pred_label": pl, "unlabeled": unlab, "is_ictal": is_ictal_cat,
               "auc_label": auc_label, "seizures": seizures, "raw_count": raw_count}
    else:
        pre = np.zeros(len(gstart), dtype=bool)
        sih = np.zeros(len(gstart), dtype=bool)
        for onset, end in seizures:
            pre |= (gstart >= onset - 2100.0 - 1e-9) & (gend <= onset - 300.0 + 1e-9)
            sih |= (gend > onset - 4 * 3600.0 + 1e-9) & (gstart < end + 4 * 3600.0 - 1e-9)
        region = np.where(pre, 1, np.where(sih, -1, 0)).astype(np.int8)
        out = {"gstart": gstart, "gend": gend, "t_end": gend, "file_id": file_id,
               "region": region, "seizures": seizures, "raw_count": raw_count}
    out["_lookup"] = {}
    for i, t in enumerate(gend.tolist()):
        out["_lookup"][float(t)] = i
    out["_lookup_unique"] = len(out["_lookup"]) == len(gend)
    return out


def fold_interictal_labels_repnet(rec, onset):
    pre = (rec["gstart"] >= onset - 2100.0 - 1e-9) & (rec["gend"] <= onset - 300.0 + 1e-9)
    lab = np.where(pre, 1, np.where(rec["region"] == 0, 0, -1)).astype(np.int8)
    return lab


def kofn_cond_mask(probs, n, k):
    b = (np.asarray(probs) >= 0.0)  # replaced by caller with threshold mask if needed
    return b


def kofn_condition_from_probs(probs, threshold, n, k):
    pr = np.asarray(probs, dtype=np.float64)
    L = len(pr)
    cond = np.zeros(L, dtype=bool)
    if L >= int(n) and int(n) > 0:
        b = (pr >= float(threshold)).astype(np.int64)
        cs = np.concatenate(([0], np.cumsum(b)))
        cond[int(n) - 1:] = (cs[int(n):] - cs[:-int(n)]) >= int(k)
    return cond


def legacy_group_events(times, pos, event_gap, refractory):
    t = np.asarray(times, dtype=np.float64)
    pp = np.asarray(pos, dtype=bool)
    ip = np.flatnonzero(pp)
    raw = []
    if len(ip):
        ts = t[ip]
        br = np.ones(len(ip), dtype=bool)
        br[1:] = (ts[1:] - ts[:-1]) > float(event_gap)
        sb = np.flatnonzero(br)
        eb = np.concatenate([sb[1:] - 1, [len(ip) - 1]])
        for a, b in zip(sb.tolist(), eb.tolist()):
            raw.append((float(t[ip[a]]), float(t[ip[b]])))
    merged = []
    for start, end in raw:
        if merged and start - merged[-1][1] < refractory:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def legacy_pdnet_det_fold(times, det, is_ictal, onset, end, event_gap=2.0, refractory=30.0):
    cls = det.argmax(axis=1)
    pos = (cls >= 4) & (cls <= 6)
    events = legacy_group_events(times, pos, event_gap, refractory)
    nonictal_hours = float(np.sum(~is_ictal)) * 2.0 / 3600.0
    false_events = 0
    event_success = False
    event_latency = float("nan")
    for start, finish in events:
        in_event = (times >= start) & (times <= finish)
        if bool(np.any(is_ictal & in_event)):
            pass
        else:
            false_events += 1
        if (not event_success) and start <= end and finish >= onset:
            event_success = True
            event_latency = max(0.0, start - onset)
    return {
        "event_success": bool(event_success), "event_latency": event_latency,
        "false_events": false_events, "nonictal_hours": nonictal_hours,
        "event_far": false_events / nonictal_hours if nonictal_hours > 0 else float("nan"),
    }


def legacy_repnet_alarms(times, probs, thr, k, n, refractory=1800.0):
    t = np.asarray(times, dtype=np.float64)
    cond = kofn_condition_from_probs(probs, thr, n, k)
    cand = np.flatnonzero(cond)
    out = []
    last = -1e18
    for j in cand.tolist():
        tt = float(t[j])
        if tt - last >= refractory:
            out.append(tt)
            last = tt
    return out


def domain_alert_accounting(alert_times, domain_intervals, target_intervals, other_protected_intervals=None):
    """Partition all domain alerts into target / false / other-protected (exact identity)."""
    ts = np.asarray(alert_times, dtype=np.float64)
    in_dom = time_in_intervals(ts, domain_intervals)
    ts_dom = ts[in_dom]
    t_union = merge_intervals(target_intervals)
    protected = merge_intervals(t_union + list(other_protected_intervals or []))
    false_dom = subtract_intervals(domain_intervals, protected)
    avail = np.ones(len(ts_dom), dtype=bool)
    in_target = np.zeros(len(ts_dom), dtype=bool)
    if len(t_union):
        m_t = time_in_intervals(ts_dom, t_union)
        in_target = avail & m_t
        avail = avail & ~in_target
    in_false = np.zeros(len(ts_dom), dtype=bool)
    if len(false_dom):
        m_f = time_in_intervals(ts_dom, false_dom)
        in_false = avail & m_f
        avail = avail & ~in_false
    n_t = int(in_target.sum())
    n_f = int(in_false.sum())
    n_o = int(avail.sum())
    assert n_t + n_f + n_o == int(len(ts_dom))
    assert not np.any(in_target & in_false)
    return {
        "total_domain_alerts": int(len(ts_dom)), "target_window_alerts": n_t,
        "false_alerts": n_f, "other_protected_alerts": n_o,
        "false_hours": interval_hours(false_dom), "false_domain": false_dom,
        "ts_dom": ts_dom,
    }


def build_segment_bundle_dicts(task_type, domain_intervals, target_triples, fa_domain_intervals,
                               alerts_t, patient, fold_key):
    """Split evaluation domain into connected intervals -> exact randomization segment specs."""
    out = []
    dom = merge_intervals(domain_intervals)
    fa_dom = merge_intervals(fa_domain_intervals)
    targets_s = sorted(target_triples, key=lambda x: float(x[0]))
    alerts = np.asarray(alerts_t, dtype=np.float64)
    fa_ptr = 0
    for A, B in dom:
        L = float(B - A)
        if L < 1.0:
            continue
        ta_rel, tb_rel, to_rel = [], [], []
        for ta, tb, ton in targets_s:
            if float(tb) <= A:
                continue
            if float(ta) >= B:
                break
            lo, hi = max(float(ta), A), min(float(tb), B)
            if hi > lo + 1e-6:
                ta_rel.append(lo - A)
                tb_rel.append(hi - A)
                to_rel.append(float(ton) - A)
        fa_rel = []
        # Monotonic two-pointer merge (dom and fa_dom both sorted disjoint) -> O(N+M) total
        while fa_ptr < len(fa_dom) and fa_dom[fa_ptr][1] <= A:
            fa_ptr += 1
        p = fa_ptr
        while p < len(fa_dom) and fa_dom[p][0] < B:
            lo, hi = max(A, fa_dom[p][0]), min(B, fa_dom[p][1])
            if hi > lo:
                fa_rel.append((lo - A, hi - A))
            p += 1
        fa_ptr = p
        in_seg = (alerts >= A - 1e-6) & (alerts <= B + 1e-6)
        ar = alerts[in_seg] - A
        ar = ar[(ar >= 0.0) & (ar <= L)]
        out.append({
            "patient": patient, "fold_key": str(fold_key), "task_type": task_type, "L": L,
            "alerts_rel": ar, "target_intervals_rel": list(zip(ta_rel, tb_rel)),
            "target_onsets_rel": to_rel, "fa_intervals_rel": fa_rel,
        })
    return out




def _safe_mean(vals):
    vals = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    return float(np.mean(vals)) if vals else float("nan")


def _legacy_det_overall(rows):
    n = len(rows)
    if n == 0:
        return {}
    false = sum(r["false_events"] for r in rows)
    hours = sum(r["nonictal_hours"] for r in rows)
    lats = [r["event_latency"] for r in rows if math.isfinite(r["event_latency"])]
    return {
        "folds": n, "event_false": int(false), "nonictal_hours": float(hours),
        "event_far": float(false / hours) if hours > 0 else float("nan"),
        "event_sn": float(sum(r["event_success"] for r in rows) / n),
        "event_latency": _safe_mean(lats),
    }


def _clean_det_agg(pat_fold_rows):
    """pat_fold_rows: {patient: list of {hit, latency, fa, fh}} -> paper-macro and pooled."""
    pat_rows = {}
    all_fold_rows = []
    for p, fms in pat_fold_rows.items():
        if not fms:
            continue
        n = len(fms)
        fa = sum(r["fa"] for r in fms)
        fh = sum(r["fh"] for r in fms)
        hits = sum(int(r["hit"]) for r in fms)
        lats = [r["latency"] for r in fms if r["hit"] and math.isfinite(r["latency"])]
        rec = {"folds": n, "hits": hits, "sn": hits / n, "fa": fa, "fh": fh,
               "far": (fa / fh) if fh > 0 else float("nan"),
               "latency": _safe_mean(lats)}
        pat_rows[p] = rec
        all_fold_rows.extend(fms)
    if not pat_rows:
        return {"patients": 0, "folds": 0}
    f_all = [r for fms in pat_fold_rows.values() for r in fms]
    fa_tot = sum(r["fa"] for r in f_all)
    fh_tot = sum(r["fh"] for r in f_all)
    hit_tot = sum(int(r["hit"]) for r in f_all)
    lats_all = [r["latency"] for r in f_all if r["hit"] and math.isfinite(r["latency"])]
    return {
        "patients": len(pat_rows), "folds": len(f_all),
        "sn_patient_macro": _safe_mean([r["sn"] for r in pat_rows.values()]),
        "sn_fold_micro": hit_tot / max(1, len(f_all)),
        "far_patient_macro": _safe_mean([r["far"] for r in pat_rows.values()]),
        "far_pooled_fold_domains": (fa_tot / fh_tot) if fh_tot > 0 else float("nan"),
        "latency_patient_macro": _safe_mean([r["latency"] for r in pat_rows.values()]),
        "latency_fold_micro": _safe_mean(lats_all),
        "total_hits": int(hit_tot), "total_false_events": int(fa_tot),
        "total_false_hours": float(fh_tot),
        "_per_patient": {p: {k: v for k, v in r.items()} for p, r in pat_rows.items()},
    }


def _clean_pred_agg(pat_fold_rows):
    """Prediction fold dicts with keys hit, latency(=lead_sec), fa, fh -> proper lead/FAR names."""
    pat_stats = {}
    f_all = []
    for p, fms in pat_fold_rows.items():
        if not fms:
            continue
        n = len(fms)
        fa = sum(r["fa"] for r in fms)
        fh = sum(r["fh"] for r in fms)
        hits = int(sum(int(r["hit"]) for r in fms))
        leads = [r["latency"] for r in fms if r["hit"] and math.isfinite(r["latency"])]
        pat_stats[p] = {"n": n, "hits": hits, "sn": hits / n, "fa": fa, "fh": fh,
                        "far": (fa / fh) if fh > 0 else float("nan"), "lead": _safe_mean(leads)}
        f_all.extend(fms)
    if not pat_stats:
        return {"patients": 0, "folds": 0}
    all_leads = [r["latency"] for r in f_all if r["hit"] and math.isfinite(r["latency"])]
    tot_h = sum(r["hits"] for r in pat_stats.values())
    nf = sum(r["n"] for r in pat_stats.values())
    fa_t = sum(r["fa"] for r in pat_stats.values())
    fh_t = sum(r["fh"] for r in pat_stats.values())
    return {
        "patients": len(pat_stats), "folds": nf, "total_hits": int(tot_h),
        "sn_patient_macro": _safe_mean([r["sn"] for r in pat_stats.values()]),
        "sn_fold_micro": tot_h / max(1, nf),
        "far_patient_macro": _safe_mean([r["far"] for r in pat_stats.values()]),
        "far_pooled_fold_domains": (fa_t / fh_t) if fh_t > 0 else float("nan"),
        "mean_lead_sec_over_hits": _safe_mean(all_leads),
        "median_lead_sec_over_hits": float(np.median(all_leads)) if all_leads else float("nan"),
        "total_false_events": int(fa_t), "total_false_hours": float(fh_t),
    }


def _choose_oof_threshold(streams_other, th_grid, k, n, refractory, target_far, default_th):
    """Choose threshold on OTHER folds' streams only (never current fold labels)."""
    if not streams_other:
        return float(default_th), False
    best_fallback = None
    best_ok = None
    for th in th_grid:
        hits = 0
        fa = 0.0
        fh = 0.0
        nt = 0
        for st, dom, target, exc in streams_other:
            ev = kofn_alert_events(st["times"], st["pred"], k, n, th, refractory,
                                   seg_ids=st["seg"], expected_dt=2.0)
            r = eval_prediction_events(ev, dom, target, exc)
            hits += r["n_hits"]
            fa += r["false_events"]
            fh += r["false_hours"]
            nt += 1
        sn = hits / max(1, nt)
        far = fa / fh if fh > 0 else float("inf")
        key = (sn, -far, -abs(th - default_th))
        if best_fallback is None or key > best_fallback[0]:
            best_fallback = (key, float(th))
        if far <= target_far and (best_ok is None or key > best_ok[0]):
            best_ok = (key, float(th))
    if best_ok is not None:
        return best_ok[1], True
    return best_fallback[1], False


def analyze_pdnet(args, sim_root, bundles_raw, errors):
    root = Path(args.pdnet_runs) if args.pdnet_runs else (Path(sim_root) / "pdnet_runs")
    cache_root = Path(args.pdnet_cache) if args.pdnet_cache else (Path(sim_root) / "pdnet")
    out = {"input_root": str(root), "exists": root.exists()}
    if not root.exists():
        return out
    pjs = sorted(root.glob("patient_chb*.json"))
    out["patient_json_count"] = len(pjs)

    # Legacy reproduction check against pdnet_detection_far.json
    leg_rows_all = []
    pat_fold_clean_full = {}
    pat_fold_clean_unseen = {}
    pat_fold_pred_unseen_fixed = {}
    pat_fold_pred_unseen_cal = {}
    pat_rows_legacy_fa = []
    pat_rows_dedup_far_same_label0 = []
    pat_rows_dedup_far_clean_hours = []
    legacy_far_match_count, legacy_far_checked = 0, 0
    partial_patients = []
    incomplete_clean_skipped = {}

    all_leg_by_pat = {}
    for pj in pjs:
        p = pj.stem.replace("patient_", "")
        meta_path = cache_root / p / "meta.json"
        if not meta_path.exists():
            errors.append({"scope": "pdnet", "patient": p, "error": f"missing cache meta {meta_path}"})
            continue
        rec = reconstruct_legacy_windows(meta_path, "pdnet", merge_gap_sec=args.merge_gap_sec)
        pdata = json.loads(pj.read_text(encoding="utf-8"))
        folds = sorted(pdata.get("folds", []), key=lambda f: int(f["heldout"]))
        complete = len(folds) == len(rec["seizures"]) and len(folds) > 0
        if not complete:
            partial_patients.append({"patient": p, "folds_in_json": len(folds), "expected_from_cache": len(rec["seizures"])})
        leg_pat = []
        tmp_folds = []
        for f in folds:
            k = int(f["heldout"])
            npz_p = root / f"pdnet_{p}_sz{k:02d}_probs.npz"
            if not npz_p.exists():
                errors.append({"scope": "pdnet", "patient": p, "heldout": k, "error": f"missing npz {npz_p.name}"})
                continue
            z = np.load(npz_p)
            t = z["times"].astype(np.float64)
            det = z["det"]
            pred = z["pred"].astype(np.float64)
            if not (len(t) == len(rec["t_end"]) and np.allclose(t, rec["t_end"], atol=1e-6, rtol=0)
                    and np.array_equal(z["is_ictal"], rec["is_ictal"])):
                errors.append({"scope": "pdnet", "patient": p, "heldout": k, "error": "npz times/is_ictal do not match reconstructed legacy windows; fold skipped"})
                continue
            onset, end = float(f["onset"]), float(f["end"])
            leg = legacy_pdnet_det_fold(t, det, z["is_ictal"], onset, end, args.event_gap, args.pd_event_refractory)
            leg_pat.append(leg)
            if "far" in f and math.isfinite(float(f["far"])):
                # Verify exact legacy prediction FAR logic from saved f["sop"] on full npz
                cond_l = kofn_condition_from_probs(pred, 0.5, args.pd_n, args.pd_k)
                cand_pos = np.flatnonzero(cond_l)
                s0_legacy = onset - float(f.get("sop", 0.0))
                al_t = t[cand_pos]
                in_suc = (al_t >= s0_legacy) & (al_t < onset)
                not_suc_pos = cand_pos[~in_suc]
                fa_l = int(np.sum(rec["auc_label"][not_suc_pos] == 0))
                ih_l = float(np.sum(rec["auc_label"] == 0)) * 2.0 / 3600.0
                far_l = fa_l / ih_l if ih_l > 0 else float("nan")
                legacy_far_checked += 1
                if math.isfinite(far_l) and abs(far_l - float(f["far"])) < 1e-6:
                    legacy_far_match_count += 1
                # Bridge (b): ONLY replace repeated per-window alarms with sustained-run event alerts,
                # keeping legacy SOP, legacy label0 numerator filter and legacy label0 hour denominator.
                ev_dedup_full = kofn_alert_events(t, pred, args.pd_k, args.pd_n, 0.5,
                                                 refractory=0.0, seg_ids=rec["file_id"], expected_dt=2.0)
                al_dedup = np.array([e["t"] for e in ev_dedup_full], dtype=np.float64)
                keep_d = ~((al_dedup >= s0_legacy) & (al_dedup < onset))
                ad_keep = al_dedup[keep_d]
                if len(ad_keep):
                    pos_map_d = np.searchsorted(t, ad_keep)
                    pos_map_d = np.clip(pos_map_d, 0, len(t) - 1)
                    fa_dedup_lbl0 = int(np.sum(rec["auc_label"][pos_map_d] == 0))
                else:
                    fa_dedup_lbl0 = 0
                far_dedup_same_lbl0 = fa_dedup_lbl0 / ih_l if ih_l > 0 else float("nan")
            else:
                far_dedup_same_lbl0 = float("nan")
                fa_l = 0
                fa_dedup_lbl0 = 0

            # Bridge full-stream clean event rule (file-reset grouping + causal alert timestamp, pre-onset not 0s)
            ev_full_clean = group_detection_events(
                t, det, seg_ids=rec["file_id"], expected_dt=2.0, event_gap=args.event_gap,
                refractory=args.pd_event_refractory, decision=args.det_decision, prob_threshold=args.det_prob_threshold)
            dom_full = domain_intervals_from_mask(t, np.ones(len(t), dtype=bool), 2.0)
            cr_full = eval_detection_events(ev_full_clean, dom_full, [(onset, end)], rec["seizures"])
            m_full_clean = {
                "hit": bool(cr_full["successes"][0]), "latency": cr_full["latencies"][0] if cr_full["successes"][0] else float("nan"),
                "fa": cr_full["false_events"], "fh": cr_full["false_hours"],
            }

            # Unseen fold test windows U_k: exact complement of legacy train_windows exclusion
            unseen = (rec["gend"] > (onset - 7200.0)) & (rec["gstart"] < (end + 7200.0))
            ts = t[unseen]
            ds = det[unseen]
            ps = pred[unseen]
            sids = rec["file_id"][unseen]
            seg_u = contiguous_segment_ids(ts, sids, expected_dt=2.0)
            dom_u = domain_intervals_from_mask(ts, np.ones(len(ts), dtype=bool), 2.0)
            ev_u = group_detection_events(ts, ds, seg_ids=seg_u, expected_dt=2.0, event_gap=args.event_gap,
                                          refractory=args.pd_event_refractory, decision=args.det_decision,
                                          prob_threshold=args.det_prob_threshold)
            cu = eval_detection_events(ev_u, dom_u, [(onset, end)], rec["seizures"])
            m_un_clean = {
                "hit": bool(cu["successes"][0]), "latency": cu["latencies"][0] if cu["successes"][0] else float("nan"),
                "fa": cu["false_events"], "fh": cu["false_hours"],
            }

            # Unseen-domain prediction reference alerts for OOF SOP & calibration
            ref_ev = kofn_alert_events(ts, ps, args.pd_k, args.pd_n, args.sop_ref_threshold, 0.0,
                                       seg_ids=seg_u, expected_dt=2.0)
            # Clean AUC availability (outside-2h label0 windows are in training pool for legacy models)
            neg0_u = int(np.sum(ps * 0 + (rec["pred_label"][unseen] == 0)))
            st_pred_u = {"times": ts, "pred": ps, "seg": seg_u, "onset": onset, "end": end,
                         "ev_fixed_cache": None}
            tmp_folds.append({
                "k": k, "onset": onset, "end": end, "leg": leg,
                "m_full_clean": m_full_clean, "m_un_clean": m_un_clean,
                "st_u": st_pred_u, "dom_u": dom_u, "ref_ev_u": ref_ev,
                "far_legacy": float(f.get("far", float("nan"))),
                "far_dedup_same_lbl0": far_dedup_same_lbl0,
                "ih_legacy": float(np.sum(rec["auc_label"] == 0)) * 2.0 / 3600.0,
                "fa_dedup_int": int(fa_dedup_lbl0),
                "fa_legacy_int": int(fa_l),
            })

        all_leg_by_pat[p] = leg_pat
        for fm in tmp_folds:
            leg_rows_all.append(fm["leg"])
        if tmp_folds:
            n_lbl0_h = sum(fm["ih_legacy"] for fm in tmp_folds)
            fa_l_s = sum(fm["fa_legacy_int"] for fm in tmp_folds)
            fa_d_s = sum(fm["fa_dedup_int"] for fm in tmp_folds)
            pat_rows_legacy_fa.append(fa_l_s / n_lbl0_h if n_lbl0_h > 0 else float("nan"))
            pat_rows_dedup_far_same_label0.append(fa_d_s / n_lbl0_h if n_lbl0_h > 0 else float("nan"))

        # Two-pass OOF SOP and OOF-calibrated thresholds on unseen domains (complete patient folds only for primary)
        sops_oof, pred_ref_ev_fixed = {}, {}
        for fm in tmp_folds:
            leads = []
            for fm2 in tmp_folds:
                if fm2["k"] == fm["k"]:
                    continue
                g0 = fm2["onset"]
                cand = [e["t"] for e in fm2["ref_ev_u"] if g0 - 3600.0 <= e["t"] < g0]
                if cand:
                    leads.append(g0 - min(cand))
            sop_k = min(3600.0, float(np.mean(leads)) if leads else float(args.fallback_sop_sec))
            sops_oof[fm["k"]] = sop_k
            ev_fix = kofn_alert_events(fm["st_u"]["times"], fm["st_u"]["pred"], args.pd_k, args.pd_n,
                                       args.pd_pred_threshold, args.pd_pred_refractory,
                                       seg_ids=fm["st_u"]["seg"], expected_dt=2.0)
            fm["ev_fix"] = ev_fix

        for fm in tmp_folds:
            k = fm["k"]
            onset, end = fm["onset"], fm["end"]
            ts_u, ps_u = fm["st_u"]["times"], fm["st_u"]["pred"]
            all_ictal = rec["seizures"]
            target = [(onset - sops_oof[k], onset)]
            exc = merge_intervals(target + all_ictal)
            r_fix = eval_prediction_events(fm["ev_fix"], fm["dom_u"], target, exc)
            m_fix = {"hit": bool(r_fix["hits"][0]), "latency": r_fix["leads_from_window_end_sec"][0] if r_fix["hits"][0] else float("nan"),
                     "fa": r_fix["false_events"], "fh": r_fix["false_hours"]}

            # OOF threshold calibration using other folds only
            other_streams = []
            for fm2 in tmp_folds:
                if fm2["k"] == k:
                    continue
                tg2 = [(fm2["onset"] - sops_oof[fm2["k"]], fm2["onset"])]
                exc2 = merge_intervals(tg2 + all_ictal)
                other_streams.append((fm2["st_u"], fm2["dom_u"], tg2, exc2))
            grid = [float(x) for x in args.threshold_grid.split(",") if x.strip()]
            th_cal, ok_met = _choose_oof_threshold(other_streams, grid, args.pd_k, args.pd_n,
                                                  args.pd_pred_refractory, args.calib_target_far, args.pd_pred_threshold)
            ev_cal = kofn_alert_events(ts_u, ps_u, args.pd_k, args.pd_n, th_cal, args.pd_pred_refractory,
                                       seg_ids=fm["st_u"]["seg"], expected_dt=2.0)
            r_cal = eval_prediction_events(ev_cal, fm["dom_u"], target, exc)
            m_cal = {"hit": bool(r_cal["hits"][0]), "latency": r_cal["leads_from_window_end_sec"][0] if r_cal["hits"][0] else float("nan"),
                     "fa": r_cal["false_events"], "fh": r_cal["false_hours"]}

            pat_fold_clean_full.setdefault(p, []).append(fm["m_full_clean"])
            pat_fold_clean_unseen.setdefault(p, []).append(m_un_clean)
            pat_fold_pred_unseen_fixed.setdefault(p, []).append(m_fix)
            pat_fold_pred_unseen_cal.setdefault(p, []).append(m_cal)

            # Bundles for random baseline (clean unseen fold domain)
            all_seiz_u = rec["seizures"]
            fa_dom_det = subtract_intervals(dom_u, all_seiz_u)
            bundles_raw.setdefault("pdnet_det_clean_unseen", []).extend(build_segment_bundle_dicts(
                "detection", dom_u, [(onset, end, onset)], fa_dom_det,
                [e["t"] for e in ev_u], p, f"k{k:03d}"))
            fa_dom_pred = subtract_intervals(dom_u, exc)
            bundles_raw.setdefault("pdnet_pred_event_dedup_fixed", []).extend(build_segment_bundle_dicts(
                "prediction", dom_u, [(target[0][0], target[0][1], onset)], fa_dom_pred,
                [e["t"] for e in fm["ev_fix"]], p, f"k{k:03d}"))
            _ = fa_dom_pred, fa_dom_det

    # Legacy summary verification against pdnet_detection_far.json
    leg_overall_repro = _legacy_det_overall(leg_rows_all)
    far_json = Path(args.pd_detection_far_json) if args.pd_detection_far_json else (Path(sim_root) / "pdnet_detection_far.json")
    stored_overall = None
    verify_info = {"stored_file": str(far_json), "exists": far_json.exists()}
    if far_json.exists():
        try:
            stored_overall = json.loads(far_json.read_text(encoding="utf-8")).get("overall")
            if stored_overall:
                verify_info["stored_overall"] = {k: stored_overall.get(k) for k in ("folds", "event_sn", "event_far", "event_latency", "event_false")}
                verify_info["recomputed_legacy_overall"] = {k: leg_overall_repro.get(k) for k in ("folds", "event_sn", "event_far", "event_latency", "event_false")}
                verify_info["matches_stored"] = (
                    int(stored_overall.get("folds", -1)) == int(leg_overall_repro.get("folds", -2))
                    and abs(float(stored_overall.get("event_far", -1)) - float(leg_overall_repro.get("event_far", -2))) < 1e-6
                    and abs(float(stored_overall.get("event_sn", -1)) - float(leg_overall_repro.get("event_sn", -2))) < 1e-9
                )
        except Exception as e:
            verify_info["error"] = repr(e)
    verify_info["legacy_prediction_far_exact_match_folds"] = f"{legacy_far_match_count}/{legacy_far_checked}"

    # Filter primary summaries to complete patients (all folds present vs reconstructed cache seizures)
    complete_set = {p for p in pat_fold_clean_unseen if not any(x["patient"] == p for x in partial_patients)}
    if not complete_set:
        complete_set = set(pat_fold_clean_unseen.keys())

    def sub_pd(dct, keep):
        return {p: v for p, v in dct.items() if p in keep}

    complete_pat_names = sorted(complete_set)
    clean_full_s = _clean_det_agg(sub_pd(pat_fold_clean_full, complete_set))
    clean_un_s = _clean_det_agg(sub_pd(pat_fold_clean_unseen, complete_set))
    clean_un_no_chb08 = _clean_det_agg(sub_pd(pat_fold_clean_unseen, {p for p in complete_set if p != "chb08"}))
    pf_fix_s = _clean_det_agg(sub_pd(pat_fold_pred_unseen_fixed, complete_set))
    pf_cal_s = _clean_det_agg(sub_pd(pat_fold_pred_unseen_cal, complete_set))

    out.update({
        "verification_against_stored": verify_info,
        "legacy_full_stream_reported_metrics": {k: v for k, v in leg_overall_repro.items()},
        "prediction_far_bridge_note": "legacy mean per-patient FAR (ratio of summed false counts / summed label0 hours) vs event-dedup on EXACT same legacy label0 numerator/denominator/SOP",
        "prediction_mean_legacy_far": _safe_mean(pat_rows_legacy_fa),
        "prediction_mean_far_after_event_dedup_same_label0_domain": _safe_mean(pat_rows_dedup_far_same_label0),
        "complete_patients_used_in_primary": len(complete_set),
        "complete_patient_names": complete_pat_names,
        "partial_or_skipped_patients": partial_patients,
        "detection_bridge": {
            "A_legacy_full_stream_reproduced": {k: v for k, v in leg_overall_repro.items()},
            "B_full_stream_clean_event_rule_and_file_resets_complete_patients": {k: v for k, v in clean_full_s.items() if not k.startswith("_")},
            "C_unseen_fold_domain_clean_event_rule_paper_macro_and_pooled_complete_patients": {k: v for k, v in clean_un_s.items() if not k.startswith("_")},
            "D_unseen_fold_clean_rule_excluding_chb08": {k: v for k, v in clean_un_no_chb08.items() if not k.startswith("_")},
        },
        "detection_clean_unseen_per_patient": clean_un_s.get("_per_patient", {}),
        "paper_pdnet_reference_only": {
            "detector_alone_macro": {"sn_pct": 99.0, "far_per_h": 3.01, "td_sec": 2.34},
            "two_stage_macro": {"sn_pct": 99.0, "far_per_h": 0.43, "td_sec": 3.52},
            "note": "Compare C far_patient_macro / sn_patient_macro / latency_patient_macro to these macro paper values, NOT far_pooled.",
        },
        "prediction_on_unseen_domain_event_dedup": {
            "fixed_threshold_sop_from_other_folds_oof": _clean_pred_agg(sub_pd(pat_fold_pred_unseen_fixed, complete_set)),
            "oof_calibrated_threshold_sop_from_other_folds": _clean_pred_agg(sub_pd(pat_fold_pred_unseen_cal, complete_set)),
            "clean_interictal_auc_note": "Not computed on legacy models because all outside-2h label0 windows were in training pool; clean OOF AUC requires new training script fix_pdnet_paper_20261229.py.",
        },
    })
    return out


def _macro_auc(vals):
    return _safe_mean(vals)


def analyze_repnet_run(root, label, sim_root, args, bundles_raw, errors):
    root = Path(root)
    out = {"label": label, "input_root": str(root), "exists": root.exists()}
    if not root.exists():
        return out
    cache_root = Path(sim_root) / "repnet"
    pjs = sorted(root.glob("patient_chb*.json"))
    out["patient_json_count"] = len(pjs)

    # Load stored sweep summary for reference verification
    sweep_files = sorted(root.glob("repnet_threshold_*.json"))
    stored_sweep = None
    if sweep_files:
        # prefer threshold 0.10 if present
        pick = next((p for p in sweep_files if p.name == "repnet_threshold_0.10.json"), sweep_files[0])
        try:
            stored_sweep = json.loads(pick.read_text(encoding="utf-8")).get("overall")
            out["stored_sweep_file"] = str(pick)
        except Exception:
            pass

    pat_records = {}
    partial_patients = []
    legacy_overall_fpr_repro = []

    modes_order = ["saved_mmcd", "base_eval", "block_mmcd_seg_reset", "causal_mmcd_seg_reset"]
    # For each patient build non-duplicated assignment of interictal timestamps to folds that had them as label0 test
    for pj in pjs:
        p = pj.stem.replace("patient_", "")
        meta_p = cache_root / p / "meta.json"
        if not meta_p.exists():
            errors.append({"scope": label, "patient": p, "error": f"missing repnet cache meta {meta_p}"})
            continue
        rec = reconstruct_legacy_windows(meta_p, "repnet", merge_gap_sec=args.merge_gap_sec)
        pdata = json.loads(pj.read_text(encoding="utf-8"))
        folds = sorted(pdata.get("folds", []), key=lambda f: int(f["heldout"]))
        complete = (len(folds) == len(rec["seizures"]) and len(folds) > 0)
        if not complete:
            partial_patients.append({"patient": p, "folds_in_json": len(folds), "expected_from_cache": len(rec["seizures"])})

        fdata = []
        for f in folds:
            k = int(f["heldout"])
            npz_p = root / f"patient_{p}_sz{k:02d}_probs.npz"
            if not npz_p.exists():
                errors.append({"scope": label, "patient": p, "heldout": k, "error": "missing repnet npz"})
                continue
            z = np.load(npz_p)
            t = z["times"].astype(np.float64)
            lab = z["labels"].astype(np.int8)
            if not rec["_lookup_unique"] or any(float(tt) not in rec["_lookup"] for tt in t.tolist()):
                errors.append({"scope": label, "patient": p, "heldout": k, "error": "npz times not in reconstructed cache grid; skipped"})
                continue
            idx_full = np.array([rec["_lookup"][float(tt)] for tt in t.tolist()], dtype=np.int64)
            seg_file = rec["file_id"][idx_full]
            # Label sanity against ground truth intervals
            onset = float(f["seizure_start"])
            exp_lab = fold_interictal_labels_repnet(rec, onset)[idx_full]
            lbl_ok = np.array_equal(lab, exp_lab)
            if not lbl_ok:
                errors.append({"scope": label, "patient": p, "heldout": k, "error": "npz labels differ from reconstructed heldout label formula; skipped"})
                continue
            fdata.append({"k": k, "onset": onset, "end": float(f.get("seizure_end", 0.0)),
                          "t": t, "lab": lab, "seg_file": seg_file, "z": {key: z[key] for key in z.files}})

        # Eligibility map for non-duplicated interictal assignment (uses ONLY fold test labels, never scores)
        t_labels = {}
        for li, fd in enumerate(fdata):
            for tt, ll in zip(fd["t"].tolist(), fd["lab"].tolist()):
                if int(ll) == 0:
                    t_labels.setdefault(float(tt), []).append(li)
        all_inter_t = sorted(t_labels.keys(), key=lambda t: (len(t_labels[t]), t))
        assign_count = {li: 0 for li in range(len(fdata))}
        assign_fold = {}
        for t in all_inter_t:
            el = t_labels[t]
            chosen = min(el, key=lambda li: (assign_count[li], li))
            assign_fold[t] = chosen
            assign_count[chosen] += 1

        # Precompute probabilities per mode per fold (stream segment resets on file IDs)
        mode_probs = {m: [] for m in modes_order}
        for fd in fdata:
            z = fd["z"]
            t = fd["t"]
            seg_cont = contiguous_segment_ids(t, fd["seg_file"], expected_dt=15.0)
            mode_probs["saved_mmcd"].append(z["mmcd"] if "mmcd" in z else None)
            mode_probs["base_eval"].append(z["base"] if "base" in z else None)
            if "base" in z:
                mode_probs["block_mmcd_seg_reset"].append(apply_mmcd(z["base"], seg_cont, args.mmcd_d, causal=False))
                mode_probs["causal_mmcd_seg_reset"].append(apply_mmcd(z["base"], seg_cont, args.mmcd_d, causal=True))
            else:
                mode_probs["block_mmcd_seg_reset"].append(None)
                mode_probs["causal_mmcd_seg_reset"].append(None)

        # Legacy sweep fpr reproduction per patient (only if labels same legacy sweep format)
        leg_fprs = []
        for fd in fdata:
            t, lab = fd["t"], fd["lab"]
            pr = fd["z"].get("mmcd")
            if pr is None:
                continue
            al = legacy_repnet_alarms(t, pr, args.pred_threshold, args.k, args.n)
            tmap = dict(zip(t.tolist(), lab.tolist()))
            p0, p1 = fd["onset"] - 2100.0, fd["onset"] - 300.0
            fa = sum(1 for tt in al if not (p0 <= tt < p1) and tmap.get(tt, -1) == 0)
            ih = float(np.sum(lab == 0)) * 15.0 / 3600.0
            leg_fprs.append(fa / ih if ih > 0 else float("nan"))
        if leg_fprs:
            legacy_overall_fpr_repro.append(_safe_mean(leg_fprs))

        # Per mode patient metrics on non-duplicated assignment
        mode_pat_res = {}
        for mode in modes_order:
            p_list = mode_probs[mode]
            if any(v is None for v in p_list):
                continue
            hits_k = np.zeros(len(fdata), dtype=int)
            fa_k = np.zeros(len(fdata), dtype=int)
            fh_k = np.zeros(len(fdata), dtype=float)
            auc_y, auc_s = [], []
            for li, fd in enumerate(fdata):
                t, lab, pr = fd["t"], fd["lab"], p_list[li]
                seg_c = contiguous_segment_ids(t, fd["seg_file"], expected_dt=15.0)
                ev = kofn_alert_events(t, pr, args.k, args.n, args.pred_threshold, args.rep_refractory,
                                       seg_ids=seg_c, expected_dt=15.0)
                al_t = np.array([e["t"] for e in ev], dtype=np.float64)
                p0, p1 = fd["onset"] - 2100.0, fd["onset"] - 300.0
                hits_k[li] = int(np.any((al_t >= p0 - 1e-6) & (al_t < p1 - 1e-6)))
                assigned_mask = np.array([(float(tt) in assign_fold and assign_fold[float(tt)] == li) for tt in t.tolist()], dtype=bool)
                dom_k = domain_intervals_from_mask(t, assigned_mask, 15.0)
                fa_k[li] = int(time_in_intervals(al_t, dom_k).sum()) if len(dom_k) else 0
                fh_k[li] = interval_hours(dom_k)
                # OOF AUC pairs: unique assigned negatives + heldout positives from this fold model
                neg_idx = np.flatnonzero(assigned_mask)
                pos_idx = np.flatnonzero(lab == 1)
                auc_y.extend([0] * len(neg_idx) + [1] * len(pos_idx))
                auc_s.extend(np.concatenate([pr[neg_idx], pr[pos_idx]]).tolist())

                if mode in ("saved_mmcd", "block_mmcd_seg_reset", "causal_mmcd_seg_reset"):
                    fa_dom_k = dom_k
                    dom_circle = domain_intervals_from_mask(t, np.ones(len(t), dtype=bool), 15.0)
                    bundles_raw.setdefault(f"repnet_{label}_{mode}", []).extend(build_segment_bundle_dicts(
                        "prediction", dom_circle, [(p0, p1, fd["onset"])], fa_dom_k,
                        al_t.tolist(), p, f"k{fd['k']:03d}"))
            n_f = len(fdata)
            if n_f == 0:
                continue
            fa_tot, fh_tot = int(fa_k.sum()), float(fh_k.sum())
            mode_pat_res[mode] = {
                "n_folds": n_f, "hits": int(hits_k.sum()), "fa": fa_tot, "fh": fh_tot,
                "sn_p": float(hits_k.sum() / n_f), "fpr_p": (fa_tot / fh_tot) if fh_tot > 0 else float("nan"),
                "auc_oof_p": binary_auc(np.asarray(auc_y), np.asarray(auc_s)) if len(auc_y) else float("nan"),
            }
        pat_records[p] = {"complete": complete, "modes": mode_pat_res, "legacy_sweep_fpr_mean": _safe_mean(leg_fprs) if leg_fprs else float("nan")}

    out["legacy_sweep_repro_fpr_mean_over_patients"] = _safe_mean(legacy_overall_fpr_repro)
    if stored_sweep:
        out["stored_sweep_overall"] = stored_sweep
        try:
            out["legacy_sweep_repro_matches_stored"] = abs(float(stored_sweep.get("fpr_mean")) - float(out["legacy_sweep_repro_fpr_mean_over_patients"])) < 1e-6
        except Exception:
            out["legacy_sweep_repro_matches_stored"] = None

    def agg_subset(pred_fn):
        ps = [p for p in pat_records if pred_fn(p) and pat_records[p]["modes"]]
        out_m = {}
        for mode in modes_order:
            recs = [pat_records[p]["modes"][mode] for p in ps if mode in pat_records[p]["modes"]]
            if not recs:
                continue
            nf = sum(r["n_folds"] for r in recs)
            hits = sum(r["hits"] for r in recs)
            fa = sum(r["fa"] for r in recs)
            fh = sum(r["fh"] for r in recs)
            out_m[mode] = {
                "patients": len(recs), "folds": nf, "hits": int(hits),
                "sn_micro_paper_convention": (hits / nf) if nf else float("nan"),
                "fpr_pooled_paper_convention_per_h": (fa / fh) if fh > 0 else float("nan"),
                "fpr_patient_macro_reference_per_h": _safe_mean([r["fpr_p"] for r in recs]),
                "auc_patient_macro_paper_convention": _macro_auc([r["auc_oof_p"] for r in recs]),

                "total_assigned_false_events": fa, "assigned_interictal_hours": fh,
            }
        return out_m

    complete_names = {p for p in pat_records if pat_records[p]["complete"]}
    use_complete = bool(complete_names)
    out["complete_patient_count"] = len(complete_names)
    out["partial_patients_excluded_from_primary"] = partial_patients
    out["primary_subset_note"] = "complete patients only (all expected folds present)" if use_complete else "NO complete patient subset available; subset is partial (warning)"
    pool_pred = (lambda p: pat_records[p]["complete"]) if use_complete else (lambda p: True)
    out["paper_convention_metrics"] = {
        "all_used_patients": agg_subset(pool_pred),
        "excluding_chb08_sensitivity": agg_subset(lambda p: pool_pred(p) and p != "chb08"),
    }
    out["legacy_sweep_macro_fpr_over_same_patients"] = _safe_mean([
        pat_records[p]["legacy_sweep_fpr_mean"] for p in pat_records if pool_pred(p)])
    out["paper_repnet_reference_only"] = {
        "sn_pct_reported_avg": 93.1, "fpr_per_h_reported_avg": 0.033,
        "auc_reported_avg": 0.950, "n_seizures_sum": 87, "interictal_hours_sum": 337.2,
    }
    out["aggregation_convention_proof"] = {
        "sn": "Verified directly from Table IV (p.186): sum N = 87, 6 patients each miss 1 seizure (chb02 66.7%, chb09 75.0%, chb10 85.7%, chb14 85.7%, chb16 83.3%, chb22 66.7%), so total hits = 81 -> micro 81/87 = 93.103% matches Average 93.1. Macro mean of the 18 Sn percentages is 92.39%. Our sn_micro_paper_convention uses this same micro definition.",
        "fpr": "NOT internally consistent in paper Table IV: nonzero printed FPR rows imply 2(chb09, 0.043*46.3h)+2(chb13, 0.143*14h)+1(chb14, 0.200*5h)+3(chb22, 0.231*13h)+1(chb23, 0.078*12.9h) = 9 false alarms. Over sum interictal hours 337.2 h this gives 9/337.2 = 0.02669/h (macro mean of printed FPR = 0.03861/h), neither equals the printed Average 0.033/h. Report our pooled FPR (total FA / evaluated interictal hours) and patient-macro FPR explicitly as separate definitions rather than claiming they reproduce 0.033.",
        "auc": "Mean of the 18 printed per-patient AUCs in Table IV is 0.95206, whereas printed Average AUC is 0.950 (difference 0.00206 exceeds max rounding error 0.0005). Average AUC 0.950 therefore cannot be the simple mean of the printed 18 AUCs (likely pooled/micro AUC across samples or pre-rounding internal aggregation). Our auc_patient_macro_paper_convention is explicitly patient-macro AUC and should be labeled as macro when compared to paper Average.",
    }
    return out




def _legacy_sops(times_by_k, alarms_by_k, onsets_by_k):
    out = {}
    for k in times_by_k:
        leads = []
        for g in times_by_k:
            if g == k:
                continue
            g0 = onsets_by_k[g]
            cand = [t for t in alarms_by_k[g] if g0 - 3600.0 <= t < g0]
            if cand:
                leads.append(g0 - min(cand))
        apt = float(np.mean(leads)) if leads else 3600.0
        out[k] = min(3600.0, max(0.0, apt))
    return out


def _legacy_hetero_summary(args, root_rep, root_pd, errors):
    root_rep, root_pd = Path(root_rep), Path(root_pd)
    if not root_rep.exists() or not root_pd.exists():
        return {"exists": False, "rep_root": str(root_rep), "pd_root": str(root_pd)}
    rep_pjs = {p.stem.replace("patient_", ""): p for p in root_rep.glob("patient_chb*.json")}
    pd_pjs = {p.stem.replace("patient_", ""): p for p in root_pd.glob("patient_chb*.json")}
    common = sorted(set(rep_pjs) & set(pd_pjs))
    tot = {"folds": 0, "stage1_pred": 0, "stage2_pred": 0, "both_pred": 0, "sf": 0, "af": 0, "ih": 0.0, "lats": [], "tlats": []}
    for p in common:
        rd = json.loads(rep_pjs[p].read_text(encoding="utf-8"))
        dd = json.loads(pd_pjs[p].read_text(encoding="utf-8"))
        rf = {int(f["heldout"]): f for f in rd["folds"]}
        pf = {int(f["heldout"]): f for f in dd["folds"]}
        keys = sorted(set(rf) & set(pf))
        if not keys:
            continue
        al_by_k, times_by_k, rp_by_k, pdet_by_k, onset_by_k, end_by_k, rl_by_k = {}, {}, {}, {}, {}, {}, {}
        for k in keys:
            onset = float(rf[k].get("seizure_start", rf[k].get("onset")))
            p_on = float(pf[k]["onset"])
            if abs(onset - p_on) > 1e-6:
                errors.append({"scope": "hetero_legacy", "patient": p, "heldout": k, "error": "onset mismatch >1e-6"})
                continue
            rz = np.load(root_rep / f"patient_{p}_sz{k:02d}_probs.npz")
            pz = np.load(root_pd / f"pdnet_{p}_sz{k:02d}_probs.npz")
            rt, rp, rl = rz["times"], rz[args.rep_mode], rz["labels"]
            al = legacy_repnet_alarms(rt, rp, args.pred_threshold, args.k, args.n)
            times_by_k[k] = rt
            al_by_k[k] = al
            rp_by_k[k] = (rt, al, rl)
            pdet_by_k[k] = (pz["times"], (pz["det"].argmax(axis=1) >= 4) & (pz["det"].argmax(axis=1) <= 6))
            onset_by_k[k] = onset
            end_by_k[k] = float(rf[k].get("seizure_end", pf[k]["end"]))
        sops = _legacy_sops(times_by_k, al_by_k, onset_by_k)
        for k in keys:
            if k not in rp_by_k or k not in pdet_by_k:
                continue
            rt, al, rl = rp_by_k[k]
            dt, dpos = pdet_by_k[k]
            onset, end = onset_by_k[k], end_by_k[k]
            sop = sops[k]
            pre = [t for t in al if onset - sop <= t < onset]
            s1 = bool(pre)
            held = dt[(dt >= onset) & (dt <= end) & dpos]
            s2 = bool(len(held))
            dl = float(held.min() - onset) if s2 else float("nan")
            conf = []
            for t in pre:
                lo, hi = max(float(t), onset), min(float(t) + args.gate_sec, end)
                cand = held[(held >= lo) & (held <= hi)]
                if len(cand):
                    conf.append(float(cand.min()))
            both = bool(conf)
            bl = (min(conf) - onset) if both else float("nan")
            tmap = dict(zip(rt.tolist(), rl.tolist()))
            sf = af = 0
            for t in al:
                if onset - sop <= t < onset:
                    continue
                if tmap.get(float(t), -1) != 0:
                    continue
                sf += 1
                if np.any((dt >= t) & (dt <= t + args.gate_sec) & dpos):
                    af += 1
            ih = float(np.sum(rl == 0)) * 15.0 / 3600.0
            tot["folds"] += 1
            tot["stage1_pred"] += int(s1)
            tot["stage2_pred"] += int(s2)
            tot["both_pred"] += int(both)
            tot["sf"] += sf
            tot["af"] += af
            tot["ih"] += ih
            if s2:
                tot["lats"].append(dl)
            if both:
                tot["tlats"].append(bl)
    n = tot["folds"]
    return {
        "exists": True, "common_patients": len(common), "folds": n,
        "stage1_sn": tot["stage1_pred"] / n if n else float("nan"),
        "stage2_sn": tot["stage2_pred"] / n if n else float("nan"),
        "two_stage_sn": tot["both_pred"] / n if n else float("nan"),
        "stage1_fpr": tot["sf"] / tot["ih"] if tot["ih"] > 0 else float("nan"),
        "two_stage_fpr": tot["af"] / tot["ih"] if tot["ih"] > 0 else float("nan"),
        "stage1_false_alarms": tot["sf"], "accepted_false_alarms": tot["af"],
        "det_latency": _safe_mean(tot["lats"]), "two_stage_latency": _safe_mean(tot["tlats"]),
        "common_patients_list": common,
    }


def _refractory_points_in_domain(points, domain_intervals, refractory):
    out = []
    pts = np.asarray(sorted(set(float(x) for x in points)), dtype=np.float64)
    for A, B in merge_intervals(domain_intervals):
        sub = pts[(pts >= A - 1e-6) & (pts <= B + 1e-6)]
        last = -1e30
        for t in sub.tolist():
            if refractory <= 0 or t - last >= refractory - 1e-9:
                out.append(float(t))
                last = float(t)
    return sorted(out)


def _clean_det_summary_dict(det_res):
    return {k: v for k, v in det_res.items() if not k.startswith("_")}


def _agg_policy_fold_rows(rows):
    """rows: list of dicts with hit, fa, fh, u_minus_onset_first (sec), lead_min."""
    n = len(rows)
    if not n:
        return {}
    hits = sum(int(r["hit"]) for r in rows)
    fa = sum(int(r["fa"]) for r in rows)
    fh = sum(float(r["fh"]) for r in rows)
    leads = [r["lead_min"] for r in rows if r["hit"] and math.isfinite(r["lead_min"])]
    d_on = [r["u_minus_onset_first"] for r in rows if math.isfinite(r["u_minus_onset_first"])]
    return {
        "folds": n, "hits": int(hits), "sn_micro": hits / n,
        "sn_patient_macro": None,  # filled by caller when patient grouping available
        "fa": int(fa), "fa_hours": float(fh),
        "far_pooled_over_matched_false_hours": (fa / fh) if fh > 0 else float("nan"),
        "mean_preictal_lead_min_over_hit_folds": _safe_mean(leads),
        "mean_first_user_alert_minus_onset_sec_over_alert_folds": _safe_mean(d_on),
        "sign_note": "u_minus_onset_first < 0 means user alert happened BEFORE seizure onset; >0 means after onset.",
    }


def analyze_hetero(args, sim_root, bundles_raw, errors):
    root_rep = Path(args.het_repnet_root) if args.het_repnet_root else (Path(sim_root) / "repnet_patient_runs_strict_v2")
    root_pd = Path(args.pdnet_runs) if args.pdnet_runs else (Path(sim_root) / "pdnet_runs")
    out = {"repnet_root": str(root_rep), "pdnet_root": str(root_pd)}

    leg = _legacy_hetero_summary(args, root_rep, root_pd, errors)
    out["legacy_reproduction"] = leg
    stored_matches = []
    for fn in ("two_stage_results_strict.json", "two_stage_results.json"):
        sj = Path(sim_root) / fn
        if sj.exists() and leg.get("exists"):
            try:
                sd = json.loads(sj.read_text(encoding="utf-8"))
                matches = (int(sd.get("folds", -1)) == int(leg["folds"])
                           and abs(float(sd.get("two_stage_sn", -1)) - leg["two_stage_sn"]) < 1e-9
                           and abs(float(sd.get("two_stage_fpr", -1)) - leg["two_stage_fpr"]) < 1e-6)
                stored_matches.append({"file": str(sj), "stored_sn": sd.get("two_stage_sn"),
                                       "repro_sn": leg["two_stage_sn"], "matches": bool(matches)})
            except Exception as e:
                stored_matches.append({"file": str(sj), "error": repr(e)})
    out["stored_json_verification"] = stored_matches
    if not leg.get("exists"):
        return out

    rec_cache_pd = {}
    rec_cache_rep = {}
    pair_rows_by_cfg = {}
    pair_pat_by_cfg = {}
    c_grid = [float(x) for x in args.c_grid.split(",") if x.strip()]
    c_cfgs = [("fixed_gate", None)] + [(f"confidence_c_{c:g}", c) for c in c_grid]
    modes = ["saved_mmcd", "causal_mmcd_seg_reset"]

    common_pats = sorted(set(leg["common_patients_list"]))
    # Preload per-patient fold data and reconstruct meta file segments
    patient_data = {}
    for p in common_pats:
        rpj = root_rep / f"patient_{p}.json"
        ppj = root_pd / f"patient_{p}.json"
        rmeta_p, pmeta_p = Path(sim_root) / "repnet" / p / "meta.json", Path(sim_root) / "pdnet" / p / "meta.json"
        if not (rmeta_p.exists() and pmeta_p.exists()):
            errors.append({"scope": "hetero", "patient": p, "error": "missing rep/pd cache meta.json"})
            continue
        rrec = reconstruct_legacy_windows(rmeta_p, "repnet", merge_gap_sec=args.merge_gap_sec)
        prec = reconstruct_legacy_windows(pmeta_p, "pdnet", merge_gap_sec=args.merge_gap_sec)
        rd = json.loads(rpj.read_text(encoding="utf-8"))
        dd = json.loads(ppj.read_text(encoding="utf-8"))
        rf = {int(f["heldout"]): f for f in rd["folds"]}
        pf = {int(f["heldout"]): f for f in dd["folds"]}
        pairs = []
        for kr, rp_f in sorted(rf.items()):
            # Match PDNet fold by exact physical seizure onset (robust to different local fold indices)
            ons = float(rp_f["seizure_start"])
            cand_kp = [kp for kp, fp in pf.items() if abs(float(fp["onset"]) - ons) <= 1e-6]
            if not cand_kp:
                continue
            kp = cand_kp[0]
            rp_np = root_rep / f"patient_{p}_sz{kr:02d}_probs.npz"
            pd_np = root_pd / f"pdnet_{p}_sz{kp:02d}_probs.npz"
            if not (rp_np.exists() and pd_np.exists()):
                errors.append({"scope": "hetero", "patient": p, "error": f"missing npz for pair {kr}/{kp}"})
                continue
            rz = np.load(rp_np)
            pz = np.load(pd_np)
            rt = rz["times"].astype(np.float64)
            dt = pz["times"].astype(np.float64)
            if not all(float(x) in rrec["_lookup"] for x in rt.tolist()):
                errors.append({"scope": "hetero", "patient": p, "error": f"RepNet times not in cache grid fold {kr}"})
                continue
            if not (len(dt) == len(prec["t_end"]) and np.allclose(dt, prec["t_end"], atol=1e-6, rtol=0)):
                errors.append({"scope": "hetero", "patient": p, "error": f"PDNet times mismatch cache grid fold {kp}"})
                continue
            seg_rt = rrec["file_id"][[rrec["_lookup"][float(x)] for x in rt.tolist()]]
            seg_dt = prec["file_id"]
            zdict = {k: rz[k] for k in rz.files}
            mmcd_mode = zdict.get("mmcd", zdict.get("base"))
            causal_mmcd = apply_mmcd(zdict["base"], contiguous_segment_ids(rt, seg_rt, 15.0), args.mmcd_d, causal=True) if "base" in zdict else mmcd_mode
            pd_det = pz["det"]
            ev_det_all = group_detection_events(dt, pd_det, seg_ids=seg_dt, expected_dt=2.0,
                                                event_gap=args.event_gap, refractory=args.pd_event_refractory,
                                                decision=args.det_decision, prob_threshold=args.det_prob_threshold)
            pairs.append({
                "patient": p, "kr": kr, "kp": kp, "onset": ons,
                "end": float(rp_f.get("seizure_end", pf[kp]["end"])),
                "rt": rt, "seg_rt": seg_rt, "rl": rz["labels"],
                "base": zdict.get("base", mmcd_mode), "mcd": zdict.get("mcd", mmcd_mode),
                "mmcd_mode": mmcd_mode, "saved_mmcd": zdict.get("mmcd", mmcd_mode), "causal_mmcd_seg_reset": causal_mmcd,
                "dt": dt, "seg_dt": seg_dt, "det_pt": np.array([e["t"] for e in ev_det_all], dtype=np.float64),
            })
        if pairs:
            patient_data[p] = pairs

    for mode in modes:
        # Precompute RepNet reference alerts per pair and OOF SOP from other pairs in same patient
        for pairs in patient_data.values():
            for pr in pairs:
                rp = pr["saved_mmcd"] if mode == "saved_mmcd" else pr["causal_mmcd_seg_reset"]
                seg_c = contiguous_segment_ids(pr["rt"], pr["seg_rt"], expected_dt=15.0)
                ev = kofn_alert_events(pr["rt"], rp, args.k, args.n, args.pred_threshold, args.rep_refractory,
                                       seg_ids=seg_c, expected_dt=15.0)
                pr[f"al_{mode}"] = [e["t"] for e in ev]
                pr[f"ev_{mode}"] = ev
                pr[f"seg_c_{mode}"] = seg_c
                slt = {}
                for ii, tt in enumerate(pr["rt"].tolist()):
                    sg_i = int(seg_c[ii])
                    if tt > slt.get(sg_i, -1e30):
                        slt[sg_i] = tt
                pr[f"seg_last_t_{mode}"] = slt
                pr[f"tmap_pos_{mode}"] = {float(tt): ii for ii, tt in enumerate(pr["rt"].tolist())}
        sops_pair = {}
        for p, pairs in patient_data.items():
            for pr in pairs:
                leads = []
                for other in pairs:
                    if other["kr"] == pr["kr"]:
                        continue
                    g0 = other["onset"]
                    cand = [t for t in other[f"al_{mode}"] if g0 - 3600.0 <= t < g0]
                    if cand:
                        leads.append(g0 - min(cand))
                apt = float(np.mean(leads)) if leads else float(args.fallback_sop_sec)
                sops_pair[(p, pr["kr"])] = min(3600.0, max(0.0, apt))

        for cfg_label, c_val in c_cfgs:
            fold_rows_polA, fold_rows_polB, fold_rows_polC = [], [], []
            pat_hits_polB = {}
            active_fracs, fixed_active_ref = [], []
            for p, pairs in patient_data.items():
                for pr in pairs:
                    rt = pr["rt"]
                    rp = pr["saved_mmcd"] if mode == "saved_mmcd" else pr["causal_mmcd_seg_reset"]
                    seg_c = pr[f"seg_c_{mode}"]
                    dom_rt = domain_intervals_from_mask(rt, np.ones(len(rt), dtype=bool), 15.0)
                    dom_pd = domain_intervals_from_mask(pr["dt"], np.ones(len(pr["dt"]), dtype=bool), 2.0)
                    dom_common = intersect_intervals(dom_rt, dom_pd)
                    dom_h = interval_hours(dom_common)
                    sop_i = sops_pair[(p, pr["kr"])]
                    onset, end = pr["onset"], pr["end"]
                    tmap_pos = pr[f"tmap_pos_{mode}"]
                    seg_last_t = pr[f"seg_last_t_{mode}"]
                    intervals, al_t_for_policyA = [], []
                    al_events = pr[f"ev_{mode}"]
                    for e in al_events:
                        t = float(e["t"])
                        idx = tmap_pos.get(t)
                        if idx is None:
                            continue
                        unc = 0.5 * (abs(float(pr["base"][idx]) - float(pr["mcd"][idx])) + abs(float(pr["mcd"][idx]) - float(rp[idx])))
                        conf = float(np.clip(float(rp[idx]) * max(0.0, 1.0 - args.unc_weight * unc), 0.0, 1.0))
                        if c_val is None:
                            act, gd = True, float(args.gate_sec)
                        else:
                            act = conf >= float(c_val)
                            gd = args.gate_min + (args.gate_max - args.gate_min) * (1.0 - conf)
                            gd = min(args.gate_max, max(gd, sop_i + 300.0))
                        if act:
                            sg = int(seg_c[idx])
                            hi_cap = seg_last_t.get(sg, t + gd)
                            intervals.append((t, min(t + gd, hi_cap)))
                            al_t_for_policyA.append(t)
                    active_iv = intersect_intervals(merge_intervals(intervals, gap=0.0), dom_common)
                    act_h = interval_hours(active_iv)
                    af_common = (act_h / dom_h) if dom_h > 0 else float("nan")
                    active_fracs.append(af_common)

                    # Policy A: candidate alert shown to user at RepNet candidate time (no retroactive deletion)
                    target_sop = (onset - sop_i, onset)
                    fixed_pre = (onset - 2100.0, onset - 300.0)
                    rec_pd_local = rec_cache_pd.get(p)
                    if rec_pd_local is None:
                        rec_pd_local = reconstruct_legacy_windows(Path(sim_root) / "pdnet" / p / "meta.json", "pdnet", args.merge_gap_sec)
                        rec_cache_pd[p] = rec_pd_local
                    all_ictal = rec_pd_local["seizures"]
                    protected_ictal = intersect_intervals(all_ictal, dom_common)

                    accA = domain_alert_accounting(al_t_for_policyA, dom_common, [target_sop], protected_ictal)
                    hitA = accA["target_window_alerts"] > 0
                    in_t_alertsA = time_in_intervals(accA["ts_dom"], [target_sop])
                    leadA = float((onset - accA["ts_dom"][in_t_alertsA].min()) / 60.0) if hitA and in_t_alertsA.any() else float("nan")
                    fold_rows_polA.append({"patient": p, "hit": hitA, "fa": accA["false_alerts"], "fh": accA["false_hours"],
                                           "u_minus_onset_first": (float(accA["ts_dom"][in_t_alertsA].min()) - onset) if hitA and in_t_alertsA.any() else float("nan"),
                                           "lead_min": leadA})

                    # Policy B: causal gate [t, t+gd]; PDNet confirmation event inside gate emits user alert at that time
                    # NO ground-truth onset in gate start! User alert time t_u determines whether pre-onset or post-onset.
                    conf_times = pr["det_pt"][time_in_intervals(pr["det_pt"], active_iv)] if len(active_iv) else np.array([])
                    uB = _refractory_points_in_domain(conf_times, dom_common, args.system_refractory_sec)
                    accB = domain_alert_accounting(uB, dom_common, [target_sop], protected_ictal)
                    assert abs(accB["false_hours"] - accA["false_hours"]) < 1e-9, "Policy A/B false hours must match"
                    hitB = accB["target_window_alerts"] > 0
                    in_t_alertsB = time_in_intervals(accB["ts_dom"], [target_sop])
                    leadB = float((onset - accB["ts_dom"][in_t_alertsB].min()) / 60.0) if hitB and in_t_alertsB.any() else float("nan")
                    first_u = float(accB["ts_dom"][0]) if len(accB["ts_dom"]) else float("nan")
                    fold_rows_polB.append({"patient": p, "hit": hitB, "fa": accB["false_alerts"], "fh": accB["false_hours"],
                                           "u_minus_onset_first": (first_u - onset) if math.isfinite(first_u) else float("nan"),
                                           "lead_min": leadB, "fixed_preictal_hit": int(accB["ts_dom"][time_in_intervals(accB["ts_dom"], [fixed_pre])].size > 0)})

                    # Policy C: policy B user alerts UNION continuous fallback PDNet detection alerts (explicit cost)
                    fallback_all = pr["det_pt"][time_in_intervals(pr["det_pt"], dom_common)] if len(dom_common) else np.array([])
                    uC = _refractory_points_in_domain(list(uB) + fallback_all.tolist(), dom_common, args.system_refractory_sec)
                    accC = domain_alert_accounting(uC, dom_common, [target_sop], protected_ictal)
                    assert abs(accC["false_hours"] - accB["false_hours"]) < 1e-9
                    hitC = accC["target_window_alerts"] > 0
                    uC_arr = np.asarray(accC["ts_dom"], dtype=np.float64)
                    in_t_C = time_in_intervals(uC_arr, [target_sop])
                    leadC = float((onset - uC_arr[in_t_C].min()) / 60.0) if hitC and in_t_C.any() else float("nan")
                    fold_rows_polC.append({"patient": p, "hit": hitC, "fa": accC["false_alerts"], "fh": accC["false_hours"],
                                           "u_minus_onset_first": (float(accC["ts_dom"][0]) - onset) if len(accC["ts_dom"]) else float("nan"),
                                           "lead_min": leadC})

                    # Randomization bundles on fixed domain and fixed false domain
                    should_bundle = (cfg_label == "fixed_gate") or (c_val is not None and abs(c_val - args.bundle_c) < 1e-9)
                    if should_bundle and mode in ("saved_mmcd", "causal_mmcd_seg_reset"):
                        btA = accA["false_domain"]
                        bundles_raw.setdefault(f"hetero_{mode}_{cfg_label}_policyA_immediate", []).extend(
                            build_segment_bundle_dicts("prediction", dom_common, [(target_sop[0], target_sop[1], onset)], btA, al_t_for_policyA, p, f"r{pr['kr']:03d}"))
                        bundles_raw.setdefault(f"hetero_{mode}_{cfg_label}_policyB_confirmed", []).extend(
                            build_segment_bundle_dicts("prediction", dom_common, [(target_sop[0], target_sop[1], onset)], accB["false_domain"], uB, p, f"r{pr['kr']:03d}"))

            # Summarize policy rows overall (fold-micro Sn and pooled matched-FA hours FAR) plus patient macro where patients complete
            def summarize_policy(rows):
                if not rows:
                    return {}
                base_s = _agg_policy_fold_rows(rows)
                # Group by patient for patient-macro Sn
                by_p = {}
                for r in rows:
                    by_p.setdefault(r["patient"], []).append(int(r["hit"]))
                base_s["sn_patient_macro"] = float(np.mean([np.mean(v) for v in by_p.values() if v]))
                base_s["patients"] = len(by_p)
                return base_s

            sumA, sumB, sumC = summarize_policy(fold_rows_polA), summarize_policy(fold_rows_polB), summarize_policy(fold_rows_polC)
            # Conditional vs incremental rescue (clear labels, fixes Rescue Sn ambiguity)
            early_hits = int(sumB.get("hits", 0))
            comb_hits = int(sumC.get("hits", 0))
            n_folds = int(sumB.get("folds", 0))
            rescue_extra = max(0, comb_hits - early_hits)
            early_misses = max(1, n_folds - early_hits)
            pair_rows_by_cfg[(mode, cfg_label)] = {
                "mode": mode, "gating": cfg_label, "threshold_c": c_val,
                "policyA_immediate_predictor_alert_to_user": sumA,
                "policyB_causal_gate_confirmed_user_alert": sumB,
                "policyC_combined_with_continuous_fallback": sumC,
                "fixed_preictal_minus35_to_minus5_window_hit_rate_policyB": sum(int(r["fixed_preictal_hit"]) for r in fold_rows_polB) / max(1, len(fold_rows_polB)),
                "early_hits_B": early_hits, "combined_hits_C": comb_hits,
                "rescue_increment_pct_points_of_all_folds": (100.0 * (comb_hits - early_hits) / n_folds) if n_folds else float("nan"),
                "conditional_rescue_rate_of_early_misses": (rescue_extra / early_misses) if early_misses > 0 else float("nan"),
                "detector_active_fraction_on_common_domain_mean": _safe_mean(active_fracs),
                "compute_note": "active_fraction numerator and denominator both measured on identical common supported domain; Policy A/B/C share identical false_domain hours.",
            }
    out["clean_causal_user_alert_policies"] = [pair_rows_by_cfg[k] for k in sorted(pair_rows_by_cfg.keys())]
    out["naming_note"] = "按你的决定命名为预测+检测（仿PDNet two-stage，Stage1换RepNet）。Policy A 是 RepNet 候选报警即时通知用户；Policy B 是门控确认后才通知用户；Policy C 叠加连续 detector fallback。三者用完全相同的 false 时间域和小时分母。"
    return out




def _fmt(v):
    if v is None:
        return "NA"
    if isinstance(v, float):
        return f"{v:.4f}" if math.isfinite(v) else "NA"
    return str(v)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-root", default=str(Path.home() / "simulation" / "epilepsy_repro_full"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p02_p03_p06_p08_offline_review"))
    ap.add_argument("--pdnet-runs", default="")
    ap.add_argument("--pdnet-cache", default="")
    ap.add_argument("--pd-detection-far-json", default="")
    ap.add_argument("--het-repnet-root", default="")
    ap.add_argument("--extra-repnet-roots", default="", help="comma separated label=/abs/path entries")
    # Metric parameters (explicitly separated by model/task)
    ap.add_argument("--merge-gap-sec", type=float, default=1800.0, help="legacy reconstruction merge gap (must match run config)")
    ap.add_argument("--mode", default="mmcd", help="unused alias guard")
    ap.add_argument("--rep-mode", default="mmcd")
    ap.add_argument("--pred-threshold", type=float, default=0.1, help="RepNet prediction threshold")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--rep-refractory", type=float, default=1800.0, help="RepNet refractory seconds (30 min)")
    ap.add_argument("--mmcd-d", type=int, default=2)
    ap.add_argument("--pd-k", type=int, default=9)
    ap.add_argument("--pd-n", type=int, default=15)
    ap.add_argument("--pd-pred-threshold", type=float, default=0.5, help="PDNet prediction threshold")
    ap.add_argument("--pd-pred-refractory", type=float, default=0.0)
    ap.add_argument("--pd-event-refractory", type=float, default=30.0, help="PDNet detection event merge/refractory seconds")
    ap.add_argument("--event-gap", type=float, default=2.0)
    ap.add_argument("--det-decision", default="argmax_ictal")
    ap.add_argument("--det-prob-threshold", type=float, default=0.5)
    ap.add_argument("--sop-ref-threshold", type=float, default=0.5)
    ap.add_argument("--fallback-sop-sec", type=float, default=1800.0)
    ap.add_argument("--threshold-grid", default="0.2,0.3,0.4,0.5,0.6,0.7,0.8")
    ap.add_argument("--calib-target-far", type=float, default=0.1)
    # Heterogeneous two-stage / gate parameters
    ap.add_argument("--gate-sec", type=float, default=3900.0)
    ap.add_argument("--gate-min", type=float, default=600.0)
    ap.add_argument("--gate-max", type=float, default=3900.0)
    ap.add_argument("--unc-weight", type=float, default=2.0)
    ap.add_argument("--system-refractory-sec", type=float, default=30.0)
    ap.add_argument("--c-grid", default="0.15,0.25,0.30,0.40")
    ap.add_argument("--bundle-c", type=float, default=0.15)
    ap.add_argument("--quick-random-rep", type=int, default=1000)
    ap.add_argument("--quick-tag-substr", default="pdnet_det_clean_unseen,pdnet_pred_event_dedup_fixed,repnet_strict_v2_repnet_causal_mmcd_seg_reset,repnet_strict_v2_repnet_saved_mmcd,hetero_saved_mmcd_fixed_gate_policyA_immediate,hetero_saved_mmcd_fixed_gate_policyB_confirmed")
    ap.add_argument("--random-seed", type=int, default=20261229)
    ap.add_argument("--self-test", action="store_true")
    return ap


def run_all(args):
    import re
    sim_root = Path(args.sim_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    bundles_dict = {}
    errors = []
    pd_res = analyze_pdnet(args, sim_root, bundles_dict, errors)
    rep_specs = [
        ("orig_repnet", sim_root / "repnet_patient_runs"),
        ("strict_v2_repnet", Path(args.het_repnet_root) if args.het_repnet_root else (sim_root / "repnet_patient_runs_strict_v2")),
    ]
    for extra_dir in sorted(sim_root.glob("repnet_patient_runs_w*")) + sorted(sim_root.glob("repnet_patient_runs_strict_w*")):
        if extra_dir.is_dir():
            rep_specs.append((extra_dir.name, extra_dir))
    if args.extra_repnet_roots:
        for item in args.extra_repnet_roots.split(","):
            if "=" in item:
                lb, rp = item.split("=", 1)
                rep_specs.append((lb.strip(), Path(rp.strip())))
    seen_r = set()
    rep_res = {}
    for lb, rp in rep_specs:
        key = str(rp.resolve()) if Path(rp).exists() else str(rp)
        if key in seen_r:
            continue
        seen_r.add(key)
        rep_res[lb] = analyze_repnet_run(rp, re.sub(r"[^A-Za-z0-9_.-]", "_", lb), sim_root, args, bundles_dict, errors)

    het_res = analyze_hetero(args, sim_root, bundles_dict, errors)

    # Save compact standardized bundles for time-shift random baseline
    bdir = out_dir / "bundles"
    bdir.mkdir(parents=True, exist_ok=True)
    tag_map = {}
    saved_bundle_files = []
    for tag in sorted(bundles_dict.keys()):
        segs = bundles_dict[tag]
        if not segs:
            continue
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", tag)
        # Ensure uniqueness if sanitization collided
        base_safe, cnt = safe, 1
        while safe in tag_map:
            cnt += 1
            safe = f"{base_safe}_{cnt}"
        save_bundle(bdir, safe, segs)
        tag_map[safe] = tag
        saved_bundle_files.extend([bdir / f"{safe}.json", bdir / f"{safe}.npz"])

    # Quick time-shift random baseline on all exported bundles (fold shift scope)
    rand_results = []
    quick_subs = [x.strip() for x in args.quick_tag_substr.split(",") if x.strip()]
    for safe, orig_tag in sorted(tag_map.items()):
        if quick_subs and not any(sub in orig_tag for sub in quick_subs):
            continue
        _, segs = load_bundle(bdir / f"{safe}.json")
        ttype = segs[0][0]["task_type"]
        rr, _, _ = run_randomization(segs, ttype, n_rep=args.quick_random_rep, seed=args.random_seed, shift_scope="fold")
        rand_results.append({
            "bundle": orig_tag, "task_type": ttype, "segments": rr["n_segments"],
            "folds_targets": rr["n_targets"], "observed_hits": rr["observed_success"],
            "observed_sensitivity": rr["observed_sensitivity"], "null_expected_hits": rr["null_expected_success"],
            "p_upper_better_than_random": rr["p_upper_one_sided_better_than_random"],
            "p_display_upper": rr["p_display_upper"], "p_min_resolution": rr["p_min_resolution_plus_one"],
            "p_lower_worse_than_random": rr["p_lower_one_sided_worse_than_random"],
            "observed_far_per_h": rr["observed_far_per_hour"], "null_mean_far_per_h": rr["null_mean_far_per_hour"],
            "matched_far_replicates": rr["matched_far_replicates_count"], "p_matched_far_upper": rr["p_upper_matched_far_subset"],
        })

    # Flatten CSV tables
    rep_csv_rows = []
    for lb, rr in rep_res.items():
        pcm = rr.get("paper_convention_metrics", {})
        for subset_name in ("all_used_patients", "excluding_chb08_sensitivity"):
            for mode, m in pcm.get(subset_name, {}).items():
                rep_csv_rows.append({"run_label": lb, "subset": subset_name, "mode": mode, **m})
    write_csv(out_dir / "repnet_paper_metrics.csv",
              list(rep_csv_rows[0].keys()) if rep_csv_rows else ["run_label"], rep_csv_rows)

    het_csv_rows = []
    for row in het_res.get("clean_causal_user_alert_policies", []):
        a, b, c = row["policyA_immediate_predictor_alert_to_user"], row["policyB_causal_gate_confirmed_user_alert"], row["policyC_combined_with_continuous_fallback"]
        het_csv_rows.append({
            "mode": row["mode"], "gating": row["gating"],
            "A_immediate_sn_micro": a.get("sn_micro"), "A_far": a.get("far_pooled_over_matched_false_hours"), "A_fa_hours": a.get("fa_hours"),
            "B_confirmed_sn_micro": b.get("sn_micro"), "B_sn_patient_macro": b.get("sn_patient_macro"),
            "B_far": b.get("far_pooled_over_matched_false_hours"), "B_fa": b.get("fa"), "B_fa_hours": b.get("fa_hours"),
            "B_fixed_preictal_hit_rate": row.get("fixed_preictal_minus35_to_minus5_window_hit_rate_policyB"),
            "B_mean_u_minus_onset_sec": b.get("mean_first_user_alert_minus_onset_sec_over_alert_folds"),
            "C_with_fallback_combined_sn_micro": c.get("sn_micro"), "C_overall_far": c.get("far_pooled_over_matched_false_hours"),
            "rescue_increment_pp": row.get("rescue_increment_pct_points_of_all_folds"),
            "conditional_rescue_rate": row.get("conditional_rescue_rate_of_early_misses"),
            "detector_active_fraction_common_domain": row.get("detector_active_fraction_on_common_domain_mean"),
        })
    write_csv(out_dir / "hetero_policies.csv", list(het_csv_rows[0].keys()) if het_csv_rows else ["mode"], het_csv_rows)
    write_csv(out_dir / "random_quick_summary.csv", list(rand_results[0].keys()) if rand_results else ["bundle"], rand_results)

    summary = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "sim_root": str(sim_root), "out_dir": str(out_dir),
        "alignment_and_input_errors": errors,
        "pdnet_P0_2_and_dedup": pd_res,
        "repnet_P0_8_by_run": rep_res,
        "hetero_P0_3_and_rename": het_res,
        "time_shift_random_baseline_quick": rand_results,
        "data_locations_on_this_server": {
            "PDNet fold probabilities and labels": str(sim_root / "pdnet_runs" / "pdnet_<patient>_sz<两位fold序号>_probs.npz (例如 pdnet_chb01_sz00_probs.npz)"),
            "PDNet fold JSON (onset/end/sop/far/auc)": str(sim_root / "pdnet_runs" / "patient_<patient>.json"),
            "PDNet legacy detection summary": str(sim_root / "pdnet_detection_far.json"),
            "PDNet cache meta.json (文件 offset/duration/局部发作列表)": str(sim_root / "pdnet" / "<patient>" / "meta.json"),
            "RepNet strict_v2 probabilities (含 base/mcd/mmcd/times/labels)": str(sim_root / "repnet_patient_runs_strict_v2" / "patient_<patient>_sz<两位fold序号>_probs.npz"),
            "RepNet strict_v2 fold JSON": str(sim_root / "repnet_patient_runs_strict_v2" / "patient_<patient>.json"),
            "RepNet strict_v2 固化 sweep JSON": str(sim_root / "repnet_patient_runs_strict_v2" / "repnet_threshold_0.10.json"),
            "Hetero strict stored outputs (若存在)": "two_stage_results_strict.json / two_stage_fallback_strict.json / two_stage_confidence_strict_*.json（脚本会自动检测同目录文件并在清单中记录是否存在）",
            "Ablation sibling dir (打包脚本原先会漏掉)": str(Path.home() / "simulation" / "epilepsy_repro_full_ablation"),
        },
    }
    atomic_write_json(out_dir / "offline_review_summary.json", summary)

    md = [
        "# 离线只读重算与随机基线审查摘要（P0-2 / P0-3 / P0-6 / P0-8）", "",
        f"- 对齐/输入错误数：**{len(errors)}**（0 表示没有因为时间或标签对不上而跳过的 fold）",
        f"- 导出的时间平移随机基线 bundle 数：{len(tag_map)}；每个 bundle 快速检验重复次数：{args.quick_random_rep}。",
        "- 随机基线方法：每段内对模型实际后处理报警流做循环时间平移，保留报警次数与相对间隔，在完全固定的目标窗与 false 小时分母上评分（替代旧的泊松公式）。", "",
        "## 1. 旧汇总复现校验（证明读取和旧公式正确）", "",
        f"- PDNet 与 `pdnet_detection_far.json` 对齐校验：{pd_res.get('verification_against_stored', {})}",
        f"- 异构旧 two-stage 与 stored JSON 校验：{het_res.get('stored_json_verification', [])}", "",
        "## 2. PDNet detection 逐项修正桥接", "",
        "```json", json.dumps(pd_res.get("detection_bridge", {}), ensure_ascii=False, indent=2, default=str), "```", "",
        "## 3. PDNet prediction 事件去重桥接（同一 label0 分母/SOP，只改持续段合并）", "",
        f"- 旧重复窗计数平均 FAR：{_fmt(pd_res.get('prediction_mean_legacy_far'))}/h",
        f"- 仅做持续报警段去重后的平均 FAR：{_fmt(pd_res.get('prediction_mean_far_after_event_dedup_same_label0_domain'))}/h", "",
        "## 4. RepNet 按论文口径（Sn微平均、FPR按小时pooled、AUC病人宏平均）", "",
    ]
    for r in rep_csv_rows:
        if r["mode"] in ("saved_mmcd", "causal_mmcd_seg_reset", "block_mmcd_seg_reset"):
            md.append(f"- {r['run_label']} | {r['subset']} | {r['mode']}: Sn_micro={_fmt(r['sn_micro_paper_convention'])}, "
                      f"FPR_paper_pooled={_fmt(r['fpr_pooled_paper_convention_per_h'])}/h, FPR_macro参考={_fmt(r['fpr_patient_macro_reference_per_h'])}/h, "
                      f"AUC_macro={_fmt(r['auc_patient_macro_paper_convention'])} (folds={r['folds']}, FA={r['total_assigned_false_events']}, H={_fmt(r['assigned_interictal_hours'])})")
    md += ["", "## 5. 异构“预测+检测”（仿 PDNet two-stage）修正后因果用户报警策略（摘要行）", ""]
    for r in het_csv_rows[:16]:
        md.append(f"- {r['mode']} {r['gating']}: PolicyA即时Sn={_fmt(r['A_immediate_sn_micro'])}/FAR={_fmt(r['A_far'])}/h；"
                  f"PolicyB确认后报警Sn={_fmt(r['B_confirmed_sn_micro'])}、首次用户报警相对onset均值={_fmt(r['B_mean_u_minus_onset_sec'])}s、FAR={_fmt(r['B_far'])}/h；"
                  f"PolicyC含连续fallback combined Sn={_fmt(r['C_with_fallback_combined_sn_micro'])}、总FAR={_fmt(r['C_overall_far'])}/h、"
                  f"detector common-domain active={_fmt(r['detector_active_fraction_common_domain'])}")
    atomic_write_text(out_dir / "offline_review_summary.md", "\n".join(md) + "\n")

    zip_path = out_dir / "offline_metrics_review.zip"
    make_zip(zip_path,
             [out_dir / "offline_review_summary.json", out_dir / "offline_review_summary.md",
              out_dir / "repnet_paper_metrics.csv", out_dir / "hetero_policies.csv",
              out_dir / "random_quick_summary.csv"] + saved_bundle_files)
    publish_review(zip_path)
    zip_mb = zip_path.stat().st_size / (1024 ** 2)
    print(f"[offline review done] errors={len(errors)} bundles={len(tag_map)} zip={zip_path} ({zip_mb:.2f} MB)", flush=True)
    return summary


def main():
    args = build_parser().parse_args()
    if args.self_test:
        from fix_common_20261229 import isolated_review_env
        with isolated_review_env():
            self_test()
        return
    run_all(args)




def _fixture_make_legacy_sim(sim):
    import numpy as np
    from fix_common_20261229 import atomic_save_npy
    rng = np.random.default_rng(2026)
    patients = ["chb01", "chb02"]
    for p in patients:
        files = []
        for fi in range(5):
            dur = 28800.0
            sz = [(18000.0, 18120.0)] if fi in (0, 2, 4) else []
            files.append({"file": f"{p}_{fi:02d}.edf", "offset": fi * dur, "duration": dur, "seizures": sz})
        for paper in ("pdnet", "repnet"):
            pdir = sim / paper / p
            pdir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(pdir / "meta.json", {"paper": paper, "fs": 256, "scale": 10.0, "files": files})

        # PDNet cache reconstruction and synthetic NPZ/JSON
        rec_pd = reconstruct_legacy_windows(sim / "pdnet" / p / "meta.json", "pdnet", 1800.0)
        assert len(rec_pd["seizures"]) == 3 and rec_pd["raw_count"] == 3
        N = len(rec_pd["t_end"])
        t = rec_pd["t_end"]
        pd_folds = []
        for k, (onset, end) in enumerate(rec_pd["seizures"]):
            det = np.zeros((N, 11), dtype=np.float32)
            det[:, 0] = 0.9
            ict_t = (rec_pd["gstart"] >= onset) & (rec_pd["gend"] <= end)
            det[ict_t] = 0.01
            det[ict_t, 5] = 0.99
            f1_rows = np.flatnonzero(rec_pd["file_id"] == 1)
            s0 = int(f1_rows[10 + 40 * k])
            det[s0:s0 + 40] = 0.01
            det[s0:s0 + 40, 5] = 0.99

            pred = rng.uniform(0.01, 0.2, N).astype(np.float32)
            pre_t = (rec_pd["gstart"] >= onset - 1200.0) & (rec_pd["gend"] <= onset - 300.0)
            pred[pre_t] = 0.85
            f3_rows = np.flatnonzero(rec_pd["file_id"] == 3)
            s3 = int(f3_rows[20 + 30 * k])
            pred[s3:s3 + 50] = 0.95  # sustained false plateau: repeated-window count inflates FA

            from fix_common_20261229 import atomic_save_npz
            atomic_save_npz(sim / "pdnet_runs" / f"pdnet_{p}_sz{k:02d}_probs.npz",
                            pred=pred, det=det, times=t, auc_labels=rec_pd["auc_label"], is_ictal=rec_pd["is_ictal"])
            al = t[kofn_condition_from_probs(pred, 0.5, 15, 9)].tolist()
            s0_l = onset - 900.0
            fa_l = 0
            for tt in al:
                if s0_l <= tt < onset:
                    continue
                pos_i = int(np.argmin(np.abs(t - tt)))
                if rec_pd["auc_label"][pos_i] == 0:
                    fa_l += 1
            ih_l = float(np.sum(rec_pd["auc_label"] == 0)) * 2.0 / 3600.0
            pd_folds.append({"heldout": k, "onset": onset, "end": end, "sop": 900.0,
                             "far": (fa_l / ih_l if ih_l > 0 else 0.0), "predicted": bool(al)})
        atomic_write_json(sim / "pdnet_runs" / f"patient_{p}.json", {"patient": p, "folds": pd_folds})

    # Stored PDNet legacy detection summary for verification
    leg_rows = []
    for p in patients:
        pdata = json.loads((sim / "pdnet_runs" / f"patient_{p}.json").read_text(encoding="utf-8"))
        for f in pdata["folds"]:
            k = int(f["heldout"])
            z = np.load(sim / "pdnet_runs" / f"pdnet_{p}_sz{k:02d}_probs.npz")
            leg_rows.append(legacy_pdnet_det_fold(z["times"], z["det"], z["is_ictal"], float(f["onset"]), float(f["end"]), 2.0, 30.0))
    atomic_write_json(sim / "pdnet_detection_far.json", {"overall": _legacy_det_overall(leg_rows), "patients": []})

    # RepNet original and strict_v2 roots
    for dirname, is_strict in [("repnet_patient_runs", False), ("repnet_patient_runs_strict_v2", True)]:
        rdir = sim / dirname
        rdir.mkdir(parents=True, exist_ok=True)
        pat_fprs, pat_hits, pat_n, all_p_fpr = [], [], [], []
        for p in patients:
            rec_rp = reconstruct_legacy_windows(sim / "repnet" / p / "meta.json", "repnet", 1800.0)
            seizures = rec_rp["seizures"]
            N = len(rec_rp["t_end"])
            folds_j, fprs_p, hits_p = [], [], 0
            for k, (onset, end) in enumerate(seizures):
                flab = fold_interictal_labels_repnet(rec_rp, onset)
                sel = np.ones(N, dtype=bool) if not is_strict else ((np.arange(N) % 2 == 0) | (flab == 1))
                tt, lab = rec_rp["t_end"][sel], flab[sel]
                base = rng.uniform(0.01, 0.2, len(tt))
                base[lab == 1] = 0.75
                mmcd = base.copy()
                for i in range(0, len(base) - 1, 2):
                    mmcd[i:i + 2] = base[i:i + 2].mean()
                mcd = np.clip(base + rng.normal(0, 0.01, len(base)), 0.0, 1.0)
                from fix_common_20261229 import atomic_save_npz
                atomic_save_npz(rdir / f"patient_{p}_sz{k:02d}_probs.npz", times=tt, labels=lab, base=base, mcd=mcd, mmcd=mmcd)
                al = legacy_repnet_alarms(tt, mmcd, 0.1, 8, 10)
                tmap = dict(zip(tt.tolist(), lab.tolist()))
                p0, p1 = onset - 2100.0, onset - 300.0
                success = any(p0 <= a < p1 for a in al)
                fa = sum(1 for a in al if not (p0 <= a < p1) and tmap.get(a, -1) == 0)
                ih = float(np.sum(lab == 0)) * 15.0 / 3600.0
                fpr_f = fa / ih if ih > 0 else 0.0
                fprs_p.append(fpr_f)
                hits_p += int(success)
                folds_j.append({"heldout": k, "seizure_start": onset, "seizure_end": end,
                                "modes": {"mmcd": {"fpr": fpr_f, "success": success, "auc": 0.8}}})
            atomic_write_json(rdir / f"patient_{p}.json", {"patient": p, "folds": folds_j})
            all_p_fpr.append(float(np.mean(fprs_p)))
            pat_hits.append(hits_p)
            pat_n.append(len(fprs_p))
        atomic_write_json(rdir / "repnet_threshold_0.10.json",
                          {"overall": {"fpr_mean": float(np.mean(all_p_fpr)), "sensitivity": sum(pat_hits) / sum(pat_n)}})

    # Stored strict hetero summary for legacy verification
    p_args = build_parser().parse_args(["--sim-root", str(sim)])
    leg_h = _legacy_hetero_summary(p_args, sim / "repnet_patient_runs_strict_v2", sim / "pdnet_runs", [])
    atomic_write_json(sim / "two_stage_results_strict.json", {
        "folds": leg_h["folds"], "two_stage_sn": leg_h["two_stage_sn"], "two_stage_fpr": leg_h["two_stage_fpr"],
    })
    # Verify vectorized legacy_repnet_alarms equals literal original loop
    rr_p = np.random.default_rng(77).uniform(0, 1, 500)
    rr_t = np.arange(500, dtype=float) * 15.0 + 15.0
    got_a = legacy_repnet_alarms(rr_t, rr_p, 0.5, 4, 5, 1800.0)
    q_ref, ref_a, last_ref = [], [], -1e18
    for tt, pp in zip(rr_t.tolist(), rr_p.tolist()):
        q_ref.append(bool(pp >= 0.5))
        if len(q_ref) > 5:
            q_ref.pop(0)
        if len(q_ref) == 5 and sum(q_ref) >= 4 and tt - last_ref >= 1800.0:
            ref_a.append(float(tt))
            last_ref = float(tt)
    assert got_a == ref_a
    # Unit check on accounting identity with synthetic points
    acc = domain_alert_accounting([10, 20, 50, 150, 180], [(0, 100), (120, 200)], [(15, 25)], [(140, 160)])
    assert acc["target_window_alerts"] + acc["false_alerts"] + acc["other_protected_alerts"] == acc["total_domain_alerts"]


def self_test():
    import tempfile, subprocess, sys, shutil
    from fix_common_20261229 import isolated_review_env
    td = Path(tempfile.mkdtemp(prefix="offline_metrics_selftest_"))
    try:
        with isolated_review_env() as rdir:
            sim = td / "sim"
            _fixture_make_legacy_sim(sim)
            args = build_parser().parse_args([
                "--sim-root", str(sim), "--out", str(td / "out"),
                "--quick-random-rep", "60", "--threshold-grid", "0.3,0.5,0.7",
            ])
            summary = run_all(args)
            errs = summary["alignment_and_input_errors"]
            assert errs == [], f"unexpected alignment/input errors: {errs[:5]}"
            assert summary["pdnet_P0_2_and_dedup"]["verification_against_stored"]["matches_stored"] is True
            for lb, rr in summary["repnet_P0_8_by_run"].items():
                if rr.get("exists"):
                    assert rr.get("legacy_sweep_repro_matches_stored") is True, (lb, rr.get("legacy_sweep_repro_fpr_mean_over_patients"), rr.get("stored_sweep_overall"))
            hv = summary["hetero_P0_3_and_rename"]["stored_json_verification"]
            assert hv and all(x.get("matches") is True for x in hv if "matches" in x), hv

            p_far_old = summary["pdnet_P0_2_and_dedup"]["prediction_mean_legacy_far"]
            p_far_dedup = summary["pdnet_P0_2_and_dedup"]["prediction_mean_far_after_event_dedup_same_label0_domain"]
            assert math.isfinite(p_far_old) and math.isfinite(p_far_dedup) and p_far_dedup < p_far_old, (p_far_old, p_far_dedup)
            assert summary["time_shift_random_baseline_quick"], "no quick random baseline results"
            for r in summary["time_shift_random_baseline_quick"]:
                assert 0.0 < r["p_upper_better_than_random"] <= 1.0

            # Hetero policies: matched false hours equality encoded & checked; ensure rows exist
            pol_rows = summary["hetero_P0_3_and_rename"]["clean_causal_user_alert_policies"]
            assert len(pol_rows) > 0

            out_dir = td / "out"
            z = out_dir / "offline_metrics_review.zip"
            assert z.exists() and z.stat().st_size < 40 * 1024 * 1024
            assert (Path(rdir) / "offline_metrics_review.zip").exists()

            # Verify standalone random baseline CLI consumes exported bundles directory directly
            script6 = Path(__file__).resolve().parent / "fix_random_baseline_20261229.py"
            rand_out = td / "rand_cli"
            cp = subprocess.run([sys.executable, "-B", str(script6), "--input-dir", str(out_dir / "bundles"),
                                 "--n-rep", "30", "--out", str(rand_out)], capture_output=True, text=True)
            assert cp.returncode == 0, cp.stdout[-2000:] + cp.stderr[-2000:]
            assert (rand_out / "random_baseline_summary.json").exists()
    finally:
        shutil.rmtree(td, ignore_errors=True)
    print("OFFLINE METRICS SELF-TEST PASSED")


if __name__ == "__main__":
    main()
