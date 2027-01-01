#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""只读探针：为方案 A 早期异构 JSON 找回能产生全部逐折指标的第一级 RepNet 报警参数。

纯 numpy + stdlib（不导入 torch / 不导入锁定模块），只读服务器 npz 与已发布 JSON，
不写任何结果目录（仅写 ~/schemeA_probe_result.json 并打印到 stdout）。

口径来源（本地 bundle 源码逐行核对）：
  - sweep_repnet.alarms(times, probs, thr, k, n, refractory=1800.0)
  - two_stage_eval.py（fixed）：mode/thr/k/n 默认 mmcd/0.1/8/10，SOP 用 JSON folds_detail.sop（固定目标窗）
  - two_stage_fallback.py（fb）：Stage-1 固定 mmcd；det_fb 含 gate_pred_threshold；group_events(2.0, 30.0)
  - two_stage_adaptive.py（conf）：unc = 0.5*(|base-mcd|+|mcd-mmcd|)，conf = clip(p_mode*(1-uw*unc),0,1)
逐折强对账字段（存在即核对）：命中/误报计数外，还核对 two_stage_latency、early_latency、alarms、
triggered、detector_seconds、test_seconds、rescue_prediction、rescue_detection 等时间戳/区间级量，
并对全部通过参数按实际报警位置 w_al 分组统计 distinct alarm streams 数。
"""
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

OUT_JSON = Path.home() / "schemeA_probe_result.json"


def kofn_vec(times, probs, thr, k, n, refr):
    t = np.asarray(times, dtype=np.float64)
    b = (np.asarray(probs, dtype=np.float64) >= float(thr)).astype(np.int64)
    L = len(b)
    k, n = int(k), int(n)
    if L < n or n <= 0:
        return np.empty(0, dtype=np.float64)
    cs = np.concatenate(([0], np.cumsum(b)))
    cond = np.zeros(L, dtype=bool)
    cond[n - 1:] = (cs[n:] - cs[:-n]) >= k
    idx_c = np.flatnonzero(cond)
    if len(idx_c) == 0:
        return np.empty(0, dtype=np.float64)
    if float(refr) <= 0.0:
        return t[idx_c].astype(np.float64)
    t_c = t[idx_c]
    out_idx = []
    pos = 0
    n_c = len(t_c)
    refr = float(refr)
    while pos < n_c:
        out_idx.append(int(idx_c[pos]))
        nxt = int(np.searchsorted(t_c, t_c[pos] + refr, side="left"))
        pos = nxt if nxt > pos else pos + 1
    return t[np.array(out_idx, dtype=np.int64)].astype(np.float64)


def lit_kofn(times, probs, thr, k, n, refr):
    q, out, last = [], [], -1e18
    for t, p in zip(times.tolist(), probs.tolist()):
        q.append(bool(p >= thr))
        if len(q) > n:
            q.pop(0)
        if len(q) == n and sum(1 for b in q if b) >= k and (t - last >= refr):
            out.append(float(t))
            last = float(t)
    return out


def self_check_vec():
    rng = np.random.default_rng(7)
    for _ in range(120):
        L = int(rng.integers(5, 400))
        times = 1000.0 + np.cumsum(rng.choice([3.0, 15.0, 15.0, 17.0, 22.0], size=L))
        probs = rng.uniform(0.0, 1.0, size=L)
        for thr in (0.05, 0.135, 0.5, 0.9):
            for (k, n) in ((3, 5), (8, 10), (9, 15)):
                for refr in (0.0, 1.0, 45.0, 1800.0):
                    a = kofn_vec(times, probs, thr, k, n, refr).tolist()
                    b = lit_kofn(times, probs, thr, k, n, refr)
                    assert len(a) == len(b) and all(abs(x - y) < 1e-6 for x, y in zip(a, b)), ("kofn_vec mismatch", thr, k, n, refr)


def group_events_lit(times, pos, event_gap, refractory):
    raw, cur = [], []
    for t, p in zip(times.tolist(), pos.tolist()):
        if not p:
            continue
        t = float(t)
        if cur and t - cur[-1] <= event_gap:
            cur.append(t)
        else:
            if cur:
                raw.append((cur[0], cur[-1]))
            cur = [t]
    if cur:
        raw.append((cur[0], cur[-1]))
    merged = []
    for start, end in raw:
        if merged and start - merged[-1][1] < refractory:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def merge_seconds(intervals):
    if not intervals:
        return 0.0
    intervals = sorted(intervals)
    merged = [list(intervals[0])]
    for lo, hi in intervals[1:]:
        if lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
        else:
            merged.append([lo, hi])
    return float(sum(hi - lo for lo, hi in merged))


def count_cl(arr, lo_arr, hi_arr):
    # Count sorted 1D array arr elements inside closed [lo, hi] for each (lo, hi) pair
    if len(arr) == 0:
        return np.zeros(np.shape(lo_arr), dtype=np.int64)
    return np.searchsorted(arr, hi_arr, side="right") - np.searchsorted(arr, lo_arr, side="left")


def same_float(a, b, tol=1e-4):
    a, b = float(a), float(b)
    an, bn = math.isnan(a), math.isnan(b)
    if an or bn:
        return an and bn
    return abs(a - b) <= tol


def find_json(base, name):
    p = Path(base) / name
    if p.is_file():
        return p
    c = sorted(Path(base).rglob(name))
    assert c, f"missing {name} under {base}"
    return c[0]


def load_file_data(base_dir, j):
    common = list(j["common_patients"])
    dmap = {}
    keys_by_p = {}
    for pr in j["patients"]:
        p = pr["patient"]
        fds = pr["folds_detail"]
        assert len(fds) == int(pr["folds"]), ("patient folds length mismatch", p)
        keys_by_p[p] = sorted(int(d["heldout"]) for d in fds)
        for d in fds:
            dmap[(p, int(d["heldout"]))] = d
    assert set(keys_by_p.keys()) == set(common) or set(keys_by_p.keys()).issubset(set(common))
    assert len(dmap) == int(j["folds"]), ("total folds mismatch vs JSON", len(dmap), j["folds"])

    rep_sub = Path(j["repnet_root"]).name if j.get("repnet_root") else None
    pd_sub = Path(j.get("pdnet_root", str(Path(base_dir) / "pdnet_runs"))).name
    assert rep_sub is not None, "JSON missing repnet_root"

    rep_root = Path(base_dir) / rep_sub
    pd_root = Path(base_dir) / pd_sub
    rep_meta = {}
    for p in common:
        pf = rep_root / f"patient_{p}.json"
        assert pf.is_file(), f"missing rep patient json {pf}"
        meta = json.loads(pf.read_text(encoding="utf-8"))
        rep_meta[p] = {int(f["heldout"]): f for f in meta["folds"]}

    rep_map, pd_map = {}, {}
    for p in common:
        rep_map[p], pd_map[p] = {}, {}
        for k in keys_by_p[p]:
            npz_r = rep_root / f"patient_{p}_sz{k:02d}_probs.npz"
            with np.load(npz_r) as z:
                rt = np.asarray(z["times"], dtype=np.float64)
                rl = np.asarray(z["labels"], dtype=np.int64)
                modes = {mk: np.asarray(z[mk], dtype=np.float64) for mk in ("base", "mcd", "mmcd") if mk in z.files}
            assert len(rt) == len(rl) and np.all(np.diff(rt) > 0), ("rep times invalid", p, k)
            rf = rep_meta[p][k]
            onset, end = float(rf["seizure_start"]), float(rf["seizure_end"])
            fd = dmap[(p, k)]
            if "onset" in fd:
                assert abs(onset - float(fd["onset"])) < 1e-6, ("onset mismatch rep json vs result json", p, k)
            if "end" in fd:
                assert abs(end - float(fd["end"])) < 1e-6, ("end mismatch rep json vs result json", p, k)
            rep_map[p][k] = {"times": rt, "labels": rl, "modes": modes, "onset": onset, "end": end, "L": len(rt)}

            npz_p = pd_root / f"pdnet_{p}_sz{k:02d}_probs.npz"
            with np.load(npz_p) as z:
                dt = np.asarray(z["times"], dtype=np.float64)
                det = np.asarray(z["det"])
                is_ictal = np.asarray(z["is_ictal"], dtype=bool)
            assert np.all(np.diff(dt) > 0), ("pd times invalid", p, k)
            cls = det.argmax(axis=1)
            dpos = (cls >= 4) & (cls <= 6)
            dprob = det[:, 4:7].max(axis=1).astype(np.float64)
            pd_map[p][k] = {
                "times": dt, "dpos": dpos, "dpos_ts": dt[dpos], "dprob": dprob,
                "is_ictal": is_ictal, "ictal_ts": dt[is_ictal],
            }
    return common, keys_by_p, dmap, rep_map, pd_map


def pk_lists(common, keys_by_p):
    first_p = common[0]
    pk_first = [(first_p, k) for k in keys_by_p[first_p]]
    pk_all = [(p, k) for p in common for k in keys_by_p[p]]
    return pk_first, pk_all


def stage1_candidates(kind, fine=False):
    if not fine:
        thrs = sorted({0.1, 0.05, 0.08, 0.12, 0.15, 0.2, 0.25, 0.3} | {round(0.01 * i, 4) for i in range(1, 61)})
        kns = [(8, 10), (9, 15)]
        refrs = [1800.0, 0.0]
        modes = ["mmcd"] if kind == "fb" else ["mmcd", "mcd", "base"]
    else:
        thrs = sorted({round(0.005 * i, 4) for i in range(1, 200)} | {0.1, 0.08, 0.12, 0.15, 0.2, 0.25, 0.3, 0.5})
        kns = [(8, 10), (9, 15), (7, 10), (6, 10)]
        refrs = [1800.0, 0.0, 3600.0, 900.0, 600.0, 300.0]
        modes = ["mmcd", "mcd", "base"] if kind != "fb" else ["mmcd", "mcd", "base"]
    cands = [(m, float(t), int(k), int(n), float(r)) for (k, n) in kns for r in refrs for m in modes for t in thrs]
    cands.sort(key=lambda c: (0 if c[0] == "mmcd" else 1, 0 if (c[2], c[3]) == (8, 10) else 1,
                              0 if c[4] == 1800.0 else 1, abs(c[1] - 0.1)))
    return cands


def wal_fingerprint(wal_by_pk, pk_all):
    h = hashlib.sha256()
    for pk in pk_all:
        arr = np.asarray(wal_by_pk[pk], dtype=np.int64)
        h.update(np.array([len(arr)], dtype=np.int64).tobytes())
        h.update(arr.tobytes())
    return h.hexdigest()


def summarize_passing(passing_tuples, wal_by_cand, pk_all):
    groups = {}
    for idx, tup in enumerate(passing_tuples):
        fp = wal_fingerprint(wal_by_cand[idx], pk_all)
        groups.setdefault(fp, []).append(tup)
    n_groups = len(groups)
    out = {
        "found": bool(passing_tuples),
        "n_passing_all_folds": len(passing_tuples),
        "n_distinct_wal_streams": n_groups,
        "distinct_wal_group_sizes": sorted([len(v) for v in groups.values()], reverse=True)[:50],
        "passing_params": [dict(t) for t in passing_tuples[:5000]],
    }
    if passing_tuples:
        out["preferred"] = dict(passing_tuples[0])
        pref_fp = wal_fingerprint(wal_by_cand[0], pk_all)
        out["preferred_wal_group_size"] = len(groups[pref_fp])
    return out


def wal_from_al(rt, al):
    if len(al) == 0:
        return np.empty(0, dtype=np.int64)
    w = np.searchsorted(rt, al, side="left").astype(np.int64)
    assert np.all(w < len(rt)) and np.all(rt[w] == al), "kofn_vec alarm timestamp not on rt grid"
    return w


def probe_fixed_or_conf(j, dmap, rep_map, pd_map, keys_by_p, common, kind):
    gate_sec = float(j.get("gate_sec", 3900.0))
    pk_first, pk_all = pk_lists(common, keys_by_p)
    base_ctx = {}
    for pk in pk_all:
        p, k = pk
        st, pm, fd = rep_map[p][k], pd_map[p][k], dmap[pk]
        rt, rl = st["times"], st["labels"]
        onset, end = st["onset"], st["end"]
        sop = float(fd["sop"])
        dt = pm["times"]
        held_det = dt[(dt >= onset) & (dt <= end) & pm["dpos"]]
        dt_pos_ts = pm["dpos_ts"]
        ih = float(np.sum(rl == 0)) * 15.0 / 3600.0
        assert abs(ih - float(fd["interictal_hours"])) < 1e-6, ("interictal_hours tie-out failed", pk, ih, fd["interictal_hours"])
        s2_ok = bool(len(held_det) > 0)
        det_lat = float(held_det.min() - onset) if s2_ok else float("nan")
        assert s2_ok == bool(fd["stage2_success"]), ("stage2_success tie-out failed (PD npz / onset / end mismatch)", pk)
        assert same_float(det_lat, fd["det_latency"]), ("det_latency tie-out failed", pk, det_lat, fd["det_latency"])
        in_pre = (rt >= onset - sop) & (rt < onset)
        s1_false = (~in_pre) & (rl == 0)
        lo0 = np.maximum(rt, onset)
        base_ctx[pk] = {
            "rt": rt, "rl": rl, "onset": onset, "end": end, "sop": sop, "in_pre": in_pre,
            "s1_false": s1_false, "held_det": held_det, "dt_pos_ts": dt_pos_ts, "lo0": lo0,
            "fold_duration": float(len(dt) * 2.0), "dt_len": len(dt), "ih": ih, "fd": fd,
        }
        if "test_seconds" in fd and kind == "conf":
            assert abs(base_ctx[pk]["fold_duration"] - float(fd["test_seconds"])) < 1e-3, ("test_seconds tie-out failed", pk)

    mode_aux_cache = {}

    def get_aux(pk, mode):
        key = (pk, mode)
        if key in mode_aux_cache:
            return mode_aux_cache[key]
        c = base_ctx[pk]
        st = rep_map[pk[0]][pk[1]]["modes"]
        rt, onset, end, gate_sec_v = c["rt"], c["onset"], c["end"], gate_sec
        held_det = c["held_det"]
        if kind == "fixed":
            hi = np.minimum(rt + gate_sec_v, end)
            idx = np.searchsorted(held_det, c["lo0"], side="left")
            valid = np.zeros(len(rt), dtype=bool)
            if len(held_det):
                ic = np.minimum(idx, len(held_det) - 1)
                valid = (idx < len(held_det)) & (held_det[ic] <= hi)
            early_cand = c["in_pre"] & valid
            lat_win = np.where(early_cand, held_det[np.minimum(idx, max(0, len(held_det) - 1))] - onset if len(held_det) else np.nan, np.nan) if len(held_det) else np.full(len(rt), np.nan)
            acc_fa = c["s1_false"] & (count_cl(c["dt_pos_ts"], rt, rt + gate_sec_v) > 0)
            aux = (early_cand, lat_win, acc_fa, None, None)
        else:
            conf_thr, uw = float(j["confidence_threshold"]), float(j["unc_weight"])
            gmin, gmax = float(j["gate_min"]), float(j["gate_max"])
            unc = 0.5 * (np.abs(st["base"] - st["mcd"]) + np.abs(st["mcd"] - st["mmcd"]))
            conf = np.clip(st[mode] * np.maximum(0.0, 1.0 - uw * unc), 0.0, 1.0)
            act = conf >= conf_thr
            gate = np.minimum(gmax, np.maximum(gmin + (gmax - gmin) * (1.0 - conf), c["sop"] + 300.0))
            hi = np.minimum(rt + gate, end)
            idx = np.searchsorted(held_det, c["lo0"], side="left")
            valid = np.zeros(len(rt), dtype=bool)
            if len(held_det):
                ic = np.minimum(idx, len(held_det) - 1)
                valid = (idx < len(held_det)) & (held_det[ic] <= hi)
            two_win = c["in_pre"] & act & valid
            lat_win = (np.where(two_win, held_det[np.minimum(idx, max(0, len(held_det) - 1))] - onset, np.nan)
                       if len(held_det) else np.full(len(rt), np.nan))
            acc_fa = c["s1_false"] & act & (count_cl(c["dt_pos_ts"], rt, rt + gate) > 0)
            cap_end = np.minimum(rt + gate, c["fold_duration"])
            aux = (two_win, lat_win, acc_fa, act, (gate, cap_end))
        mode_aux_cache[key] = aux
        return aux

    def eval_one(pk, cand, need_expensive=False):
        mode, thr, k, n, refr = cand
        c = base_ctx[pk]
        st = rep_map[pk[0]][pk[1]]["modes"]
        al = kofn_vec(c["rt"], st[mode], thr, k, n, refr)
        w_al = wal_from_al(c["rt"], al)
        two_win, lat_win, acc_fa, act, extra = get_aux(pk, mode)
        nw = len(w_al)
        s1_h = int(c["in_pre"][w_al].any()) if nw else 0
        s1_f = int(c["s1_false"][w_al].sum()) if nw else 0
        t_h = int(two_win[w_al].any()) if nw else 0
        t_f = int(acc_fa[w_al].sum()) if nw else 0
        fd = c["fd"]
        ref4 = (int(fd["stage1_success"]), int(fd["stage1_false_alarms"]), int(fd["two_stage_success"]), int(fd["accepted_false_alarms"]))
        if (s1_h, s1_f, t_h, t_f) != ref4:
            return None
        lv = lat_win[w_al] if nw else np.empty(0, dtype=np.float64)
        lv = lv[~np.isnan(lv)]
        two_lat = float(lv.min()) if len(lv) else float("nan")
        if not same_float(two_lat, fd["two_stage_latency"]):
            return None
        if kind == "conf":
            trig = int(act[w_al].sum()) if nw else 0
            if trig != int(fd["triggered"]) or nw != int(fd["alarms"]):
                return None
            if need_expensive:
                gate, cap_end = extra
                det_ivs = [(float(c["rt"][w]), float(cap_end[w])) for w in w_al if bool(act[w])]
                det_sec = merge_seconds(det_ivs)
                if abs(det_sec - float(fd["detector_seconds"])) > 1e-3:
                    return None
        return w_al

    passing, wal_pass = [], []
    used_fine = False
    for fine in (False, True):
        used_fine = fine
        cands = stage1_candidates(kind, fine=fine)
        first_pass = []
        for cand in cands:
            ok = True
            for pk in pk_first:
                if eval_one(pk, cand, need_expensive=False) is None:
                    ok = False
                    break
            if ok:
                first_pass.append(cand)
        cand_wal = {}
        for cand in first_pass:
            w_map = {}
            ok = True
            for pk in pk_all:
                w = eval_one(pk, cand, need_expensive=True)
                if w is None:
                    ok = False
                    break
                w_map[pk] = w
            if ok:
                passing.append(({"mode": cand[0], "threshold": cand[1], "k": cand[2], "n": cand[3], "refractory": cand[4]}))
                wal_pass.append(w_map)
        if passing:
            break
    out = summarize_passing(passing, wal_pass, pk_all)
    out["used_fine_grid"] = used_fine
    return out


def probe_fb(j, dmap, rep_map, pd_map, keys_by_p, common):
    fb_mode = str(j["fallback"])
    gate_sec = 3900.0
    pk_first, pk_all = pk_lists(common, keys_by_p)
    rt_info = {}
    for pk in pk_all:
        p, k = pk
        st, pm, fd = rep_map[p][k], pd_map[p][k], dmap[pk]
        rt, rl = st["times"], st["labels"]
        rp = st["modes"]["mmcd"]
        dt = pm["times"]
        onset, end = st["onset"], st["end"]
        ih = float(np.sum(rl == 0)) * 15.0 / 3600.0
        assert abs(ih - float(fd["inter_hours"])) < 1e-6, ("fb inter_hours tie-out failed", pk)
        jj = np.searchsorted(rt, dt, side="right") - 1
        rep_at_det = np.where(jj >= 0, rp[np.clip(jj, 0, len(rp) - 1)], 0.0)
        rt_info[pk] = {
            "rt": rt, "rl": rl, "onset": onset, "end": end, "sop": float(fd["sop"]),
            "in_pre": (rt >= onset - float(fd["sop"])) & (rt < onset),
            "in_ict": (rt >= onset) & (rt <= end),
            "dt": dt, "dt_list": dt.tolist(), "dpos": pm["dpos"], "dprob": pm["dprob"],
            "dpos_ts": pm["dpos_ts"], "ictal_ts": pm["ictal_ts"], "is_ictal": pm["is_ictal"],
            "rep_at_det": rep_at_det, "ih": ih, "fd": fd,
        }

    dpt_cands = sorted({float(j.get("det_prob_threshold", 0.0)), 0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9})
    dmw_cands = sorted({int(j.get("det_min_windows", 1)), 1, 2, 3, 4})
    gpt_cands = sorted({float(j.get("gate_pred_threshold", 0.0)), 0.0})
    eg_refr = [(2.0, 30.0)]

    def fb_det_fields(pk, dp):
        dpt, dmw, gpt, egap, refr_ev = dp
        c = rt_info[pk]
        dt, dpos, dprob = c["dt"], c["dpos"], c["dprob"]
        if gpt > 0.0:
            pred_gate = c["rep_at_det"] >= gpt
        else:
            pred_gate = np.ones(len(dt), dtype=bool)
        det_fb = dpos & (dprob >= dpt) & pred_gate
        evs = group_events_lit(dt, det_fb, egap, refr_ev)
        if evs:
            arr = np.array(evs, dtype=np.float64)
            lo_a, hi_b = arr[:, 0], arr[:, 1]
            cnt_w = np.searchsorted(dt, hi_b, side="right") - np.searchsorted(dt, lo_a, side="left")
            keep = cnt_w >= int(dmw)
            fbevs = [(float(lo_a[i]), float(hi_b[i])) for i in np.flatnonzero(keep)]
            if len(fbevs):
                fa = np.array([a for a, _ in fbevs], dtype=np.float64)
                fb = np.array([b for _, b in fbevs], dtype=np.float64)
                ict_in = np.searchsorted(c["ictal_ts"], fb, side="right") - np.searchsorted(c["ictal_ts"], fa, side="left")
                fb_false = int(np.sum(ict_in == 0)) if fb_mode in ("detection", "both") else 0
            else:
                fb_false = 0
        else:
            fbevs = []
            fb_false = 0
        onset, end = c["onset"], c["end"]
        held_fb_ev = [(a, b) for a, b in fbevs if b >= onset and a <= end]
        det_resc = bool(held_fb_ev)
        held_det_raw = dt[(dt >= onset) & (dt <= end) & dpos]
        held_det_fb = dt[(dt >= onset) & (dt <= end) & det_fb]
        rt = c["rt"]
        efa_win = (~c["in_pre"]) & (c["rl"] == 0) & (count_cl(c["dpos_ts"], rt, rt + gate_sec) > 0)
        # early_win and early latency per window index i (independent of dp, but keep here for simplicity cached separately)
        return {
            "det_resc": det_resc, "fb_false": fb_false,
            "held_det_fb": held_det_fb, "det_fb": det_fb,
            "efa_win": efa_win,
        }

    good_dp = []
    for egap, refr_ev in eg_refr:
        for dpt in dpt_cands:
            for dmw in dmw_cands:
                for gpt in gpt_cands:
                    dp = (float(dpt), int(dmw), float(gpt), float(egap), float(refr_ev))
                    ok = True
                    for pk in pk_all:
                        f = fb_det_fields(pk, dp)
                        if f["fb_false"] != int(dmap[pk]["fallback_false"]):
                            ok = False
                            break
                    if ok:
                        good_dp.append(dp)

    if not good_dp:
        gpt_cands2 = sorted({0.0, 0.05, 0.1, 0.2, 0.3, float(j.get("gate_pred_threshold", 0.0))})
        eg_refr2 = [(2.0, 30.0), (2.0, 0.0), (4.0, 30.0), (10.0, 30.0), (2.0, 60.0)]
        for egap, refr_ev in eg_refr2:
            for dpt in sorted(set(dpt_cands) | {0.02, 0.04, 0.05, 0.1, 0.15, 0.2, 0.4}):
                for dmw in sorted(set(dmw_cands) | {5, 6, 8, 10}):
                    for gpt in gpt_cands2:
                        dp = (float(dpt), int(dmw), float(gpt), float(egap), float(refr_ev))
                        ok = True
                        for pk in pk_all:
                            if fb_det_fields(pk, dp)["fb_false"] != int(dmap[pk]["fallback_false"]):
                                ok = False
                                break
                        if ok:
                            good_dp.append(dp)

    json_dpt = float(j.get("det_prob_threshold", 0.0))
    json_dmw = int(j.get("det_min_windows", 1))
    json_gpt = float(j.get("gate_pred_threshold", 0.0))
    good_dp.sort(key=lambda d: (0 if (abs(d[0] - json_dpt) < 1e-12 and d[1] == json_dmw and abs(d[2] - json_gpt) < 1e-12) else 1,
                                abs(d[0] - json_dpt), abs(d[1] - json_dmw), abs(d[2] - json_gpt), d[0], d[1], d[2]))

    dp_list_info = [{"det_prob_threshold": d[0], "det_min_windows": d[1], "gate_pred_threshold": d[2], "event_gap": d[3], "det_refractory": d[4]} for d in good_dp]
    if not good_dp:
        return {
            "found": False, "reason": "fallback_false did not match any (dpt, dmw, gpt, event_gap, refractory) candidate",
            "matching_det_params": dp_list_info,
        }

    # Precompute early_win and early latency per window index (independent of dp and Stage-1 cand)
    for pk in pk_all:
        c = rt_info[pk]
        rt, onset, end = c["rt"], c["onset"], c["end"]
        held_raw = c["dt"][(c["dt"] >= onset) & (c["dt"] <= end) & c["dpos"]]
        hi = np.minimum(rt + gate_sec, end)
        idx = np.searchsorted(held_raw, np.maximum(rt, onset), side="left")
        valid = np.zeros(len(rt), dtype=bool)
        if len(held_raw):
            ic = np.minimum(idx, len(held_raw) - 1)
            valid = (idx < len(held_raw)) & (held_raw[ic] <= hi)
            c["early_lat_win"] = np.where(c["in_pre"] & valid, held_raw[ic] - onset, np.nan)
        else:
            c["early_lat_win"] = np.full(len(rt), np.nan)
        c["early_win"] = c["in_pre"] & valid

    dp_cache = {}
    for dp in good_dp:
        dp_cache[dp] = {pk: fb_det_fields(pk, dp) for pk in pk_all}

    def eval_fb_one(pk, dp, cand):
        fdet = dp_cache[dp][pk]
        c = rt_info[pk]
        st = rep_map[pk[0]][pk[1]]["modes"]
        mode, thr, k, n, refr = cand
        al = kofn_vec(c["rt"], st[mode], thr, k, n, refr)
        w_al = wal_from_al(c["rt"], al)
        nw = len(w_al)
        fd = c["fd"]
        s1 = int(c["in_pre"][w_al].any()) if nw else 0
        if s1 != int(fd["stage1_success"]):
            return None
        eo = bool(c["early_win"][w_al].any()) if nw else False
        if eo != bool(fd["early_success"]):
            return None
        lv = c["early_lat_win"][w_al] if nw else np.empty(0, dtype=np.float64)
        lv = lv[~np.isnan(lv)]
        early_lat = float(lv[0]) if len(lv) else float("nan")
        if not same_float(early_lat, fd["early_latency"]):
            return None
        ef = int(fdet["efa_win"][w_al].sum()) if nw else 0
        if ef != int(fd["early_false"]):
            return None
        if fdet["det_resc"] != bool(fd.get("rescue_detection", fdet["det_resc"])):
            return None
        held_fb = fdet["held_det_fb"]
        if len(held_fb):
            rt_w = c["rt"][w_al]
            hi = np.minimum(rt_w + gate_sec, c["end"])
            lo = np.maximum(rt_w, c["onset"])
            pr_arr = c["in_ict"][w_al] & (count_cl(held_fb, lo, hi) > 0)
        else:
            pr_arr = np.zeros(nw, dtype=bool)
        pr = bool(pr_arr.any()) if (nw and fb_mode in ("prediction", "both")) else False
        if "rescue_prediction" in fd and pr != bool(fd["rescue_prediction"]):
            return None
        ro = (not eo) and (pr or (fdet["det_resc"] and fb_mode in ("detection", "both")))
        if ro != bool(fd["rescue_success"]):
            return None
        return w_al

    passing, wal_pass = [], []
    used_fine = False
    for fine in (False, True):
        used_fine = fine
        cands = stage1_candidates("fb", fine=fine)
        for dp in good_dp:
            first_pass = []
            for cand in cands:
                if all(eval_fb_one(pk, dp, cand) is not None for pk in pk_first):
                    first_pass.append(cand)
            for cand in first_pass:
                w_map = {}
                ok = True
                for pk in pk_all:
                    w = eval_fb_one(pk, dp, cand)
                    if w is None:
                        ok = False
                        break
                    w_map[pk] = w
                if ok:
                    param_d = {
                        "mode": cand[0], "threshold": cand[1], "k": cand[2], "n": cand[3], "refractory": cand[4],
                        "det_prob_threshold": dp[0], "det_min_windows": dp[1], "gate_pred_threshold": dp[2],
                        "event_gap": dp[3], "det_refractory": dp[4],
                    }
                    passing.append(param_d)
                    wal_pass.append(w_map)
        if passing:
            break
    out = summarize_passing(passing, wal_pass, pk_all)
    out["used_fine_grid"] = used_fine
    out["matching_det_params"] = dp_list_info
    out["det_prob_threshold_used"] = out["preferred"]["det_prob_threshold"] if out["found"] else None
    out["det_min_windows_used"] = out["preferred"]["det_min_windows"] if out["found"] else None
    return out


def probe_one_file(base_dir, rel_json, rep_sub_explicit=None, kind="fixed"):
    t0 = time.time()
    jpath = find_json(base_dir, rel_json)
    j = json.loads(jpath.read_text(encoding="utf-8"))
    if rep_sub_explicit is not None:
        j["repnet_root"] = str(Path(base_dir) / rep_sub_explicit)
    common, keys_by_p, dmap, rep_map, pd_map = load_file_data(base_dir, j)
    out = {
        "json": rel_json, "resolved_json": str(jpath), "kind": kind,
        "folds": int(len(dmap)), "patients": int(len(common)),
        "common_patients": common,
        "rep_sub_used": Path(j["repnet_root"]).name,
        "pd_sub_used": Path(j.get("pdnet_root", str(Path(base_dir) / "pdnet_runs"))).name,
    }
    if kind in ("fixed", "conf"):
        out.update(probe_fixed_or_conf(j, dmap, rep_map, pd_map, keys_by_p, common, kind))
    elif kind == "fb":
        out.update(probe_fb(j, dmap, rep_map, pd_map, keys_by_p, common))
    else:
        raise ValueError(f"unknown kind {kind}")
    out["elapsed_s"] = round(time.time() - t0, 2)
    return out


def main():
    t0 = time.time()
    self_check_vec()
    base_dir = Path.home() / "simulation" / "epilepsy_repro_full"
    res = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "base_dir": str(base_dir), "files": {}}
    jobs = [
        ("two_stage_results.json", None, "fixed"),
        ("two_stage_results_strict.json", None, "fixed"),
        ("two_stage_fallback.json", "repnet_patient_runs", "fb"),
        ("two_stage_fallback_strict.json", "repnet_patient_runs_strict_v2", "fb"),
        ("two_stage_fallback_gated.json", "repnet_patient_runs", "fb"),
        ("two_stage_confidence_strict_c015.json", "repnet_patient_runs_strict_v2", "conf"),
    ]
    for rel, rep_sub, kind in jobs:
        r = probe_one_file(base_dir, rel, rep_sub, kind)
        res["files"][rel] = r
        info = {k: r.get(k) for k in ("n_first_patient_match", "matching_det_params", "det_prob_threshold_used", "det_min_windows_used", "elapsed_s") if k in r and k != "matching_det_params"}
        print(f"[probe] {rel}: found={r.get('found')} n_pass={r.get('n_passing_all_folds')} "
              f"n_distinct_wal={r.get('n_distinct_wal_streams')} preferred={r.get('preferred')} info={info}", flush=True)
        if not r.get("found"):
            print(f"[probe][WARN] NOT FOUND for {rel}: reason={r.get('reason')}", flush=True)
    res["all_found"] = all(res["files"][rel].get("found", False) for rel, _, _ in jobs)
    res["all_unique_wal"] = all(res["files"][rel].get("n_distinct_wal_streams") == 1 for rel, _, _ in jobs)
    res["total_elapsed_s"] = round(time.time() - t0, 2)
    OUT_JSON.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PROBE_RESULT_PATH=" + str(OUT_JSON), flush=True)
    print(f"ALL_FOUND={res['all_found']} ALL_UNIQUE_WAL={res['all_unique_wal']} TOTAL_ELAPSED_S={res['total_elapsed_s']}", flush=True)
    compact = json.loads(json.dumps(res))
    for _v in compact["files"].values():
        _v.pop("passing_params", None)
    print("PROBE_JSON_BEGIN", flush=True)
    print(json.dumps(compact, ensure_ascii=False), flush=True)
    print("PROBE_JSON_END", flush=True)


if __name__ == "__main__":
    main()
