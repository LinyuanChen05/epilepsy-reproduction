#!/usr/bin/env python

# -*- coding: utf-8 -*-

"""方案 A 正式主结果补充循环时间平移随机检验（B=5000，fold/patient 双尺度，纯 CPU 离线）。



NEW standalone script; 不修改任何锁定脚本、缓存、早期 JSON/npz 或任何 Word 文档。

方法标准（与方案 B 循环时间平移随机预测器一致）：

  - 单模型行：对该模型已发出的报警时间序列（或检测正窗序列）在其 fold 窗口索引圆环上做整数循环位移；

    目标判定与误报判定规则固定于原时间轴，平移后按原规则重算 fold 命中与误报数；误报小时分母固定为已发布分母。

  - PD 检测事件级重叠豁免行（summarize_det_far / detector-only / ResConv / paper-style two_stage 事件）：

    采用锁定服务器验证模块 OV（fix_pdnet_det_overlap_4emit_v2_20261231.py, fa7655...）的区间包络圆环。

    包络 [start-1e-4, finish+1e-8]、目标 [onset-1e-4, end+1e-4]、发作豁免区间 [t_ict-2, t_ict+1e-4] 与方案 A 离散判据

    的等价性经穷举边界测试验证，且每折 d=0 与 24+ 随机位移均经 OV.preverify_ov_circle 与原始区间代数暴力对拍。

  - 两阶段行（PD 原生回放、方案 A 异构固定门控/fallback/置信度门控）：固定第二级 PD 检测与全部标签/发作区间，

    只对第一级预测报警序列做循环平移（检验“第一级预测时机是否优于随机时机”）；s=0 与已发布逐折指标严格相等。

  - 窗口索引位移的向量化评估器 eval_fn 在每折抽样前：先核对 s=0 与已发布 JSON 相等，再在 12 个随机整数位移上

    与独立字面循环参考函数 ref_fn 逐一比对，全部一致才允许 Monte Carlo。

  - 所有观测总命中/总误报与已发布总汇总 JSON 硬对账；任一对账失败立即非零退出，不创建结果目录、不写任何结果文件。

  v5 增补：异构两阶段固定 JSON folds_detail.sop 目标窗，参数搜索按全折逐折指标与时间戳/区间级字段 100% 对账；通过参数按实际 w_al 分组并对最多 8 个不同报警流各跑完整 MC，主结果异构行采用所覆盖等价流的保守 max-p（首选流 p 与范围同时输出）。
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"



import argparse

from bisect import bisect_left, bisect_right

import csv

import hashlib

import json

import math

import sys

import time

from pathlib import Path



import numpy as np



HERE = Path(__file__).resolve().parent

if str(HERE) not in sys.path:

    sys.path.insert(0, str(HERE))



PINNED = {

    "fix_common_20261229.py": "3598b99eeb740f69590a0a1f6a48e240a3ce8d8af56379dd3c7f606e004aeb2c",

    "fix_offline_metrics_20261229.py": "40f0f192e9d2cf43e11d073c22bb686253258b01a8c567c036ffde82cbfa862b",

    "fix_pdnet_paper_20261229.py": "31fb31adadb581f2eb683266a4f7fe91ac012e9d79faaa015aaa4bca36fd9c4c",

    "fix_pdnet_exact_random_20261229.py": "948b52e065181eb24c59a718ace37c572886d2d0c087428c7feb4c2d18d91c81",

    "fix_pdnet_det_pathA_offline_20261230.py": "156d599e2f8c83e455f6614cb7e5e74a01523b7028d2bbd040e5085c3a001ca0",

    "fix_repnet_old_vs_new_postproc_v2_20261230.py": "46400bb3e5732b26291446d5dccdbcdcee1db630f7c2643e0103611d7d25718d",

    "fix_repnet_v4_rescore_conventions_20261230.py": "36aaf0db9a2ee4034da7421245211506fa4a4d1c79f7b89be465812d11aea6bf",

    "fix_hetero_repnet_pdnet_clean_20261230.py": "5dbad2c5567b9b1067efe7967fd6880a0d53bb50f7f717d806d964607cb103b1",

    "fix_hetero_c2_convention_20261230.py": "80d8d4eac0532128bd77e212bffe6b59e901e271ac592266c42dfb5cd999eb76",

    "fix_pdnet_det_overlap_4emit_v2_20261231.py": "fa7655e9996de3936524be5d2f60dd41ff534240450571c70de624a7a451fa1e",

}





def verify_pins():

    for fn, h in PINNED.items():

        p = HERE / fn

        if not p.is_file():

            raise RuntimeError(f"missing pinned module {p}")

        got = hashlib.sha256(p.read_bytes()).hexdigest()

        if got != h:

            raise RuntimeError(f"SHA256 mismatch {fn}: {got} != {h}")





verify_pins()



import torch

assert not torch.cuda.is_available() and not torch.cuda.is_initialized(), "Strictly CPU-only."



import fix_common_20261229 as C

import fix_pdnet_det_overlap_4emit_v2_20261231 as OV



assert Path(C.__file__).resolve() == (HERE / "fix_common_20261229.py").resolve()

assert Path(OV.__file__).resolve() == (HERE / "fix_pdnet_det_overlap_4emit_v2_20261231.py").resolve()



FMT_LE = "≤"

STAGE1_PARAM_LOG = []





def fmt_p(p, B):

    lim = 1.0 / (int(B) + 1.0)

    if float(p) <= lim + 1e-15:

        return f"{FMT_LE}{lim:.4g}"

    return f"{float(p):.4g}"





def sweep_alarms_rep(times, probs, thr, k, n, refractory=1800.0):

    q, out, last = [], [], -1e18

    for t, pr in zip(times, probs):

        q.append(bool(pr >= thr))

        if len(q) > n:

            q.pop(0)

        if len(q) == n and sum(q) >= k and float(t) - last >= refractory:

            out.append(float(t))

            last = float(t)

    return out





def pd_alarms_q(times, probs, thr, k, n):

    q, out = [], []

    for t, pr in zip(times, probs):

        q.append(bool(pr >= thr))

        if len(q) > n:

            q.pop(0)

        if len(q) == n and sum(q) >= k:

            out.append(float(t))

    return out





def group_events_pd(times, pos, event_gap, refractory):

    raw, cur = [], []

    for t, p in zip(times.tolist(), pos.tolist()):

        if not p:

            continue

        if cur and float(t) - cur[-1] <= event_gap:

            cur.append(float(t))

        else:

            if cur:

                raw.append((cur[0], cur[-1]))

            cur = [float(t)]

    if cur:

        raw.append((cur[0], cur[-1]))

    merged = []

    for start, end in raw:

        if merged and start - merged[-1][1] < refractory:

            merged[-1] = (merged[-1][0], max(merged[-1][1], end))

        else:

            merged.append((start, end))

    return merged





def point_region_vec(times, seizures, pre_sec=1800.0, sph_sec=300.0, sih_sec=14400.0):

    t = np.asarray(times, dtype=np.float64)

    in_pre, in_sih = np.zeros(len(t), dtype=bool), np.zeros(len(t), dtype=bool)

    for s0, _e0 in seizures:

        in_pre |= (t >= float(s0) - pre_sec - sph_sec) & (t < float(s0) - sph_sec)

    for s0, e0 in seizures:

        in_sih |= (t >= float(s0) - sih_sec) & (t < float(e0) + sih_sec)

    return np.where(in_pre, 1, np.where(in_sih, -1, 0))





def repnet_sop(folds, alarms_by_fold):

    SOP_MAX = 3600.0

    out = {}

    for f in folds:

        k = int(f["heldout"])

        s0 = float(f["seizure_start"])

        leads = []

        for g in folds:

            if int(g["heldout"]) == k:

                continue

            g0 = float(g["seizure_start"])

            cand = [t for t in alarms_by_fold[int(g["heldout"])] if g0 - SOP_MAX <= t < g0]

            if cand:

                leads.append(g0 - min(cand))

        apt = float(np.mean(leads)) if leads else SOP_MAX

        out[k] = min(SOP_MAX, max(0.0, apt))

    return out





def gate_arrays_for_adaptive(p_mode, base, mcd, mmcd, sop, conf_thr, unc_weight, gate_min, gate_max):

    unc = 0.5 * (np.abs(base - mcd) + np.abs(mcd - mmcd))

    conf = np.asarray(p_mode, dtype=np.float64) * np.maximum(0.0, 1.0 - float(unc_weight) * unc)

    conf = np.clip(conf, 0.0, 1.0)

    act = conf >= float(conf_thr)

    gate = float(gate_min) + (float(gate_max) - float(gate_min)) * (1.0 - conf)

    gate = np.maximum(gate, float(sop) + 300.0)

    gate = np.minimum(gate, float(gate_max))

    return act, gate





def activation_intervals_pd(pred_alarms, onset, end, sop):

    intervals = []

    for t in pred_alarms:

        if onset - sop <= t < onset:

            intervals.append((t, end))

        elif onset <= t <= end:

            intervals.append((t, end))

        else:

            intervals.append((t, t + sop))

    iv = sorted((float(a), float(b)) for a, b in intervals if b >= a)

    out = []

    for a, b in iv:

        if out and a <= out[-1][1] + 1e-9:

            out[-1] = (out[-1][0], max(out[-1][1], b))

        else:

            out.append((a, b))

    return out





def count_in_closed_intervals(ts_sorted, lo_arr, hi_arr):

    # Vectorized count of points in ts_sorted lying inside closed [lo, hi] per row

    n_lo = np.searchsorted(ts_sorted, lo_arr, side="left")

    n_hi = np.searchsorted(ts_sorted, hi_arr, side="right")

    return n_hi - n_lo





# ---------------- General window-index circular-shift engine with per-fold independent ref check ----------------



def sample_shift_matrix(rng, scope, L_list, p_list, B):

    B = int(B)

    n = len(L_list)

    S = np.zeros((B, n), dtype=np.int64)

    if scope == "fold":

        for i, L in enumerate(L_list):

            S[:, i] = rng.integers(0, int(L), size=B, dtype=np.int64)

    elif scope == "patient":

        pats = sorted(set(p_list))

        pmap = {p: j for j, p in enumerate(pats)}

        U = rng.random(size=(B, len(pats)))

        for i, (L, p) in enumerate(zip(L_list, p_list)):

            s = np.floor(U[:, pmap[p]] * int(L)).astype(np.int64)

            S[:, i] = np.clip(s, 0, int(L) - 1)

    else:

        raise ValueError(scope)

    return S





def _circular_count_table(cnt_al, mask, L):

    """Return int64 T[s] = sum_i cnt_al[i] * mask[(i + s) % L] via exact circular cross-correlation."""

    a = np.asarray(cnt_al, dtype=np.float64)

    b = np.asarray(mask, dtype=np.float64)

    c = np.fft.irfft(np.conj(np.fft.rfft(a, n=L)) * np.fft.rfft(b, n=L), n=L)

    ci = np.rint(c).astype(np.int64)

    assert float(np.max(np.abs(c - ci))) < 1e-4, ("FFT correlation non-integer residual", float(np.max(np.abs(c - ci))))

    idx = np.arange(L, dtype=np.int64)

    for s in sorted({0, 1, 2, 3, 5, max(0, L // 4), max(0, L // 2), max(0, L - 1)}):

        ref = int(np.sum(cnt_al * mask[(idx + int(s)) % L]))

        assert int(ci[int(s)]) == ref, ("circular count table fixed probe mismatch", s, int(ci[int(s)]), ref)

    return ci





def _auto_mask_eval_prim(times, hm, fm):

    t_arr = np.asarray(times, dtype=np.float64)

    h_mask = np.asarray(hm, dtype=bool)

    f_mask = None if fm is None else np.asarray(fm, dtype=bool)



    def eval_prim(P):

        h = np.asarray(P["__h"]) > 0

        f = np.asarray(P["__f"], dtype=np.int64) if f_mask is not None else None

        return h, f



    def ref_fn(ts_2d):

        t2 = np.asarray(ts_2d, dtype=np.float64)

        idx = np.clip(np.searchsorted(t_arr, t2), 0, len(t_arr) - 1)

        assert np.all(np.abs(t_arr[idx] - t2) < 1e-5), ("ref_fn timestamp off window grid", float(np.max(np.abs(t_arr[idx] - t2))))

        h = h_mask[idx].any(axis=1)

        f = (f_mask[idx].sum(axis=1).astype(np.int64) if f_mask is not None else None)

        return h, f



    return eval_prim, ref_fn





def build_point_job(job_id, family, label_cn, fold_recs, patch_targets=None, summary_specs=None):

    """fold_rec: {p, L, times, w_al, prim_masks(optional dict name->bool[L]), metrics:[...]}.

    Each metric has key, cn, stat, obs_hit, obs_fa, fa_hours, eval_prim(P_dict_of_B_arrays)->(hit_bool_B, fa_int_B_or_None),

    ref_fn(ts_2d)->(hit_bool_M, fa_int_M_or_None). If metric has hit_mask/fa_mask, auto-wraps via single-mask prim tables."""

    n_m = len(fold_recs[0]["metrics"])

    for i, fr in enumerate(fold_recs):

        L = int(fr["L"])

        ts = np.asarray(fr["times"], dtype=np.float64)

        w_al = np.asarray(fr["w_al"], dtype=np.int64)

        assert w_al.ndim == 1 and np.all((w_al >= 0) & (w_al < L))

        if "prim_masks" not in fr:

            assert n_m == 1 and "hit_mask" in fr["metrics"][0], "auto prim_masks requires single hit_mask metric"

            m0 = fr["metrics"][0]

            fr["prim_masks"] = {"__h": m0["hit_mask"], "__f": m0.get("fa_mask")}

            ep, rf = _auto_mask_eval_prim(ts, m0["hit_mask"], m0.get("fa_mask"))

            m0["eval_prim"], m0["ref_fn"] = ep, rf

        pmasks = {k: np.asarray(v, dtype=bool) for k, v in fr["prim_masks"].items() if v is not None}

        for k, arr in pmasks.items():

            assert len(arr) == L, ("prim mask length mismatch", job_id, k, len(arr), L)

        cnt_al = np.bincount(w_al, minlength=L).astype(np.float64)

        assert len(cnt_al) == L

        tables = {name: _circular_count_table(cnt_al, arr, L) for name, arr in pmasks.items()}

        fr["_tables"] = tables



        rng = np.random.default_rng(91000 + i * 37)

        test_shifts = [0] + [int(x) for x in rng.integers(1, max(2, L), size=4)]

        idx_l = np.arange(L, dtype=np.int64)

        for m in fr["metrics"]:

            for s in test_shifts:

                s = int(s)

                # 1) FFT table value vs direct bincount weighted count at shift s

                cnt_s = np.bincount((w_al + s) % L, minlength=L).astype(np.float64)

                P_binc = {name: np.array([int(round(float(np.sum(cnt_s * arr))))], dtype=np.int64) for name, arr in pmasks.items()}

                P_tab = {name: np.array([int(tbl[s])], dtype=np.int64) for name, tbl in tables.items()}

                for name in pmasks:

                    assert int(P_tab[name][0]) == int(P_binc[name][0]), ("FFT table != bincount direct count", job_id, i, name, s, int(P_tab[name][0]), int(P_binc[name][0]))

                # 2) eval_prim on table counts vs literal ref_fn on rotated timestamps

                he, fe = m["eval_prim"](P_tab)

                hr, fr_ = m["ref_fn"](ts[(w_al + s) % L][None, :])

                assert bool(np.asarray(he).reshape(-1)[0]) == bool(np.asarray(hr).reshape(-1)[0]), ("eval_prim vs literal ref_fn HIT mismatch", job_id, fr["p"], m["key"], s)

                if m.get("obs_fa") is not None and fe is not None and fr_ is not None:

                    assert int(np.asarray(fe).reshape(-1)[0]) == int(np.asarray(fr_).reshape(-1)[0]), ("eval_prim vs literal ref_fn FA mismatch", job_id, fr["p"], m["key"], s)

            # 3) s=0 against published JSON obs_hit / obs_fa

            P0 = {name: np.array([int(tbl[0])], dtype=np.int64) for name, tbl in tables.items()}

            h0, f0 = m["eval_prim"](P0)

            assert int(np.asarray(h0).reshape(-1)[0]) == int(m["obs_hit"]), ("table eval_prim s=0 hit != JSON", job_id, fr["p"], m["key"])

            if m.get("obs_fa") is not None:

                assert f0 is not None and int(np.asarray(f0).reshape(-1)[0]) == int(m["obs_fa"]), ("table eval_prim s=0 fa != JSON", job_id, fr["p"], m["key"])

        assert set(m.get("key") for m in fr["metrics"]) and len({m["key"] for m in fr["metrics"]}) == n_m

    return {

        "kind": "point", "job_id": job_id, "family": family, "label_cn": label_cn,

        "fold_recs": fold_recs, "patch_targets": patch_targets or [],

        "summary_specs": summary_specs or [],

    }





def run_point_job_mc(job, B, seed):

    B = int(B)

    frs = job["fold_recs"]

    n_f = len(frs)

    n_m = len(frs[0]["metrics"])

    L_list = [int(fr["L"]) for fr in frs]

    p_list = [fr["p"] for fr in frs]

    pats = sorted(set(p_list))

    pcols = [np.array([k for k, p in enumerate(p_list) if p == q], dtype=np.int64) for q in pats]

    rng = np.random.default_rng(seed)

    scopes = {}

    for scope in ("fold", "patient"):

        S = sample_shift_matrix(rng, scope, L_list, p_list, B)

        H_hit = [np.zeros((B, n_f), dtype=np.int8) for _ in range(n_m)]

        F_cnt = [np.zeros((B, n_f), dtype=np.int64) for _ in range(n_m)]

        chunk = 500

        for b0 in range(0, B, chunk):

            b1 = min(B, b0 + chunk)

            for i, fr in enumerate(frs):

                Si = S[b0:b1, i]

                tbls = fr["_tables"]

                P = {name: tbl[Si] for name, tbl in tbls.items()}

                for mi, m in enumerate(fr["metrics"]):

                    he, fe = m["eval_prim"](P)

                    H_hit[mi][b0:b1, i] = np.asarray(he, dtype=bool).reshape(b1 - b0).astype(np.int8)

                    if fe is not None and frs[0]["metrics"][mi].get("obs_fa") is not None:

                        F_cnt[mi][b0:b1, i] = np.asarray(fe, dtype=np.int64).reshape(b1 - b0)

        m_out = []

        for mi in range(n_m):

            spec0 = frs[0]["metrics"][mi]

            stat = spec0.get("stat", "micro")

            obs_hit = np.array([int(fr["metrics"][mi]["obs_hit"]) for fr in frs], dtype=np.int64)

            obs_h_total = int(obs_hit.sum())

            obs_macro = float(np.mean([obs_hit[c].mean() for c in pcols]))

            if stat == "macro":

                null_stat = np.stack([H_hit[mi][:, c].mean(axis=1) for c in pcols], axis=1).mean(axis=1)

                obs_stat = obs_macro

            else:

                null_stat = H_hit[mi].sum(axis=1).astype(np.float64)

                obs_stat = float(obs_h_total)

            n_ge = int(np.sum(null_stat >= obs_stat - 1e-12))

            p_up = (1.0 + n_ge) / float(B + 1)

            has_fa = spec0.get("obs_fa") is not None

            obs_fa_total = int(sum(int(fr["metrics"][mi]["obs_fa"]) for fr in frs)) if has_fa else None

            fa_h_arr = np.array([float(fr["metrics"][mi].get("fa_hours", 0.0) or 0.0) for fr in frs], dtype=np.float64)

            fa_h_sum = float(fa_h_arr.sum())

            has_fh = has_fa and fa_h_sum > 0

            m_out.append({

                "key": spec0["key"], "cn": spec0["cn"], "stat": stat,

                "obs_hits": obs_h_total, "n_folds": n_f,

                "obs_sn_micro": obs_h_total / float(n_f), "obs_sn_macro": obs_macro,

                "null_hits_mean": float(H_hit[mi].sum(axis=1).mean()), "null_sn_micro": float(H_hit[mi].mean()),

                "null_sn_macro": float(np.stack([H_hit[mi][:, c].mean(axis=1) for c in pcols], axis=1).mean()),

                "p": float(p_up), "p_fmt": fmt_p(p_up, B), "n_ge": n_ge,

                "obs_fa": obs_fa_total, "null_mean_fa": (float(F_cnt[mi].sum(axis=1).mean()) if has_fa else None),

                "fa_hours": (fa_h_sum if has_fh else None),

                "obs_far_pooled": (obs_fa_total / fa_h_sum if has_fh else None),

                "obs_far_fold_mean": (float(np.mean([int(fr["metrics"][mi]["obs_fa"]) / fa_h_arr[k] for k in range(n_f) if fa_h_arr[k] > 0])) if has_fh else None),

                "null_far_pooled_mean": (float(F_cnt[mi].sum(axis=1).mean()) / fa_h_sum if has_fh else None),

                "null_fold_far_mean": (float(np.mean([(F_cnt[mi][:, k] / fa_h_arr[k]).mean() for k in range(n_f) if fa_h_arr[k] > 0])) if has_fh else None),

            })

        scopes[scope] = m_out

    return scopes









# ==================== Data loaders & PD / Rep main job builders (with pre-MC JSON tie-outs) ====================



def find_rel_file(base_dir, rel):

    base_dir = Path(base_dir)

    p = base_dir / rel

    if p.is_file():

        return p

    name = Path(rel).name

    cands = sorted(base_dir.rglob(name))

    assert cands, f"missing file {rel} under {base_dir}"

    parent_part = Path(rel).parent.name

    if parent_part and parent_part != ".":

        c2 = [c for c in cands if c.parent.name == parent_part]

        if len(c2) == 1:

            return c2[0]

    assert len(cands) == 1, f"ambiguous candidates for {rel} under {base_dir}: {cands[:5]}"

    return cands[0]





def _patch_entry(table_caption_prefix, row_key_substr, col_header, new_text, job_id):

    return {

        "table_caption_prefix": table_caption_prefix,

        "row_key_substr": row_key_substr,

        "col_header": col_header,

        "new_text": str(new_text),

        "job_id": job_id,

    }





def _pp_str(sc_f, sc_p):

    return f"{sc_f['p_fmt']} / {sc_p['p_fmt']}"





def load_pd_streams(root_dir, expect_folds, cache):

    root_dir = Path(root_dir)

    key = str(root_dir.resolve())

    if key in cache:

        return cache[key]

    out = []

    for pf in sorted(root_dir.glob("patient_chb*.json")):

        meta = json.loads(pf.read_text(encoding="utf-8"))

        p = meta["patient"]

        for f in meta["folds"]:

            k = int(f["heldout"])

            npz_p = root_dir / f"pdnet_{p}_sz{k:02d}_probs.npz"

            assert npz_p.is_file(), f"missing PD npz on server: {npz_p}"

            with np.load(npz_p) as z:

                times = np.asarray(z["times"], dtype=np.float64)

                pred = np.asarray(z["pred"])

                det = np.asarray(z["det"])

                auc_labels = np.asarray(z["auc_labels"], dtype=np.int64)

                is_ictal = np.asarray(z["is_ictal"], dtype=bool)

            assert len(times) == len(pred) == len(det) == len(auc_labels) == len(is_ictal)

            assert np.all(np.diff(times) > 0), f"PD times not strictly increasing {p} k={k}"

            out.append({

                "p": p, "heldout": k, "onset": float(f["onset"]), "end": float(f["end"]),

                "sop": float(f.get("sop", 3600.0)), "fjson": f, "L": int(len(times)),

                "times": times, "pred": pred, "det": det, "auc_labels": auc_labels, "is_ictal": is_ictal,

            })

    assert len(out) == int(expect_folds), f"PD stream count {len(out)} != {expect_folds} in {root_dir}"

    out.sort(key=lambda d: (d["p"], d["heldout"]))

    cache[key] = out

    return out





def load_rep_streams(root_dir, expect_folds, cache):

    root_dir = Path(root_dir)

    key = str(root_dir.resolve())

    if key in cache:

        return cache[key]

    out, seizures_by_p = [], {}

    for pf in sorted(root_dir.glob("patient_chb*.json")):

        meta = json.loads(pf.read_text(encoding="utf-8"))

        p = meta["patient"]

        fjs = sorted(meta["folds"], key=lambda f: int(f["heldout"]))

        assert [int(f["heldout"]) for f in fjs] == list(range(len(fjs))), f"{root_dir} {p} heldout not sequential"

        seizures_by_p[p] = [(float(f["seizure_start"]), float(f["seizure_end"])) for f in fjs]

        for f in fjs:

            k = int(f["heldout"])

            npz_p = root_dir / f"patient_{p}_sz{k:02d}_probs.npz"

            assert npz_p.is_file(), f"missing Rep npz on server: {npz_p}"

            with np.load(npz_p) as z:

                assert all(k2 in z.files for k2 in ("times", "labels", "base", "mcd", "mmcd")), f"Rep npz keys missing {npz_p}: {z.files}"

                times = np.asarray(z["times"], dtype=np.float64)

                labels = np.asarray(z["labels"], dtype=np.int64)

                modes = {m: np.asarray(z[m]) for m in ("base", "mcd", "mmcd")}

            assert len(times) == len(labels)

            assert np.all(np.diff(times) > 0), f"Rep times not strictly increasing {p} k={k}"

            out.append({

                "p": p, "heldout": k, "onset": float(f["seizure_start"]), "end": float(f["seizure_end"]),

                "fjson": f, "L": int(len(times)), "times": times, "labels": labels, "modes": modes,

                "seizures": seizures_by_p[p],

            })

    assert len(out) == int(expect_folds), f"Rep stream count {len(out)} != {expect_folds} in {root_dir}"

    out.sort(key=lambda d: (d["p"], d["heldout"]))

    cache[key] = out

    return out





# ---------------- PD event-envelope circle jobs via OV (brute-verified pre-MC) ----------------



def build_ov_env_job(job_id, family, label_cn, streams, detail_map, kind_spec, patch_targets, metric_cn, far_mode):

    """kind_spec: 'summarize' (summarize_det_far envelope rule), 'paper_det' (pdnet_paper_two_stage det_events),

    or 'paper_two' (pdnet_paper_two_stage gate_events)."""

    fold_recs = []

    models, fa_hours_list = [], []

    for idx, st in enumerate(streams):

        times, det, ictal = st["times"], st["det"], st["is_ictal"]

        onset, end = st["onset"], st["end"]

        det_pos = (det.argmax(axis=1) >= 4) & (det.argmax(axis=1) <= 6)

        if kind_spec == "summarize":

            events = group_events_pd(times, det_pos, 2.0, 30.0)

        elif kind_spec == "paper_det":

            events = group_events_pd(times, det_pos, 2.0, 30.0)

        elif kind_spec == "paper_two":

            pal = pd_alarms_q(times, st["pred"], 0.5, 9, 15)

            ivals = activation_intervals_pd(pal, onset, end, st["sop"])

            events = []

            for a, b in ivals:

                mask = (times >= a) & (times <= b)

                if np.any(mask):

                    events.extend(group_events_pd(times[mask], det_pos[mask], 2.0, 30.0))

        else:

            raise ValueError(kind_spec)



        hit = False

        fa = 0

        for a, b in events:

            in_ev = (times >= a) & (times <= b)

            if not np.any(ictal & in_ev):

                fa += 1

            if not hit and a <= end and b >= onset:

                hit = True

        obs_hit, obs_fa = int(hit), int(fa)

        nh = float(np.sum(~ictal)) * 2.0 / 3600.0



        fk = (st["p"], int(st["heldout"]))

        dref = detail_map[fk]

        if kind_spec == "summarize":

            ref_hit, ref_fa = bool(dref["event_success"]), int(dref["false_events"])

            assert len(events) == int(dref["event_count"]), ("event_count mismatch", fk)

        elif kind_spec == "paper_det":

            ref_hit, ref_fa = bool(dref["detector_success"]), int(dref["detector_false_events"])

            assert abs(nh - float(dref["detector_hours"])) < 1e-6

            assert len(events) == int(dref["detector_events"])

        else:

            ref_hit, ref_fa = bool(dref["two_stage_success"]), int(dref["two_stage_false_events"])

            assert len(events) == int(dref["two_stage_events"]), ("gate events count mismatch", fk, len(events), dref["two_stage_events"])

        assert bool(obs_hit) == ref_hit and int(obs_fa) == ref_fa, ("per-fold JSON tie-out failed", job_id, fk, obs_hit, ref_hit, obs_fa, ref_fa)



        envs_E = [(float(a) - 1e-4, float(b) + 1e-8) for a, b in events]

        for a, b in envs_E:

            assert b - a > 0

        dom = C.merge_intervals(C.domain_intervals_from_mask(times, np.ones(len(times), dtype=bool), 2.0) + envs_E)

        for a, b in envs_E:

            assert any(ma - 1e-6 <= a and b <= mb + 1e-6 for ma, mb in dom), ("env not inside single dom piece", fk, a, b)

        target_iv = [(onset - 1e-4, end + 1e-4)]

        all_ictal = C.merge_intervals([(float(t) - 2.0, float(t) + 1e-4) for t in times[ictal]])

        fc = OV.build_ov_circle(dom, target_iv, all_ictal, envs_E, ctx={"job_id": job_id, "p": st["p"], "k": int(st["heldout"])})

        OV.preverify_ov_circle(fc, obs_hit, obs_fa, n_rand=24, seed=54321 + idx * 31)

        models.append({"p": st["p"], "hit": obs_hit, "fa": obs_fa, "L": float(fc["L"]), "circle": fc})

        fa_hours_list.append(float(nh))

        fold_recs.append({"p": st["p"], "hit": obs_hit, "fa": obs_fa, "fh": float(nh), "latency": float("nan")})



    return {

        "kind": "ov_env", "job_id": job_id, "family": family, "label_cn": label_cn,

        "models": models, "fa_hours_list": fa_hours_list, "fold_recs": fold_recs,

        "metric_cn": metric_cn, "far_mode": far_mode,

        "patch_targets": patch_targets, "summary_rows": None,

    }





def run_ov_env_job_mc(job, B, seed):

    models = job["models"]

    B = int(B)

    res = OV.run_dual_mc(models, OV._score_ov_circle, "hit", "fa", job["fa_hours_list"], B, seed)

    n_f = len(models)

    p_list = [m["p"] for m in models]

    pcols = [np.array([i for i, p in enumerate(p_list) if p == q], dtype=np.int64) for q in sorted(set(p_list))]

    obs_hit = np.array([m["hit"] for m in models], dtype=np.int64)

    obs_macro = float(np.mean([obs_hit[c].mean() for c in pcols]))

    fa_arr = np.array([int(r["fa"]) for r in job["fold_recs"]], dtype=np.float64)

    fh_arr = np.array([float(r["fh"]) for r in job["fold_recs"]], dtype=np.float64)

    out = {}

    for scope, src in (("fold", res["fold"]), ("patient", res["patient"])):

        p_up = float(src["p_up"])

        fa_h_sum = float(np.sum(fh_arr))

        obs_fa_total = int(np.sum(fa_arr))

        out[scope] = [{

            "key": "main", "cn": job["metric_cn"], "stat": "micro",

            "obs_hits": int(np.sum(obs_hit)), "n_folds": n_f,

            "obs_sn_micro": float(np.sum(obs_hit)) / n_f, "obs_sn_macro": obs_macro,

            "null_hits_mean": float(src["null_exp_hits"]), "null_sn_micro": float(src["null_exp_sn_micro"]),

            "null_sn_macro": float(src["null_exp_sn_macro"]),

            "p": p_up, "p_fmt": fmt_p(p_up, B), "n_ge": int(round((p_up * (B + 1)) - 1)),

            "obs_fa": obs_fa_total, "null_mean_fa": float(src["null_mean_fa"]),

            "fa_hours": fa_h_sum, "obs_far_pooled": obs_fa_total / fa_h_sum if fa_h_sum > 0 else None,

            "obs_far_fold_mean": float(np.mean(fa_arr / fh_arr)),

            "null_far_pooled_mean": float(src["null_mean_far"]), "null_fold_far_mean": None,

        }]

    return out





def build_pd_family_jobs(base_dir, pd_cache):

    jobs, patch_map = [], []

    cap31 = "表 3-1 "

    # 1) Main overlap-exemption summarize_det_far (pdnet_runs)

    streams = load_pd_streams(Path(base_dir) / "pdnet_runs", 101, pd_cache)

    j_det = json.loads(find_rel_file(base_dir, "pdnet_detection_far.json").read_text(encoding="utf-8"))

    dmap = {}

    for pr in j_det["patients"]:

        pname = pr["patient"]

        # folds_detail entries correspond to meta folds order; match via patient JSON heldout list

        meta_p = json.loads(find_rel_file(Path(base_dir) / "pdnet_runs", f"patient_{pname}.json").read_text(encoding="utf-8"))

        h_list = [int(f["heldout"]) for f in meta_p["folds"]]

        assert len(h_list) == len(pr["folds_detail"])

        for h, d in zip(h_list, pr["folds_detail"]):

            assert int(d.get("heldout", h)) == h

            dmap[(pname, int(d["heldout"]))] = d

    job = build_ov_env_job("PD_DET_OV_MAIN", "PD检测支", "PDNet 检测支·方案 A 事件级重叠豁免（summarize_det_far）",

                           streams, dmap, "summarize", [], "事件 Sn（允许重叠豁免）", "pooled")

    hits = sum(r["hit"] for r in job["fold_recs"])

    assert int(j_det["overall"]["folds"]) == 101 and abs(hits / 101.0 - float(j_det["overall"]["event_sn"])) < 1e-12

    assert sum(r["fa"] for r in job["fold_recs"]) == int(j_det["overall"]["event_false"])

    job["patch_targets"] = [

        _patch_entry(cap31, "事件级重叠豁免", "随机p(fold/pat)", "__PP__", job["job_id"]),

        _patch_entry("表 A-3 ", "早期主报告事件级重叠豁免", "随机期望命中", "__NULLH__", job["job_id"]),

        _patch_entry("表 A-3 ", "早期主报告事件级重叠豁免", "p_fold", "__PF__", job["job_id"]),

        _patch_entry("表 A-3 ", "早期主报告事件级重叠豁免", "p_pat", "__PPAT__", job["job_id"]),

    ]

    jobs.append(job)



    # 2) paper-style detector-only

    j_ps = json.loads(find_rel_file(base_dir, "pdnet_paper_two_stage.json").read_text(encoding="utf-8"))

    dmap_ps = {}

    for pr in j_ps["patients"]:

        for d in pr["folds_detail"]:

            dmap_ps[(pr["patient"], int(d["heldout"]))] = d

    job2 = build_ov_env_job("PD_DET_PAPER_DETONLY", "PD检测支", "PDNet 检测支·方案 A paper-style 回放内 detector-only",

                            streams, dmap_ps, "paper_det", [], "detector-only 事件 Sn（重叠豁免）", "fold_mean")

    hits2 = sum(r["hit"] for r in job2["fold_recs"])

    assert abs(hits2 / 101.0 - float(j_ps["detector_only_sn"])) < 1e-12

    far_mean2 = float(np.mean([r["fa"] / r["fh"] for r in job2["fold_recs"]]))

    assert abs(far_mean2 - float(j_ps["detector_only_far"])) < 1e-9

    job2["patch_targets"] = [_patch_entry(cap31, "paper-style 回放内 detector-only", "随机p(fold/pat)", "__PP__", job2["job_id"])]

    jobs.append(job2)



    # 3) ResConv+GFL variant detection

    r_root = Path(base_dir) / "pdnet_runs_resconv_gfl"

    streams_rc = load_pd_streams(r_root, 101, pd_cache)

    j_rc = json.loads(find_rel_file(base_dir, "pdnet_resconv_gfl_detection_far.json").read_text(encoding="utf-8"))

    dmap_rc = {}

    for pr in j_rc["patients"]:

        meta_p = json.loads(find_rel_file(r_root, f"patient_{pr['patient']}.json").read_text(encoding="utf-8"))

        h_list = [int(f["heldout"]) for f in meta_p["folds"]]

        for h, d in zip(h_list, pr["folds_detail"]):

            assert int(d.get("heldout", h)) == h

            dmap_rc[(pr["patient"], int(d["heldout"]))] = d

    job3 = build_ov_env_job("PD_DET_RESCONV", "PD检测支", "PDNet 检测支·方案 A ResConv+GFL 变体事件级检测",

                            streams_rc, dmap_rc, "summarize", [], "ResConv 事件 Sn（重叠豁免）", "pooled")

    hits3 = sum(r["hit"] for r in job3["fold_recs"])

    assert abs(hits3 / 101.0 - float(j_rc["overall"]["event_sn"])) < 1e-12

    assert sum(r["fa"] for r in job3["fold_recs"]) == int(j_rc["overall"]["event_false"])

    job3["patch_targets"] = [_patch_entry(cap31, "ResConv+GFL 变体事件级检测", "随机p(fold/pat)", "__PP__", job3["job_id"])]

    jobs.append(job3)



    # 4) det_success macro row (point job on positive windows, macro statistic)

    j_pda = json.loads(find_rel_file(Path(base_dir) / "pdnet_runs", "pdnet_aggregate.json").read_text(encoding="utf-8"))

    fr_list = []

    for st in streams:

        times, det = st["times"], st["det"]

        pos_w = (det.argmax(axis=1) >= 4) & (det.argmax(axis=1) <= 6)

        held_w = (times - 2.0 >= st["onset"] - 1e-9) & (times - 2.0 < st["end"] - 1e-9)

        hit = int(bool(np.any(pos_w & held_w)))

        assert hit == int(st["fjson"]["det_success"]), ("det_success per-fold mismatch", st["p"], st["heldout"])

        w_pos = np.flatnonzero(pos_w).astype(np.int64)

        fr_list.append({

            "p": st["p"], "L": st["L"], "times": times, "w_al": w_pos,

            "metrics": [{

                "key": "main", "cn": "det_success 折命中率（病人宏统计量检验）",

                "hit_mask": held_w, "fa_mask": None, "obs_hit": hit, "obs_fa": None, "fa_hours": 0.0, "stat": "macro",

            }],

        })

    obs_mac = float(np.mean([np.mean([r["metrics"][0]["obs_hit"] for r in fr_list if r["p"] == p]) for p in sorted({r["p"] for r in fr_list})]))

    assert abs(obs_mac - float(j_pda["detection_sensitivity"])) < 1e-12, ("pdnet_aggregate detection_sensitivity tie failed", obs_mac, j_pda["detection_sensitivity"])

    job4 = build_point_job("PD_DET_AGG_DETSUCCESS", "PD检测支", "PDNet 检测支·方案 A det_success（pdnet_aggregate 折二值宏口径）", fr_list, [])

    job4["patch_targets"] = [_patch_entry(cap31, "窗口级检测参考", "随机p(fold/pat)", "__PP__", job4["job_id"])]

    jobs.append(job4)



    # 5) PD prediction main 0.5

    fr_p = []

    for st in streams:

        times, pred, alab = st["times"], st["pred"], st["auc_labels"]

        pal = pd_alarms_q(times, pred, 0.5, 9, 15)

        f = st["fjson"]

        assert len(pal) == int(f["alarms"]), ("pal count mismatch", st["p"], st["heldout"])

        w_al = np.searchsorted(times, np.array(pal, dtype=np.float64)).astype(np.int64)

        assert np.allclose(times[w_al], np.array(pal, dtype=np.float64), atol=1e-6, rtol=0)

        sop = st["sop"]

        hm = (times >= st["onset"] - sop) & (times < st["onset"])

        fm = (alab == 0) & ~hm

        fh = float(np.sum(alab == 0)) * 2.0 / 3600.0

        assert abs(fh - float(f["inter_hours"])) < 1e-6

        # direct literal check against fjson

        ok_lit = any(st["onset"] - sop <= t < st["onset"] for t in pal)

        assert int(ok_lit) == int(f["predicted"])

        fr_p.append({

            "p": st["p"], "L": st["L"], "times": times, "w_al": w_al,

            "metrics": [{

                "key": "main", "cn": "PD 预测 Sn（固定0.5 自适应SOP）",

                "hit_mask": hm, "fa_mask": fm, "obs_hit": int(f["predicted"]), "obs_fa": int(f["false_alarms"]),

                "fa_hours": fh, "stat": "micro",

            }],

        })

    assert sum(r["metrics"][0]["obs_hit"] for r in fr_p) == int(j_pda["predicted"])

    far_m = float(np.mean([r["metrics"][0]["obs_fa"] / r["metrics"][0]["fa_hours"] for r in fr_p]))

    assert abs(far_m - float(j_pda["far_mean"])) < 1e-9

    job5 = build_point_job("PD_PRED_MAIN05", "PD预测支", "PDNet 预测支·方案 A 主运行固定 0.5（k9/n15 自适应SOP）", fr_p, [])

    job5["patch_targets"] = [_patch_entry("表 3-3 ", "主运行固定 0.5", "随机p(fold/pat)", "__PP__", job5["job_id"])]

    jobs.append(job5)



    # 6) PD paper-style predictor (45/101)

    fr_pp = []

    for st in streams:

        times, pred, alab = st["times"], st["pred"], st["auc_labels"]

        pal = pd_alarms_q(times, pred, 0.5, 9, 15)

        w_al = np.searchsorted(times, np.array(pal, dtype=np.float64)).astype(np.int64)

        dref = dmap_ps[(st["p"], int(st["heldout"]))]

        assert len(pal) == int(dref["prediction_alarms"])

        onset, sop, end = st["onset"], st["sop"], st["end"]

        in_pre = (times >= onset - sop) & (times < onset)

        hm = in_pre | ((times >= onset) & (times <= end))

        fm = (alab == 0) & ~in_pre

        fh = float(np.sum(alab == 0)) * 2.0 / 3600.0

        assert abs(fh - float(dref["predictor_hours"])) < 1e-6

        fr_pp.append({

            "p": st["p"], "L": st["L"], "times": times, "w_al": w_al,

            "metrics": [{

                "key": "main", "cn": "PD paper-style predictor 触发率（含 ictal 触发）",

                "hit_mask": hm, "fa_mask": fm, "obs_hit": int(dref["predictor_success"]), "obs_fa": int(dref["predictor_false_alarms"]),

                "fa_hours": fh, "stat": "micro",

            }],

        })

    hits_pp = sum(r["metrics"][0]["obs_hit"] for r in fr_pp)

    assert abs(hits_pp / 101.0 - float(j_ps["predictor_sn"])) < 1e-12

    job6 = build_point_job("PD_PRED_PAPER_PRED", "PD预测支", "PDNet 预测支·方案 A paper-style 回放内 predictor（含 onset 后触发）", fr_pp, [])

    job6["patch_targets"] = [_patch_entry("表 3-3 ", "paper-style 回放内 predictor", "随机p(fold/pat)", "__PP__", job6["job_id"])]

    jobs.append(job6)



    # Also attach paper-style two_stage envelope job (used in native two-stage family main table)

    dmap_ps2 = dmap_ps

    job_ptwo = build_ov_env_job("PD_PAPER_TWO_STAGE", "PD原生门控", "PDNet 原生·方案 A paper-style Fig.5 two-stage（事件包络重叠）",

                                streams, dmap_ps2, "paper_two", [], "Two-stage Sn（事件包络重叠）", "fold_mean")

    j_two_hits = sum(r["hit"] for r in job_ptwo["fold_recs"])

    assert abs(j_two_hits / 101.0 - float(j_ps["two_stage_sn"])) < 1e-12

    return jobs, patch_map, job_ptwo





def build_rep_family_jobs(base_dir, rep_cache):

    jobs, patch_map = [], []

    cap37 = "表 3-7 "

    cap_a19 = "表 A-19 "



    agg_specs = [

        ("repnet_patient_runs", "原协议", [

            ("base", "方案 A 原协议默认聚合", 0), ("mcd", "方案 A 原协议默认聚合", 1), ("mmcd", "方案 A 原协议默认聚合", 2),

        ]),

        ("repnet_patient_runs_strict_v2", "strict_v2", [

            ("base", "方案 A strict_v2 默认聚合", 4), ("mcd", "方案 A strict_v2 默认聚合", 5), ("mmcd", "方案 A strict_v2 默认聚合", 6),

        ]),

    ]

    for sub, tag, mrows in agg_specs:

        streams = load_rep_streams(Path(base_dir) / sub, 93, rep_cache)

        agg_j = json.loads(find_rel_file(Path(base_dir) / sub, "patient_aggregate.json").read_text(encoding="utf-8"))

        for mode, row_prefix, _ridx in mrows:

            fr_list = []

            n_al_exact = 0

            for st in streams:

                times, labels = st["times"], st["labels"]

                probs = st["modes"][mode]

                p0 = st["onset"] - 2100.0

                p1 = st["onset"] - 300.0

                al = sweep_alarms_rep(times, probs, 0.5, 8, 10, refractory=1800.0)

                mj = st["fjson"]["modes"][mode]

                al_arr = np.array(al, dtype=np.float64)

                ref_al = np.array(mj["alarms"], dtype=np.float64)

                if len(al_arr) == len(ref_al) and (len(al_arr) == 0 or np.allclose(al_arr, ref_al, atol=1e-6, rtol=0)):

                    n_al_exact += 1

                w_al = np.searchsorted(times, al_arr).astype(np.int64) if len(al_arr) else np.empty(0, dtype=np.int64)

                if len(w_al):

                    assert np.allclose(times[w_al], al_arr, atol=1e-6, rtol=0), ("w_al not mapping to exact alert timestamps", sub, st["p"], st["heldout"], mode)

                hm = (times >= p0) & (times < p1)

                pr = point_region_vec(times, st["seizures"])

                fm = (pr == 0)

                fh = float(np.sum(labels == 0)) * 15.0 / 3600.0

                assert abs(fh - float(mj["interictal_hours"])) < 1e-6

                # Hard per-fold metric tie-out (the quantities randomization tests): hit & FA must equal published modes JSON

                h_recalc = int(bool(np.any(hm[w_al]))) if len(w_al) else 0

                fa_recalc = int(fm[w_al].sum()) if len(w_al) else 0

                assert h_recalc == int(mj["success"]) and fa_recalc == int(mj["false_alarms"]), (

                    "aggregate per-fold hit/FA tie-out vs modes JSON FAILED", sub, st["p"], st["heldout"], mode,

                    h_recalc, int(mj["success"]), fa_recalc, int(mj["false_alarms"]))

                fr_list.append({

                    "p": st["p"], "L": st["L"], "times": times, "w_al": w_al,

                    "metrics": [{

                        "key": "main", "cn": f"RepNet {mode} Sn（th=0.5 聚合后处理）",

                        "hit_mask": hm, "fa_mask": fm, "obs_hit": int(mj["success"]), "obs_fa": int(mj["false_alarms"]),

                        "fa_hours": fh, "stat": "micro",

                    }],

                })

            a_ref = agg_j[mode]

            assert sum(r["metrics"][0]["obs_hit"] for r in fr_list) == int(a_ref["predicted"])

            assert sum(r["metrics"][0]["obs_fa"] for r in fr_list) == int(a_ref["false_alarms"])

            assert abs(sum(r["metrics"][0]["obs_hit"] for r in fr_list) / 93.0 - float(a_ref["sensitivity"])) < 1e-12

            jid = f"REP_AGG_{tag}_{mode}"

            lbl = f"RepNet {tag} 默认聚合后处理（{mode}, th=0.5）"

            t_note = (f"{sub} {mode}: 逐折命中与逐折误报同 modes JSON 完全一致 93/93（汇总命中率/FPR 同 patient_aggregate.json 一致）；"

                      f"npz 重算原始报警时间戳列表与内存记录逐点相同折数 {n_al_exact}/93；循环平移以 npz 复算报警窗口序列为平移对象、逐折指标对账为准。")

            print(f"[tie-out provenance] {t_note}", flush=True)

            job = build_point_job(jid, "RepNet", lbl, fr_list, [])

            job["tieout_note"] = t_note

            job["patch_targets"] = [{

                "table_caption_prefix": cap37, "row_key_substr": row_prefix, "row_col1_equals": mode,

                "col_header": "随机p(fold/pat)", "new_text": "__PP__", "job_id": jid,

            }]

            jobs.append(job)



    sweep_specs = [

        ("repnet_patient_runs", "原协议", "表 3-7 ", "原协议主结果固化", "REP_SWEEP_ORIG", None),

        ("repnet_patient_runs_strict_v2", "strict", "表 3-7 ", "strict_v2 主结果固化", "REP_SWEEP_STRICT", None),

        ("repnet_patient_runs_w8", "宽度窄（原协议）", "表 A-19 ", "窄 8/16/32（原协议）", "REP_W8_ORIG", "表 A-19"),

        ("repnet_patient_runs_w32", "宽度宽（原协议）", "表 A-19 ", "宽 32/64/128（原协议）", "REP_W32_ORIG", "表 A-19"),

        ("repnet_patient_runs_strict_w8", "宽度窄（strict）", "表 A-19 ", "窄 8/16/32（strict）", "REP_W8_STRICT", "表 A-19"),

        ("repnet_patient_runs_strict_w32", "宽度宽（strict）", "表 A-19 ", "宽 32/64/128（strict）", "REP_W32_STRICT", "表 A-19"),

    ]

    for sub, tag, cap_prefix, row_sub, jid, a19 in sweep_specs:

        streams = load_rep_streams(Path(base_dir) / sub, 93, rep_cache)

        jf_rel = f"{sub}/repnet_final_threshold01.json" if sub == "repnet_patient_runs" else f"{sub}/repnet_threshold_0.10.json"

        jf = json.loads(find_rel_file(base_dir, jf_rel).read_text(encoding="utf-8"))

        ov = jf["overall"] if "overall" in jf else jf

        rows_p = jf["patients"] if "patients" in jf else jf["rows"]

        pmap = {}

        for r in rows_p:

            n_pred = r["n_predicted"] if "n_predicted" in r else r["predicted"]

            pmap[r["patient"]] = (int(n_pred), int(r["false_alarms"]), float(r["fpr"]))

        fr_list = []

        for st in streams:

            times, labels = st["times"], st["labels"]

            probs = st["modes"]["mmcd"]

            onset = st["onset"]

            al = sweep_alarms_rep(times, probs, 0.1, 8, 10, refractory=1800.0)

            w_al = np.searchsorted(times, np.array(al, dtype=np.float64)).astype(np.int64)

            hm = (times >= onset - 2100.0) & (times < onset - 300.0)

            fm = (labels == 0) & ~hm

            fh = float(np.sum(labels == 0)) * 15.0 / 3600.0

            fr_list.append({

                "p": st["p"], "L": st["L"], "times": times, "w_al": w_al,

                "metrics": [{

                    "key": "main", "cn": "RepNet sweep mmcd th=0.1 Sn（k8/n10, 30min refr）",

                    "hit_mask": hm, "fa_mask": fm, "obs_hit": int(bool(np.any(hm[w_al]))), "obs_fa": int(fm[w_al].sum()),

                    "fa_hours": fh, "stat": "micro",

                }],

            })

        for p, (n_pred, n_fa, p_fpr) in pmap.items():

            prs = [r["metrics"][0] for r in fr_list if r["p"] == p]

            assert sum(r["obs_hit"] for r in prs) == n_pred and sum(r["obs_fa"] for r in prs) == n_fa, ("sweep per-patient tie failed", sub, p)

            pfpr = float(np.nanmean([(r["obs_fa"] / r["fa_hours"]) if r["fa_hours"] > 0 else np.nan for r in prs]))

            assert abs(pfpr - p_fpr) < 1e-9, ("sweep per-patient fpr formula mismatch", sub, p, pfpr, p_fpr)

        tot_pred = sum(r["metrics"][0]["obs_hit"] for r in fr_list)

        assert tot_pred == int(ov["predicted"]) and int(ov["folds"]) == 93

        fpr_mean_calc = float(np.mean([pmap[p][2] for p in sorted(pmap)]))

        assert abs(fpr_mean_calc - float(ov["fpr_mean"])) < 1e-12

        job = build_point_job(jid, "RepNet", f"RepNet {tag} 固化主结果（mmcd, th=0.1, k8/n10）", fr_list, [])

        job["patch_targets"] = [_patch_entry(cap_prefix, row_sub, "随机p(fold/pat)" if not a19 else "随机p", "__PP__", jid)]

        jobs.append(job)

    return jobs, patch_map







# ==================== Two-stage family builders (module-level factories prevent late binding) ====================



def _prim_metric(key, cn, obs_hit, obs_fa, fh, stat, eval_prim, ref_fn):

    return {

        "key": key, "cn": cn, "stat": stat, "obs_hit": int(obs_hit),

        "obs_fa": (None if obs_fa is None else int(obs_fa)), "fa_hours": float(fh or 0.0),

        "eval_prim": eval_prim, "ref_fn": ref_fn,

    }





def _w_al_from_ts(times, ts_list):

    arr = np.asarray(ts_list, dtype=np.float64)

    w = np.searchsorted(times, arr).astype(np.int64)

    assert len(w) == len(arr)

    if len(w):

        assert np.all(np.abs(times[w] - arr) < 1e-6), "alert timestamp not exact member of window times"

    return w





def _detail_map_with_heldout(base_dir, pd_root_sub, patients_list):

    out = {}

    for pr in patients_list:

        pname = pr["patient"]

        meta_p = json.loads(find_rel_file(Path(base_dir) / pd_root_sub, f"patient_{pname}.json").read_text(encoding="utf-8"))

        h_list = [int(f["heldout"]) for f in meta_p["folds"]]

        assert len(h_list) == len(pr["folds_detail"])

        for h, d in zip(h_list, pr["folds_detail"]):

            assert int(d.get("heldout", h)) == h

            out[(pname, int(d["heldout"]))] = d

    return out





def _in_closed_bisect(sorted_list, lo, hi):

    return (bisect_right(sorted_list, hi) - bisect_left(sorted_list, lo)) > 0





def _make_native_fns(fallback, gate_sec, onset, end, sop, early_win, pr_win, efa_win, held_raw_l, held_fb_l, dt_dpos_l, tmap):

    pred_r_on = fallback in ("prediction", "both")

    det_r_on = fallback in ("detection", "both")  # det_rescue folded in below via argument



    def build(det_rescue_bool):

        def eval_early(P):

            return (np.asarray(P["early"]) > 0), np.asarray(P["efa"], dtype=np.int64)



        def eval_rescue(P):

            eo = np.asarray(P["early"]) > 0

            pr = np.asarray(P["pr"]) > 0 if pred_r_on else np.zeros(len(eo), dtype=bool)

            ro = (~eo) & (pr | np.full(len(eo), bool(det_rescue_bool and det_r_on), dtype=bool))

            return ro, None



        def eval_comb(P):

            hr, _ = eval_rescue(P)

            eo = np.asarray(P["early"]) > 0

            return (eo | hr), None



        def ref_early(ts_2d):

            hs, fs = [], []

            for row_t in ts_2d:

                pre_a = [t for t in row_t if onset - sop <= t < onset]

                eo = False

                for t in pre_a:

                    if _in_closed_bisect(held_raw_l, max(t, onset), min(t + gate_sec, end)):

                        eo = True

                        break

                ef = 0

                for t in row_t:

                    if onset - sop <= t < onset or tmap.get(float(t), -1) != 0:

                        continue

                    if _in_closed_bisect(dt_dpos_l, float(t), float(t) + gate_sec):

                        ef += 1

                hs.append(eo)

                fs.append(ef)

            return np.array(hs, dtype=bool), np.array(fs, dtype=np.int64)



        def ref_rescue(ts_2d):

            hs = []

            for row_t in ts_2d:

                pre_a = [t for t in row_t if onset - sop <= t < onset]

                eo = False

                for t in pre_a:

                    if _in_closed_bisect(held_raw_l, max(t, onset), min(t + gate_sec, end)):

                        eo = True

                        break

                pr_ok = False

                if pred_r_on:

                    for t in row_t:

                        if onset <= t <= end and _in_closed_bisect(held_fb_l, max(t, onset), min(t + gate_sec, end)):

                            pr_ok = True

                            break

                hs.append(bool((not eo) and (pr_ok or (det_rescue_bool and det_r_on))))

            return np.array(hs, dtype=bool), None



        def ref_comb(ts_2d):

            hs = []

            for row_t in ts_2d:

                pre_a = [t for t in row_t if onset - sop <= t < onset]

                eo = False

                for t in pre_a:

                    if _in_closed_bisect(held_raw_l, max(t, onset), min(t + gate_sec, end)):

                        eo = True

                        break

                pr_ok = False

                if pred_r_on:

                    for t in row_t:

                        if onset <= t <= end and _in_closed_bisect(held_fb_l, max(t, onset), min(t + gate_sec, end)):

                            pr_ok = True

                            break

                ro = (not eo) and (pr_ok or (det_rescue_bool and det_r_on))

                hs.append(bool(eo or ro))

            return np.array(hs, dtype=bool), None



        return {

            "early": (eval_early, ref_early),

            "rescue": (eval_rescue, ref_rescue),

            "combined": (eval_comb, ref_comb),

        }

    return build





def build_native_pd_jobs(base_dir, pd_cache):

    jobs = []

    streams = load_pd_streams(Path(base_dir) / "pdnet_runs", 101, pd_cache)

    json_names = [

        ("pdnet_native_two_stage_none.json", "NAT_NONE"),

        ("pdnet_native_two_stage_both_corrected.json", "NAT_BOTH_C"),

        ("pdnet_native_two_stage_gated_corrected.json", "NAT_GATE_C"),

    ]

    for rel_name, tag in json_names:

        j = json.loads(find_rel_file(base_dir, rel_name).read_text(encoding="utf-8"))

        dmap = _detail_map_with_heldout(base_dir, "pdnet_runs", j["patients"])

        fallback = str(j["fallback"])

        det_pt = float(j["det_prob_threshold"])

        det_mw = int(j["det_min_windows"])

        gate_sec = 3900.0

        fold_recs = []

        for st in streams:

            times, pred, det, alab, ictal = st["times"], st["pred"], st["det"], st["auc_labels"], st["is_ictal"]

            onset, end, sop = st["onset"], st["end"], st["sop"]

            L = st["L"]

            pal = pd_alarms_q(times, pred, 0.5, 9, 15)

            w_al = _w_al_from_ts(times, pal)

            cls = det.argmax(axis=1)

            dpos_raw = (cls >= 4) & (cls <= 6)

            dprob = det[:, 4:7].max(axis=1)

            dpos_fb = dpos_raw & (dprob >= det_pt)

            dt = times

            held_raw = dt[(dt >= onset) & (dt <= end) & dpos_raw]

            held_fb_times = dt[(dt >= onset) & (dt <= end) & dpos_fb]

            fallback_events = []

            for a, b in group_events_pd(dt, dpos_fb, 2.0, 30.0):

                inside = (dt >= a) & (dt <= b)

                if int(np.sum(inside)) >= det_mw:

                    fallback_events.append((a, b))

            held_fb = [(a, b) for a, b in fallback_events if b >= onset and a <= end]

            det_rescue = bool(held_fb)

            fb_false = 0

            if fallback in ("detection", "both"):

                for a, b in fallback_events:

                    inside = (dt >= a) & (dt <= b)

                    if not np.any(inside & ictal):

                        fb_false += 1

            in_pre = (times >= onset - sop) & (times < onset)

            in_ict = (times >= onset) & (times <= end)

            early_win = in_pre & (count_in_closed_intervals(held_raw, np.maximum(times, onset), np.minimum(times + gate_sec, end)) > 0)

            pr_win = in_ict & (count_in_closed_intervals(held_fb_times, np.maximum(times, onset), np.minimum(times + gate_sec, end)) > 0)

            dt_dpos = dt[dpos_raw]

            efa_win = (~in_pre) & (alab == 0) & (count_in_closed_intervals(dt_dpos, times, times + gate_sec) > 0)



            factory = _make_native_fns(fallback, gate_sec, onset, end, sop, early_win, pr_win, efa_win,

                                      held_raw.tolist(), held_fb_times.tolist(), dt_dpos.tolist(), dict(zip(times.tolist(), alab.tolist())))

            fns = factory(det_rescue)

            fdref = dmap[(st["p"], int(st["heldout"]))]

            assert abs(sop - float(fdref["sop"])) < 1e-6 and fb_false == int(fdref["fallback_false"])

            pred_h = float(np.sum(alab == 0)) * 2.0 / 3600.0

            assert abs(pred_h - float(fdref["pred_hours"])) < 1e-6

            comb_obs = int(bool(fdref["early_success"]) or bool(fdref["rescue_success"]))

            assert int(fdref["early_success"]) + int(fdref["rescue_success"]) == comb_obs

            metrics = [

                _prim_metric("early", f"原生 {fallback}/p{det_pt:g} Early Sn", fdref["early_success"], fdref["early_false"], pred_h, "micro", *fns["early"]),

                _prim_metric("rescue", f"原生 {fallback}/p{det_pt:g} Rescue Sn", fdref["rescue_success"], None, 0.0, "micro", *fns["rescue"]),

                _prim_metric("combined", f"原生 {fallback}/p{det_pt:g} Combined Sn", comb_obs, None, 0.0, "micro", *fns["combined"]),

            ]

            fold_recs.append({"p": st["p"], "L": L, "times": times, "w_al": w_al,

                              "prim_masks": {"early": early_win, "pr": pr_win, "efa": efa_win}, "metrics": metrics})

        for mi, jkey in ((0, "early_sn"), (1, "rescue_sn"), (2, "combined_sn")):

            obs_h_sum = sum(int(fr["metrics"][mi]["obs_hit"]) for fr in fold_recs)

            assert abs(obs_h_sum / 101.0 - float(j[jkey])) < 1e-12

        ef_sum = sum(int(fr["metrics"][0]["obs_fa"]) for fr in fold_recs)

        assert ef_sum == int(j["early_false"])

        job = build_point_job(f"PD_NAT_{tag}", "PD原生门控", f"PDNet 原生回放 {tag}（fallback={fallback}, det_p={det_pt:g}, minW={det_mw}）", fold_recs)

        jobs.append(job)

    return jobs





def _make_fixed_het_fns(gate_sec, onset, end, sop, in_pre, early_cand, s1_false_win, acc_fa_win, held_det_l, dt_pos_l, tmap):

    def eval_s1(P):

        return (np.asarray(P["s1"]) > 0), np.asarray(P["s1fa"], dtype=np.int64)



    def eval_two(P):

        return (np.asarray(P["two"]) > 0), np.asarray(P["tfa"], dtype=np.int64)



    def ref_s1(ts_2d):

        hs, fs = [], []

        for row_t in ts_2d:

            pre_alarms = [t for t in row_t if onset - sop <= t < onset]

            s1f = sum(1 for t in row_t if not (onset - sop <= t < onset) and tmap.get(float(t), -1) == 0)

            hs.append(bool(pre_alarms))

            fs.append(s1f)

        return np.array(hs, dtype=bool), np.array(fs, dtype=np.int64)



    def ref_two(ts_2d):

        hs, fs = [], []

        for row_t in ts_2d:

            pre_alarms = [t for t in row_t if onset - sop <= t < onset]

            both_ok = False

            for t in pre_alarms:

                if _in_closed_bisect(held_det_l, max(t, onset), min(t + gate_sec, end)):

                    both_ok = True

                    break

            af = 0

            for t in row_t:

                if onset - sop <= t < onset or tmap.get(float(t), -1) != 0:

                    continue

                if _in_closed_bisect(dt_pos_l, float(t), float(t) + gate_sec):

                    af += 1

            hs.append(both_ok)

            fs.append(af)

        return np.array(hs, dtype=bool), np.array(fs, dtype=np.int64)



    return {"stage1": (eval_s1, ref_s1), "two_stage": (eval_two, ref_two)}





def _build_common_pair_contexts(base_dir, rep_sub, pd_sub, rep_cache, pd_cache):

    rep_streams = load_rep_streams(Path(base_dir) / rep_sub, 93, rep_cache)

    pd_streams = load_pd_streams(Path(base_dir) / pd_sub, 101, pd_cache)

    rep_by_p, pd_by_p = {}, {}

    for st in rep_streams:

        rep_by_p.setdefault(st["p"], {})[int(st["heldout"])] = st

    for st in pd_streams:

        pd_by_p.setdefault(st["p"], {})[int(st["heldout"])] = st

    return rep_by_p, pd_by_p





# ==================== 方案 A 异构 fallback & confidence main working point builders ====================



def _make_fb_fns(fallback, gate_sec, onset, end, sop, early_win, pr_win, efa_win, held_raw_l, held_fb_l, dt_dpos_l, tmap, det_rescue_bool):

    pred_r_on = fallback in ("prediction", "both")

    det_r_on = det_rescue_bool and (fallback in ("detection", "both"))



    def eval_early(P):

        return (np.asarray(P["early"]) > 0), np.asarray(P["efa"], dtype=np.int64)



    def eval_rescue(P):

        eo = np.asarray(P["early"]) > 0

        pr = np.asarray(P["pr"]) > 0 if pred_r_on else np.zeros(len(eo), dtype=bool)

        ro = (~eo) & (pr | np.full(len(eo), det_r_on, dtype=bool))

        return ro, None



    def eval_comb(P):

        hr, _ = eval_rescue(P)

        eo = np.asarray(P["early"]) > 0

        return (eo | hr), None



    def ref_early(ts_2d):

        hs, fs = [], []

        for row_t in ts_2d:

            pre_a = [t for t in row_t if onset - sop <= t < onset]

            eo = False

            for t in pre_a:

                if _in_closed_bisect(held_raw_l, max(t, onset), min(t + gate_sec, end)):

                    eo = True

                    break

            ef = 0

            for t in row_t:

                if onset - sop <= t < onset or tmap.get(float(t), -1) != 0:

                    continue

                if _in_closed_bisect(dt_dpos_l, float(t), float(t) + gate_sec):

                    ef += 1

            hs.append(eo)

            fs.append(ef)

        return np.array(hs, dtype=bool), np.array(fs, dtype=np.int64)



    def ref_rescue(ts_2d):

        hs = []

        for row_t in ts_2d:

            pre_a = [t for t in row_t if onset - sop <= t < onset]

            eo = False

            for t in pre_a:

                if _in_closed_bisect(held_raw_l, max(t, onset), min(t + gate_sec, end)):

                    eo = True

                    break

            pr_ok = False

            if pred_r_on:

                for t in row_t:

                    if onset <= t <= end and _in_closed_bisect(held_fb_l, max(t, onset), min(t + gate_sec, end)):

                        pr_ok = True

                        break

            hs.append(bool((not eo) and (pr_ok or det_r_on)))

        return np.array(hs, dtype=bool), None



    def ref_comb(ts_2d):

        hs = []

        for row_t in ts_2d:

            pre_a = [t for t in row_t if onset - sop <= t < onset]

            eo = False

            for t in pre_a:

                if _in_closed_bisect(held_raw_l, max(t, onset), min(t + gate_sec, end)):

                    eo = True

                    break

            pr_ok = False

            if pred_r_on:

                for t in row_t:

                    if onset <= t <= end and _in_closed_bisect(held_fb_l, max(t, onset), min(t + gate_sec, end)):

                        pr_ok = True

                        break

            ro = (not eo) and (pr_ok or det_r_on)

            hs.append(bool(eo or ro))

        return np.array(hs, dtype=bool), None



    return {"early": (eval_early, ref_early), "rescue": (eval_rescue, ref_rescue), "combined": (eval_comb, ref_comb)}





def _make_conf_fns(onset, end, sop, in_pre, both_ok_win, s1_false_win, acc_fa_win, held_det_l, dt_pos_l, tmap, rt_l, act, gate_arr):

    def eval_s1(P):

        return (np.asarray(P["s1"]) > 0), np.asarray(P["s1fa"], dtype=np.int64)



    def eval_two(P):

        return (np.asarray(P["two"]) > 0), np.asarray(P["tfa"], dtype=np.int64)



    def ref_s1(ts_2d):

        hs, fs = [], []

        for row_t in ts_2d:

            pre_alarms = [t for t in row_t if onset - sop <= t < onset]

            s1f = sum(1 for t in row_t if not (onset - sop <= t < onset) and tmap.get(float(t), -1) == 0)

            hs.append(bool(pre_alarms))

            fs.append(s1f)

        return np.array(hs, dtype=bool), np.array(fs, dtype=np.int64)



    def ref_two(ts_2d):

        hs, fs = [], []

        for row_t in ts_2d:

            pre_alarms = [t for t in row_t if onset - sop <= t < onset]

            both_ok = False

            for t in pre_alarms:

                idx = bisect_left(rt_l, float(t))

                assert 0 <= idx < len(rt_l) and abs(rt_l[idx] - float(t)) < 1e-5

                if not bool(act[idx]):

                    continue

                lo = max(float(t), onset)

                hi = min(float(t) + float(gate_arr[idx]), end)

                if _in_closed_bisect(held_det_l, lo, hi):

                    both_ok = True

                    break

            af = 0

            for t in row_t:

                if onset - sop <= t < onset or tmap.get(float(t), -1) != 0:

                    continue

                idx = bisect_left(rt_l, float(t))

                assert 0 <= idx < len(rt_l) and abs(rt_l[idx] - float(t)) < 1e-5

                if not bool(act[idx]):

                    continue

                if _in_closed_bisect(dt_pos_l, float(t), float(t) + float(gate_arr[idx])):

                    af += 1

            hs.append(both_ok)

            fs.append(af)

        return np.array(hs, dtype=bool), np.array(fs, dtype=np.int64)



    return {"stage1": (eval_s1, ref_s1), "two_stage": (eval_two, ref_two)}





# ==================== 方案 A 异构主要工作点：JSON sop 固定 + 全折指标对账参数搜索 + 多等价流保守 MC ====================

HET_MAX_STREAMS_MC = 8


def kofn_fast(times, probs, thr, k, n, refr):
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


def _count_cl_arr(arr, lo_arr, hi_arr):
    if len(arr) == 0:
        return np.zeros(np.shape(lo_arr), dtype=np.int64)
    return np.searchsorted(arr, hi_arr, side="right") - np.searchsorted(arr, lo_arr, side="left")


def _same_float_tol(a, b, tol=1e-4):
    a, b = float(a), float(b)
    an, bn = math.isnan(a), math.isnan(b)
    if an or bn:
        return an and bn
    return abs(a - b) <= tol


def _merge_seconds_lit(intervals):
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


def _het_stage1_cands(kind, fine=False):
    if not fine:
        thrs = sorted({0.1, 0.05, 0.08, 0.12, 0.15, 0.2, 0.25, 0.3} | {round(0.01 * i, 4) for i in range(1, 61)})
        kns = [(8, 10), (9, 15)]
        refrs = [1800.0, 0.0]
        modes = ["mmcd"] if kind == "fb" else ["mmcd", "mcd", "base"]
    else:
        thrs = sorted({round(0.005 * i, 4) for i in range(1, 200)} | {0.1, 0.08, 0.12, 0.15, 0.2, 0.25, 0.3, 0.5})
        kns = [(8, 10), (9, 15), (7, 10), (6, 10)]
        refrs = [1800.0, 0.0, 3600.0, 900.0, 600.0, 300.0]
        modes = ["mmcd", "mcd", "base"]
    cands = [(m, float(t), int(k), int(n), float(r)) for (k, n) in kns for r in refrs for m in modes for t in thrs]
    cands.sort(key=lambda c: (0 if c[0] == "mmcd" else 1, 0 if (c[2], c[3]) == (8, 10) else 1,
                              0 if c[4] == 1800.0 else 1, abs(c[1] - 0.1)))
    return cands


def _w_map_from_cand_fast(rep_by_p, pk_all, mode, thr, k, n, refr):
    w_map = {}
    for pk in pk_all:
        st_r = rep_by_p[pk[0]][pk[1]]
        rt = st_r["times"]
        al = kofn_fast(rt, st_r["modes"][mode], thr, k, n, refr)
        w_map[pk] = np.searchsorted(rt, al).astype(np.int64) if len(al) else np.empty(0, dtype=np.int64)
    return w_map


def _assert_wmap_matches_sweep_for_groups(eval_groups, rep_by_p, pk_all):
    for g in eval_groups:
        pd_dict = g["param"]
        w_sweep = _w_map_from_cand_sweep(rep_by_p, pk_all, pd_dict["mode"], float(pd_dict["threshold"]), int(pd_dict["k"]), int(pd_dict["n"]), float(pd_dict["refractory"]))
        for pk in pk_all:
            assert np.array_equal(np.asarray(g["w_map"][pk], dtype=np.int64), np.asarray(w_sweep[pk], dtype=np.int64)), ("kofn_fast w_map != sweep_alarms_rep w_map on eval group", pk, pd_dict)


def _w_map_from_cand_sweep(rep_by_p, pk_all, mode, thr, k, n, refr):
    w_map = {}
    for pk in pk_all:
        st_r = rep_by_p[pk[0]][pk[1]]
        rt = st_r["times"]
        al = sweep_alarms_rep(rt, st_r["modes"][mode], thr, k, n, refractory=refr)
        w = _w_al_from_ts(rt, al) if len(al) else np.empty(0, dtype=np.int64)
        w_map[pk] = w
    return w_map


def _wal_fp(w_map, pk_all):
    h = hashlib.sha256()
    for pk in pk_all:
        arr = np.asarray(w_map[pk], dtype=np.int64)
        h.update(np.array([len(arr)], dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(arr, dtype=np.int64).tobytes())
    return h.hexdigest()


def _het_pair_maps(base_dir, rep_sub, pd_sub, rep_cache, pd_cache):
    rep_by_p, pd_by_p = _build_common_pair_contexts(base_dir, rep_sub, pd_sub, rep_cache, pd_cache)
    return rep_by_p, pd_by_p


def _order_groups_and_meta(passing_params, passing_wmaps, pk_all, extra_meta):
    groups = {}
    for pd_dict, w_map in zip(passing_params, passing_wmaps):
        fp = _wal_fp(w_map, pk_all)
        groups.setdefault(fp, {"param": pd_dict, "w_map": w_map, "params": []})["params"].append(pd_dict)
    assert groups, "empty groups"
    # Locate group of passing_params[0] (default-first candidate order)
    first_fp = _wal_fp(passing_wmaps[0], pk_all)
    gl = list(groups.values())
    # Re-select group dicts cleanly by fingerprint identity
    first_g = groups[first_fp]
    other_gs = sorted([g for fp, g in groups.items() if fp != first_fp], key=lambda g: repr(g["param"]))
    ordered = [first_g] + other_gs
    n_total_groups = len(ordered)
    n_mc = min(HET_MAX_STREAMS_MC, n_total_groups)
    eval_groups = ordered[:n_mc]
    meta = dict(extra_meta)
    meta.update({
        "found": True,
        "n_passing_param_tuples": len(passing_params),
        "n_distinct_wal_streams_total": n_total_groups,
        "n_streams_mc_evaluated": n_mc,
        "stream_mc_capped": bool(n_total_groups > n_mc),
        "preferred_param": passing_params[0],
        "distinct_wal_group_sizes_top": sorted([len(g["params"]) for g in ordered], reverse=True)[:20],
    })
    return eval_groups, meta


def _assert_kofn_fast_eq_sweep(rep_by_p, pk_first, mode_list):
    for mode in mode_list:
        for (thr, k, n, refr) in ((0.1, 8, 10, 1800.0), (0.05, 9, 15, 1800.0), (0.2, 7, 10, 0.0)):
            for pk in pk_first:
                st_r = rep_by_p[pk[0]][pk[1]]
                a = kofn_fast(st_r["times"], st_r["modes"][mode], thr, k, n, refr).tolist()
                b = sweep_alarms_rep(st_r["times"], st_r["modes"][mode], thr, k, n, refractory=refr)
                assert a == b, ("kofn_fast != sweep_alarms_rep on real npz", pk, mode, thr, k, n, refr)


def _make_group_job_builder_fixed(tag, label_cn, j, rep_by_p, pd_by_p, dmap, keys_by_p, gate_sec, mkeys):
    def build_one(job_id, family, w_map):
        fold_recs = []
        for pname in j["common_patients"]:
            for k in keys_by_p[pname]:
                st_r, st_p = rep_by_p[pname][k], pd_by_p[pname][k]
                rt, rl = st_r["times"], st_r["labels"]
                w_al = np.asarray(w_map[(pname, k)], dtype=np.int64)
                assert w_al.ndim == 1 and (len(w_al) == 0 or np.all(np.diff(w_al) > 0))
                onset, end = float(st_r["onset"]), float(st_r["end"])
                assert abs(float(st_p["onset"]) - onset) < 1e-6
                fdref = dmap[(pname, k)]
                sop = float(fdref["sop"])
                dt_times, det = st_p["times"], st_p["det"]
                cls = det.argmax(axis=1)
                det_pos = (cls >= 4) & (cls <= 6)
                held_det = dt_times[(dt_times >= onset) & (dt_times <= end) & det_pos]
                in_pre = (rt >= onset - sop) & (rt < onset)
                early_cand = in_pre & (count_in_closed_intervals(held_det, np.maximum(rt, onset), np.minimum(rt + gate_sec, end)) > 0)
                dt_pos_ts = dt_times[det_pos]
                s1_false_win = (~in_pre) & (rl == 0)
                acc_fa_win = s1_false_win & (count_in_closed_intervals(dt_pos_ts, rt, rt + gate_sec) > 0)
                ih = float(np.sum(rl == 0)) * 15.0 / 3600.0
                assert abs(ih - float(fdref["interictal_hours"])) < 1e-6
                fns = _make_fixed_het_fns(gate_sec, onset, end, sop, in_pre, early_cand, s1_false_win, acc_fa_win,
                                          held_det.tolist(), dt_pos_ts.tolist(), dict(zip(rt.tolist(), rl.tolist())))
                metrics = [
                    _prim_metric("stage1", f"{tag} 第一级 RepNet Sn", fdref["stage1_success"], fdref["stage1_false_alarms"], ih, "micro", *fns["stage1"]),
                    _prim_metric("two_stage", f"{tag} 固定门控 two-stage Sn", fdref["two_stage_success"], fdref["accepted_false_alarms"], ih, "micro", *fns["two_stage"]),
                ]
                fold_recs.append({"p": pname, "L": len(rt), "times": rt, "w_al": w_al,
                                  "prim_masks": {"s1": in_pre, "two": early_cand, "s1fa": s1_false_win, "tfa": acc_fa_win},
                                  "metrics": metrics})
        nf = len(fold_recs)
        assert nf == int(j["folds"])
        for mi, skey, fkey, frkey in ((0, "stage1_sn", "stage1_false_alarms", "stage1_fpr"), (1, "two_stage_sn", "accepted_false_alarms", "two_stage_fpr")):
            h_s = sum(int(fr["metrics"][mi]["obs_hit"]) for fr in fold_recs)
            fa_s = sum(int(fr["metrics"][mi]["obs_fa"]) for fr in fold_recs)
            ih_s = sum(float(fr["metrics"][mi]["fa_hours"]) for fr in fold_recs)
            assert abs(h_s / float(nf) - float(j[skey])) < 1e-12 and fa_s == int(j[fkey]) and abs(fa_s / ih_s - float(j[frkey])) < 1e-12
        return build_point_job(job_id, family, label_cn, fold_recs)
    return build_one


def _make_group_job_builder_fb(tag, label_cn, j, rep_by_p, pd_by_p, dmap, keys_by_p, gate_sec):
    fallback = str(j["fallback"])

    def build_one(job_id, family, param_d, w_map):
        det_pt, det_mw, gp_th = float(param_d["det_prob_threshold"]), int(param_d["det_min_windows"]), float(param_d["gate_pred_threshold"])
        egap, refr_ev = float(param_d["event_gap"]), float(param_d["det_refractory"])
        fold_recs = []
        for pname in j["common_patients"]:
            for k in keys_by_p[pname]:
                st_r, st_p = rep_by_p[pname][k], pd_by_p[pname][k]
                rt, rl = st_r["times"], st_r["labels"]
                rp_mmcd = st_r["modes"]["mmcd"]
                w_al = np.asarray(w_map[(pname, k)], dtype=np.int64)
                assert w_al.ndim == 1 and (len(w_al) == 0 or np.all(np.diff(w_al) > 0))
                onset, end = float(st_r["onset"]), float(st_r["end"])
                sop = float(dmap[(pname, k)]["sop"])
                dt_times, det = st_p["times"], st_p["det"]
                is_ictal = st_p["is_ictal"]
                dpos_raw = (det.argmax(axis=1) >= 4) & (det.argmax(axis=1) <= 6)
                det_prob = det[:, 4:7].max(axis=1)
                if gp_th > 0:
                    jj = np.searchsorted(rt, dt_times, side="right") - 1
                    rep_at_det = np.where(jj >= 0, rp_mmcd[np.clip(jj, 0, len(rp_mmcd) - 1)], 0.0)
                    pred_gate = rep_at_det >= gp_th
                else:
                    pred_gate = np.ones(len(dt_times), dtype=bool)
                det_fb = dpos_raw & (det_prob >= det_pt) & pred_gate
                held_det_raw = dt_times[(dt_times >= onset) & (dt_times <= end) & dpos_raw]
                held_det_fb = dt_times[(dt_times >= onset) & (dt_times <= end) & det_fb]
                fallback_events = []
                for a, b in group_events_pd(dt_times, det_fb, egap, refr_ev):
                    inside = (dt_times >= a) & (dt_times <= b)
                    if int(np.sum(inside)) >= det_mw:
                        fallback_events.append((a, b))
                held_fallback_events = [(a, b) for a, b in fallback_events if b >= onset and a <= end]
                det_rescue = bool(held_fallback_events)
                fallback_false = 0
                if fallback in ("detection", "both"):
                    for a, b in fallback_events:
                        inside = (dt_times >= a) & (dt_times <= b)
                        if not np.any(inside & is_ictal):
                            fallback_false += 1
                in_pre = (rt >= onset - sop) & (rt < onset)
                in_ict = (rt >= onset) & (rt <= end)
                early_win = in_pre & (count_in_closed_intervals(held_det_raw, np.maximum(rt, onset), np.minimum(rt + gate_sec, end)) > 0)
                pr_win = in_ict & (count_in_closed_intervals(held_det_fb, np.maximum(rt, onset), np.minimum(rt + gate_sec, end)) > 0)
                efa_win = (~in_pre) & (rl == 0) & (count_in_closed_intervals(dt_times[dpos_raw], rt, rt + gate_sec) > 0)
                ih = float(np.sum(rl == 0)) * 15.0 / 3600.0
                fdref = dmap[(pname, k)]
                assert abs(ih - float(fdref["inter_hours"])) < 1e-6
                assert fallback_false == int(fdref["fallback_false"])
                fns = _make_fb_fns(fallback, gate_sec, onset, end, sop, early_win, pr_win, efa_win,
                                   held_det_raw.tolist(), held_det_fb.tolist(), dt_times[dpos_raw].tolist(),
                                   dict(zip(rt.tolist(), rl.tolist())), det_rescue)
                comb_obs = int(bool(fdref["early_success"]) or bool(fdref["rescue_success"]))
                metrics = [
                    _prim_metric("early", f"{tag} Early Sn", fdref["early_success"], fdref["early_false"], ih, "micro", *fns["early"]),
                    _prim_metric("rescue", f"{tag} Rescue Sn", fdref["rescue_success"], None, 0.0, "micro", *fns["rescue"]),
                    _prim_metric("combined", f"{tag} Combined Sn", comb_obs, None, 0.0, "micro", *fns["combined"]),
                ]
                fold_recs.append({"p": pname, "L": len(rt), "times": rt, "w_al": w_al,
                                  "prim_masks": {"early": early_win, "pr": pr_win, "efa": efa_win}, "metrics": metrics})
        nf = len(fold_recs)
        assert nf == int(j["folds"])
        for mi, skey in ((0, "early_sn"), (1, "rescue_sn"), (2, "combined_sn")):
            hs = sum(int(fr["metrics"][mi]["obs_hit"]) for fr in fold_recs)
            assert abs(hs / float(nf) - float(j[skey])) < 1e-12
        fas = sum(int(fr["metrics"][0]["obs_fa"]) for fr in fold_recs)
        ih_s = sum(float(fr["metrics"][0]["fa_hours"]) for fr in fold_recs)
        assert fas == int(j["early_false"]) and abs(fas / ih_s - float(j["early_fpr"])) < 1e-9
        assert abs(int(j["fallback_false"]) / ih_s - float(j["fallback_fpr"])) < 1e-9
        return build_point_job(job_id, family, label_cn, fold_recs)
    return build_one


def _make_group_job_builder_conf(tag, label_cn, j, rep_by_p, pd_by_p, dmap, keys_by_p):
    gate_min, gate_max = float(j["gate_min"]), float(j["gate_max"])
    conf_thr, uw = float(j["confidence_threshold"]), float(j["unc_weight"])

    def build_one(job_id, family, param_d, w_map):
        mode = param_d["mode"]
        fold_recs = []
        for pname in j["common_patients"]:
            for k in keys_by_p[pname]:
                st_r, st_p = rep_by_p[pname][k], pd_by_p[pname][k]
                rt, rl = st_r["times"], st_r["labels"]
                w_al = np.asarray(w_map[(pname, k)], dtype=np.int64)
                assert w_al.ndim == 1 and (len(w_al) == 0 or np.all(np.diff(w_al) > 0))
                onset, end = float(st_r["onset"]), float(st_r["end"])
                sop = float(dmap[(pname, k)]["sop"])
                dt_times, det = st_p["times"], st_p["det"]
                det_pos = (det.argmax(axis=1) >= 4) & (det.argmax(axis=1) <= 6)
                held_det = dt_times[(dt_times >= onset) & (dt_times <= end) & det_pos]
                act, gate = gate_arrays_for_adaptive(st_r["modes"][mode], st_r["modes"]["base"], st_r["modes"]["mcd"], st_r["modes"]["mmcd"], sop, conf_thr, uw, gate_min, gate_max)
                in_pre = (rt >= onset - sop) & (rt < onset)
                conf_ok = act & (count_in_closed_intervals(held_det, np.maximum(rt, onset), np.minimum(rt + gate, end)) > 0)
                both_ok_win = in_pre & conf_ok
                s1_false_win = (~in_pre) & (rl == 0)
                dt_pos_ts = dt_times[det_pos]
                acc_fa_win = s1_false_win & act & (count_in_closed_intervals(dt_pos_ts, rt, rt + gate) > 0)
                ih = float(np.sum(rl == 0)) * 15.0 / 3600.0
                fdref = dmap[(pname, k)]
                assert abs(ih - float(fdref["interictal_hours"])) < 1e-6
                assert int(act[w_al].sum()) == int(fdref["triggered"]) and len(w_al) == int(fdref["alarms"])
                det_ivs = [(float(rt[w]), float(min(rt[w] + gate[w], len(dt_times) * 2.0))) for w in w_al if bool(act[w])]
                assert abs(_merge_seconds_lit(det_ivs) - float(fdref["detector_seconds"])) < 1e-3
                fns = _make_conf_fns(onset, end, sop, in_pre, both_ok_win, s1_false_win, acc_fa_win,
                                     held_det.tolist(), dt_pos_ts.tolist(), dict(zip(rt.tolist(), rl.tolist())),
                                     rt.tolist(), act, gate)
                metrics = [
                    _prim_metric("two_stage", f"置信度门控 c={conf_thr:g}, uw={uw:g} two-stage Sn", fdref["two_stage_success"], fdref["accepted_false_alarms"], ih, "micro", *fns["two_stage"]),
                    _prim_metric("stage1", "置信度门控第一级 Sn（门开前报警）", fdref["stage1_success"], fdref["stage1_false_alarms"], ih, "micro", *fns["stage1"]),
                ]
                fold_recs.append({"p": pname, "L": len(rt), "times": rt, "w_al": w_al,
                                  "prim_masks": {"s1": in_pre, "two": both_ok_win, "s1fa": s1_false_win, "tfa": acc_fa_win},
                                  "metrics": metrics})
        assert len(fold_recs) == int(j["folds"])
        for mi, skey, fkey in ((0, "two_stage_sn", "accepted_false_alarms"), (1, "stage1_sn", "stage1_false_alarms")):
            h_s = sum(int(fr["metrics"][mi]["obs_hit"]) for fr in fold_recs)
            fa_s = sum(int(fr["metrics"][mi]["obs_fa"]) for fr in fold_recs)
            assert abs(h_s / float(len(fold_recs)) - float(j[skey])) < 1e-12 and fa_s == int(j[fkey])
        job = build_point_job(job_id, family, label_cn, fold_recs)
        job["tieout_note"] = f"{tag} 异构第一级流参数 {param_d}，JSON sop 固定目标窗，s=0 与多随机位移独立字面参考全折对账通过"
        return job
    return build_one


def _package_groups_into_jobs(tag, label_cn, eval_groups, group_builder, param_pass=False, base_fold_note=None):
    jobs = []
    for gi, g in enumerate(eval_groups):
        jid = tag if gi == 0 else f"{tag}__S{gi}"
        fam = "方案A异构" if gi == 0 else "方案A异构等价流"
        lab = label_cn if gi == 0 else f"{label_cn} [等价报警流#{gi}]"
        if param_pass:
            jb = group_builder(jid, fam, g["param"], g["w_map"])
        else:
            jb = group_builder(jid, fam, g["w_map"])
        note = f"{tag} 报警流组#{gi}（代表参数 {g['param']}）；sop 取自 JSON folds_detail.sop"
        jb["tieout_note"] = (jb.get("tieout_note") + "；" if jb.get("tieout_note") else "") + note
        jobs.append(jb)
    mkeys = list(jobs[0]["fold_recs"][0]["metrics"][i]["key"] for i in range(len(jobs[0]["fold_recs"][0]["metrics"])))
    mkeys = sorted(set(mkeys))
    meta_extra = {
        "tag": tag, "label_cn": label_cn, "mkeys": mkeys,
        "job_ids_mc": [j["job_id"] for j in jobs],
    }
    return jobs, meta_extra


def build_het_fixed_jobs(base_dir, rep_cache, pd_cache):
    primary_jobs, alt_jobs, metas = [], [], []
    for rel_json, tag in (("two_stage_results.json", "HET_FIX_ORIG"), ("two_stage_results_strict.json", "HET_FIX_STRICT")):
        t0 = time.time()
        j = json.loads(find_rel_file(base_dir, rel_json).read_text(encoding="utf-8"))
        rep_sub = Path(j["repnet_root"]).name
        pd_sub = Path(j["pdnet_root"]).name
        gate_sec = float(j["gate_sec"])
        rep_by_p, pd_by_p = _het_pair_maps(base_dir, rep_sub, pd_sub, rep_cache, pd_cache)
        dmap, keys_by_p = {}, {}
        for pr in j["patients"]:
            p = pr["patient"]
            keys_by_p[p] = sorted(int(d["heldout"]) for d in pr["folds_detail"])
            assert keys_by_p[p] == sorted(k for k in rep_by_p[p].keys() if k in pd_by_p.get(p, {})), ("hetero fixed keys != rep/pd intersection", tag, p)
            for d in pr["folds_detail"]:
                dmap[(p, int(d["heldout"]))] = d
        common = list(j["common_patients"])
        pk_first = [(common[0], k) for k in keys_by_p[common[0]]]
        pk_all = [(p, k) for p in common for k in keys_by_p[p]]
        assert len(pk_all) == int(j["folds"])
        _assert_kofn_fast_eq_sweep(rep_by_p, pk_first, ["mmcd", "mcd", "base"])

        base_ctx, mode_aux = {}, {}

        def get_aux(pk, mode):
            key = (pk, mode)
            if key in mode_aux:
                return mode_aux[key]
            c = base_ctx[pk]
            rt, onset, end, held_det = c["rt"], c["onset"], c["end"], c["held_det"]
            hi = np.minimum(rt + gate_sec, end)
            idx = np.searchsorted(held_det, c["lo0"], side="left")
            valid = np.zeros(len(rt), dtype=bool)
            if len(held_det):
                ic = np.minimum(idx, len(held_det) - 1)
                valid = (idx < len(held_det)) & (held_det[ic] <= hi)
                lat_win = np.where(c["in_pre"] & valid, held_det[ic] - onset, np.nan)
            else:
                lat_win = np.full(len(rt), np.nan)
            early_cand = c["in_pre"] & valid
            acc_fa = c["s1_false"] & (_count_cl_arr(c["dt_pos_ts"], rt, rt + gate_sec) > 0)
            aux = (early_cand, lat_win, acc_fa)
            mode_aux[key] = aux
            return aux

        for pk in pk_all:
            p, k = pk
            st_r, st_p, fd = rep_by_p[p][k], pd_by_p[p][k], dmap[pk]
            rt, rl = st_r["times"], st_r["labels"]
            onset, end, sop = float(st_r["onset"]), float(st_r["end"]), float(fd["sop"])
            dt = st_p["times"]
            det = st_p["det"]
            dpos = (det.argmax(axis=1) >= 4) & (det.argmax(axis=1) <= 6)
            held_det = dt[(dt >= onset) & (dt <= end) & dpos]
            ih = float(np.sum(rl == 0)) * 15.0 / 3600.0
            assert abs(ih - float(fd["interictal_hours"])) < 1e-6
            s2_ok = bool(len(held_det) > 0)
            det_lat = float(held_det.min() - onset) if s2_ok else float("nan")
            assert s2_ok == bool(fd["stage2_success"]) and _same_float_tol(det_lat, fd["det_latency"]), ("fixed stage2/det_lat precheck failed", tag, pk)
            base_ctx[pk] = {"rt": rt, "onset": onset, "end": end, "in_pre": (rt >= onset - sop) & (rt < onset),
                            "s1_false": ((rt < onset - sop) | (rt >= onset)) & (rl == 0), "lo0": np.maximum(rt, onset),
                            "held_det": held_det, "dt_pos_ts": dt[dpos], "fd": fd}

        def eval_c(pk, cand):
            mode, thr, k, n, refr = cand
            c = base_ctx[pk]
            al = kofn_fast(c["rt"], rep_by_p[pk[0]][pk[1]]["modes"][mode], thr, k, n, refr)
            w = np.searchsorted(c["rt"], al).astype(np.int64) if len(al) else np.empty(0, dtype=np.int64)
            early_cand, lat_win, acc_fa = get_aux(pk, mode)
            nw = len(w)
            comp = (int(c["in_pre"][w].any()) if nw else 0, int(c["s1_false"][w].sum()) if nw else 0,
                    int(early_cand[w].any()) if nw else 0, int(acc_fa[w].sum()) if nw else 0)
            fd = c["fd"]
            ref = (int(fd["stage1_success"]), int(fd["stage1_false_alarms"]), int(fd["two_stage_success"]), int(fd["accepted_false_alarms"]))
            if comp != ref:
                return None
            lv = lat_win[w] if nw else np.empty(0, dtype=np.float64)
            lv = lv[~np.isnan(lv)]
            tlat = float(lv.min()) if len(lv) else float("nan")
            if not _same_float_tol(tlat, fd["two_stage_latency"]):
                return None
            return w

        passing_params, passing_wmaps = [], []
        used_fine = False
        for fine in (False, True):
            used_fine = fine
            cands = _het_stage1_cands("fixed", fine=fine)
            first_pass = [cand for cand in cands if all(eval_c(pk, cand) is not None for pk in pk_first)]
            for cand in first_pass:
                if all(eval_c(pk, cand) is not None for pk in pk_all):
                    w_map = _w_map_from_cand_fast(rep_by_p, pk_all, *cand)
                    passing_params.append({"mode": cand[0], "threshold": cand[1], "k": cand[2], "n": cand[3], "refractory": cand[4]})
                    passing_wmaps.append(w_map)
            if passing_params:
                break
        assert passing_params, ("hetero fixed stage1 param search found 0 matching candidates", tag, rel_json)
        eval_groups, meta = _order_groups_and_meta(passing_params, passing_wmaps, pk_all, {
            "json": rel_json, "tag": tag, "kind": "fixed", "used_fine_grid": used_fine, "search_elapsed_s": round(time.time() - t0, 2),
        })
        _assert_wmap_matches_sweep_for_groups(eval_groups, rep_by_p, pk_all)
        builder = _make_group_job_builder_fixed(tag, f"方案 A 异构固定门控（{tag}, G={gate_sec:.0f}s）", j, rep_by_p, pd_by_p, dmap, keys_by_p, gate_sec, None)
        jobs, meta2 = _package_groups_into_jobs(tag, f"方案 A 异构固定门控（{tag}, G={gate_sec:.0f}s）", eval_groups, builder, param_pass=False)
        meta.update(meta2)
        primary_jobs.append(jobs[0])
        alt_jobs.extend(jobs[1:])
        metas.append(meta)
        print(f"[hetero search OK] {tag}: n_pass_params={meta['n_passing_param_tuples']} distinct_wal={meta['n_distinct_wal_streams_total']} mc_streams={meta['n_streams_mc_evaluated']} fine={used_fine} preferred={meta['preferred_param']} ({time.time()-t0:.1f}s)", flush=True)
    return primary_jobs, alt_jobs, metas


def build_het_fallback_jobs(base_dir, rep_cache, pd_cache):
    primary_jobs, alt_jobs, metas = [], [], []
    specs = [
        ("two_stage_fallback.json", "HET_FB_BOTH_ORIG", "repnet_patient_runs"),
        ("two_stage_fallback_strict.json", "HET_FB_BOTH_STRICT", "repnet_patient_runs_strict_v2"),
        ("two_stage_fallback_gated.json", "HET_FB_GATED", "repnet_patient_runs"),
    ]
    for rel_json, tag, rep_sub in specs:
        t0 = time.time()
        j = json.loads(find_rel_file(base_dir, rel_json).read_text(encoding="utf-8"))
        pd_sub = "pdnet_runs"
        fallback = str(j["fallback"])
        gate_sec = 3900.0
        rep_by_p, pd_by_p = _het_pair_maps(base_dir, rep_sub, pd_sub, rep_cache, pd_cache)
        dmap, keys_by_p = {}, {}
        for pr in j["patients"]:
            p = pr["patient"]
            keys_by_p[p] = sorted(int(d["heldout"]) for d in pr["folds_detail"])
            assert keys_by_p[p] == sorted(k for k in rep_by_p[p].keys() if k in pd_by_p.get(p, {})), ("hetero fb keys != rep/pd intersection", tag, p)
            for d in pr["folds_detail"]:
                dmap[(p, int(d["heldout"]))] = d
        common = list(j["common_patients"])
        pk_first = [(common[0], k) for k in keys_by_p[common[0]]]
        pk_all = [(p, k) for p in common for k in keys_by_p[p]]
        assert len(pk_all) == int(j["folds"])
        _assert_kofn_fast_eq_sweep(rep_by_p, pk_first, ["mmcd"])

        rt_info = {}
        for pk in pk_all:
            p, k = pk
            st_r, st_p, fd = rep_by_p[p][k], pd_by_p[p][k], dmap[pk]
            rt, rl = st_r["times"], st_r["labels"]
            dt = st_p["times"]
            det = st_p["det"]
            dpos = (det.argmax(axis=1) >= 4) & (det.argmax(axis=1) <= 6)
            dprob = det[:, 4:7].max(axis=1)
            is_ictal = st_p["is_ictal"]
            onset, end = float(st_r["onset"]), float(st_r["end"])
            sop = float(fd["sop"])
            ih = float(np.sum(rl == 0)) * 15.0 / 3600.0
            assert abs(ih - float(fd["inter_hours"])) < 1e-6
            jj = np.searchsorted(rt, dt, side="right") - 1
            rep_at_det = np.where(jj >= 0, st_r["modes"]["mmcd"][np.clip(jj, 0, len(rt) - 1)], 0.0)
            held_raw = dt[(dt >= onset) & (dt <= end) & dpos]
            hi0 = np.minimum(rt + gate_sec, end)
            idx0 = np.searchsorted(held_raw, np.maximum(rt, onset), side="left")
            valid0 = np.zeros(len(rt), dtype=bool)
            if len(held_raw):
                ic0 = np.minimum(idx0, len(held_raw) - 1)
                valid0 = (idx0 < len(held_raw)) & (held_raw[ic0] <= hi0)
                early_lat_win = np.where((rt >= onset - sop) & (rt < onset) & valid0, held_raw[ic0] - onset, np.nan)
            else:
                early_lat_win = np.full(len(rt), np.nan)
            rt_info[pk] = {
                "rt": rt, "onset": onset, "end": end, "in_pre": (rt >= onset - sop) & (rt < onset),
                "in_ict": (rt >= onset) & (rt <= end), "dt": dt, "dt_list": dt.tolist(), "dpos": dpos, "dprob": dprob,
                "dpos_ts": dt[dpos], "ictal_ts": dt[is_ictal], "rep_at_det": rep_at_det,
                "early_win": (rt >= onset - sop) & (rt < onset) & valid0, "early_lat_win": early_lat_win, "fd": fd,
            }

        def fb_det_fields(pk, dp):
            dpt, dmw, gpt, egap, refr_ev = dp
            c = rt_info[pk]
            dt, dpos, dprob = c["dt"], c["dpos"], c["dprob"]
            pred_gate = (c["rep_at_det"] >= gpt) if gpt > 0.0 else np.ones(len(dt), dtype=bool)
            det_fb = dpos & (dprob >= dpt) & pred_gate
            evs = group_events_pd(dt, det_fb, egap, refr_ev)
            fbevs = []
            for a, b in evs:
                inside = (dt >= a) & (dt <= b)
                if int(np.sum(inside)) >= int(dmw):
                    fbevs.append((a, b))
            fb_false = 0
            if fallback in ("detection", "both") and fbevs:
                fa_arr = np.array([a for a, _ in fbevs], dtype=np.float64)
                fb_arr = np.array([b for _, b in fbevs], dtype=np.float64)
                ict_in = _count_cl_arr(c["ictal_ts"], fa_arr, fb_arr)
                fb_false = int(np.sum(ict_in == 0))
            onset, end = c["onset"], c["end"]
            det_resc = any(b >= onset and a <= end for a, b in fbevs)
            held_fb = dt[(dt >= onset) & (dt <= end) & det_fb]
            # efa uses labels == 0: compute from labels directly
            labels = rep_by_p[pk[0]][pk[1]]["labels"]
            efa_win = (~c["in_pre"]) & (labels == 0) & (_count_cl_arr(c["dpos_ts"], c["rt"], c["rt"] + gate_sec) > 0)
            return {"det_resc": det_resc, "fb_false": fb_false, "held_det_fb": held_fb, "efa_win": efa_win}

        dpt_cands = sorted({float(j.get("det_prob_threshold", 0.0)), 0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9})
        dmw_cands = sorted({int(j.get("det_min_windows", 1)), 1, 2, 3, 4})
        gpt_cands = sorted({float(j.get("gate_pred_threshold", 0.0)), 0.0})
        good_dp = []
        for dpt in dpt_cands:
            for dmw in dmw_cands:
                for gpt in gpt_cands:
                    dp = (float(dpt), int(dmw), float(gpt), 2.0, 30.0)
                    ok = True
                    for pk in pk_all:
                        if fb_det_fields(pk, dp)["fb_false"] != int(dmap[pk]["fallback_false"]):
                            ok = False
                            break
                    if ok:
                        good_dp.append(dp)
        if not good_dp:
            gpt_cands2 = sorted({0.0, 0.05, 0.1, 0.12, 0.15, 0.2, 0.3, float(j.get("gate_pred_threshold", 0.0))})
            for egap, refr_ev in [(2.0, 30.0), (2.0, 0.0), (4.0, 30.0), (10.0, 30.0), (2.0, 60.0)]:
                for dpt in sorted(set(dpt_cands) | {round(0.01 * i, 4) for i in range(1, 96)}):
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
        assert good_dp, ("fb fallback_false det param search found 0 matches", tag)
        json_dpt, json_dmw, json_gpt = float(j.get("det_prob_threshold", 0.0)), int(j.get("det_min_windows", 1)), float(j.get("gate_pred_threshold", 0.0))
        good_dp = sorted(set(good_dp))
        good_dp.sort(key=lambda d: (0 if (abs(d[0] - json_dpt) < 1e-12 and d[1] == json_dmw and abs(d[2] - json_gpt) < 1e-12) else 1,
                                    abs(d[0] - json_dpt), abs(d[1] - json_dmw), abs(d[2] - json_gpt), d[0], d[1], d[2]))
        dp_cache = {dp: {pk: fb_det_fields(pk, dp) for pk in pk_all} for dp in good_dp}

        def eval_fb(pk, dp, cand):
            fdet = dp_cache[dp][pk]
            c = rt_info[pk]
            mode, thr, k, n, refr = cand
            al = kofn_fast(c["rt"], rep_by_p[pk[0]][pk[1]]["modes"][mode], thr, k, n, refr)
            w = np.searchsorted(c["rt"], al).astype(np.int64) if len(al) else np.empty(0, dtype=np.int64)
            nw = len(w)
            fd = c["fd"]
            s1 = int(c["in_pre"][w].any()) if nw else 0
            if s1 != int(fd["stage1_success"]):
                return None
            eo = bool(c["early_win"][w].any()) if nw else False
            if eo != bool(fd["early_success"]):
                return None
            lv = c["early_lat_win"][w] if nw else np.empty(0, dtype=np.float64)
            lv = lv[~np.isnan(lv)]
            elat = float(lv[0]) if len(lv) else float("nan")
            if not _same_float_tol(elat, fd["early_latency"]):
                return None
            ef = int(fdet["efa_win"][w].sum()) if nw else 0
            if ef != int(fd["early_false"]):
                return None
            if fdet["det_resc"] != bool(fd.get("rescue_detection", fdet["det_resc"])):
                return None
            held_fb = fdet["held_det_fb"]
            if nw and len(held_fb):
                rt_w = c["rt"][w]
                pr_arr = c["in_ict"][w] & (_count_cl_arr(held_fb, np.maximum(rt_w, c["onset"]), np.minimum(rt_w + gate_sec, c["end"])) > 0)
                pr = bool(pr_arr.any()) if fallback in ("prediction", "both") else False
            else:
                pr = False
            if "rescue_prediction" in fd and pr != bool(fd["rescue_prediction"]):
                return None
            ro = (not eo) and (pr or (fdet["det_resc"] and fallback in ("detection", "both")))
            if ro != bool(fd["rescue_success"]):
                return None
            return w

        passing_params, passing_wmaps = [], []
        used_fine = False
        for fine in (False, True):
            used_fine = fine
            cands = _het_stage1_cands("fb", fine=fine)
            for dp in good_dp:
                first_pass = [cand for cand in cands if all(eval_fb(pk, dp, cand) is not None for pk in pk_first)]
                for cand in first_pass:
                    if all(eval_fb(pk, dp, cand) is not None for pk in pk_all):
                        w_map = _w_map_from_cand_fast(rep_by_p, pk_all, *cand)
                        param_d = {
                            "mode": cand[0], "threshold": cand[1], "k": cand[2], "n": cand[3], "refractory": cand[4],
                            "det_prob_threshold": dp[0], "det_min_windows": dp[1], "gate_pred_threshold": dp[2],
                            "event_gap": dp[3], "det_refractory": dp[4],
                        }
                        passing_params.append(param_d)
                        passing_wmaps.append(w_map)
            if passing_params:
                break
        assert passing_params, ("fb stage1 param search found 0 matching candidates", tag)
        eval_groups, meta = _order_groups_and_meta(passing_params, passing_wmaps, pk_all, {
            "json": rel_json, "tag": tag, "kind": "fb", "used_fine_grid": used_fine, "n_matching_dp": len(good_dp),
            "search_elapsed_s": round(time.time() - t0, 2),
        })
        _assert_wmap_matches_sweep_for_groups(eval_groups, rep_by_p, pk_all)
        label_cn = f"方案 A 异构 fallback（{rel_json}）"
        builder = _make_group_job_builder_fb(tag, label_cn, j, rep_by_p, pd_by_p, dmap, keys_by_p, gate_sec)
        jobs, meta2 = _package_groups_into_jobs(tag, label_cn, eval_groups, builder, param_pass=True)
        meta.update(meta2)
        primary_jobs.append(jobs[0])
        alt_jobs.extend(jobs[1:])
        metas.append(meta)
        print(f"[hetero search OK] {tag}: n_pass_params={meta['n_passing_param_tuples']} distinct_wal={meta['n_distinct_wal_streams_total']} mc_streams={meta['n_streams_mc_evaluated']} fine={used_fine} preferred={meta['preferred_param']} ({time.time()-t0:.1f}s)", flush=True)
    return primary_jobs, alt_jobs, metas


def build_het_confidence_job(base_dir, rep_cache, pd_cache):
    rel_json = "two_stage_confidence_strict_c015.json"
    tag = "HET_CONF_C015"
    t0 = time.time()
    j = json.loads(find_rel_file(base_dir, rel_json).read_text(encoding="utf-8"))
    rep_sub = "repnet_patient_runs_strict_v2"
    pd_sub = "pdnet_runs"
    rep_by_p, pd_by_p = _het_pair_maps(base_dir, rep_sub, pd_sub, rep_cache, pd_cache)
    dmap, keys_by_p = {}, {}
    for pr in j["patients"]:
        p = pr["patient"]
        keys_by_p[p] = sorted(int(d["heldout"]) for d in pr["folds_detail"])
        assert keys_by_p[p] == sorted(k for k in rep_by_p[p].keys() if k in pd_by_p.get(p, {})), ("hetero conf keys != rep/pd intersection", p)
        for d in pr["folds_detail"]:
            dmap[(p, int(d["heldout"]))] = d
    common = list(j["common_patients"])
    pk_first = [(common[0], k) for k in keys_by_p[common[0]]]
    pk_all = [(p, k) for p in common for k in keys_by_p[p]]
    assert len(pk_all) == int(j["folds"])
    _assert_kofn_fast_eq_sweep(rep_by_p, pk_first, ["mmcd", "mcd", "base"])

    conf_thr, uw = float(j["confidence_threshold"]), float(j["unc_weight"])
    gmin, gmax = float(j["gate_min"]), float(j["gate_max"])
    base_ctx, mode_aux = {}, {}
    for pk in pk_all:
        p, k = pk
        st_r, st_p, fd = rep_by_p[p][k], pd_by_p[p][k], dmap[pk]
        rt, rl = st_r["times"], st_r["labels"]
        onset, end, sop = float(st_r["onset"]), float(st_r["end"]), float(fd["sop"])
        dt = st_p["times"]
        det = st_p["det"]
        dpos = (det.argmax(axis=1) >= 4) & (det.argmax(axis=1) <= 6)
        held_det = dt[(dt >= onset) & (dt <= end) & dpos]
        ih = float(np.sum(rl == 0)) * 15.0 / 3600.0
        assert abs(ih - float(fd["interictal_hours"])) < 1e-6
        s2_ok = bool(len(held_det) > 0)
        det_lat = float(held_det.min() - onset) if s2_ok else float("nan")
        assert s2_ok == bool(fd["stage2_success"]) and _same_float_tol(det_lat, fd["det_latency"])
        assert abs(float(len(dt) * 2.0) - float(fd["test_seconds"])) < 1e-3
        base_ctx[pk] = {"rt": rt, "onset": onset, "end": end, "sop": sop, "in_pre": (rt >= onset - sop) & (rt < onset),
                        "s1_false": ((rt < onset - sop) | (rt >= onset)) & (rl == 0), "lo0": np.maximum(rt, onset),
                        "held_det": held_det, "dt_pos_ts": dt[dpos], "fold_duration": float(len(dt) * 2.0), "fd": fd}

    def get_aux(pk, mode):
        key = (pk, mode)
        if key in mode_aux:
            return mode_aux[key]
        c = base_ctx[pk]
        st = rep_by_p[pk[0]][pk[1]]["modes"]
        rt, onset, end, held_det = c["rt"], c["onset"], c["end"], c["held_det"]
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
            lat_win = np.where(c["in_pre"] & act & valid, held_det[ic] - onset, np.nan)
        else:
            lat_win = np.full(len(rt), np.nan)
        two_win = c["in_pre"] & act & valid
        acc_fa = c["s1_false"] & act & (_count_cl_arr(c["dt_pos_ts"], rt, rt + gate) > 0)
        cap_end = np.minimum(rt + gate, c["fold_duration"])
        aux = (two_win, lat_win, acc_fa, act, cap_end)
        mode_aux[key] = aux
        return aux

    def eval_c(pk, cand, need_detsec=False):
        mode, thr, k, n, refr = cand
        c = base_ctx[pk]
        al = kofn_fast(c["rt"], rep_by_p[pk[0]][pk[1]]["modes"][mode], thr, k, n, refr)
        w = np.searchsorted(c["rt"], al).astype(np.int64) if len(al) else np.empty(0, dtype=np.int64)
        two_win, lat_win, acc_fa, act, cap_end = get_aux(pk, mode)
        nw = len(w)
        fd = c["fd"]
        comp = (int(c["in_pre"][w].any()) if nw else 0, int(c["s1_false"][w].sum()) if nw else 0,
                int(two_win[w].any()) if nw else 0, int(acc_fa[w].sum()) if nw else 0)
        ref = (int(fd["stage1_success"]), int(fd["stage1_false_alarms"]), int(fd["two_stage_success"]), int(fd["accepted_false_alarms"]))
        if comp != ref:
            return None
        lv = lat_win[w] if nw else np.empty(0, dtype=np.float64)
        lv = lv[~np.isnan(lv)]
        tlat = float(lv.min()) if len(lv) else float("nan")
        if not _same_float_tol(tlat, fd["two_stage_latency"]):
            return None
        trig = int(act[w].sum()) if nw else 0
        if trig != int(fd["triggered"]) or nw != int(fd["alarms"]):
            return None
        if need_detsec:
            rt_w = c["rt"][w]
            det_ivs = [(float(rt_w[q]), float(cap_end[w][q])) for q in range(nw) if bool(act[w][q])]
            if abs(_merge_seconds_lit(det_ivs) - float(fd["detector_seconds"])) > 1e-3:
                return None
        return w

    passing_params, passing_wmaps = [], []
    used_fine = False
    for fine in (False, True):
        used_fine = fine
        cands = _het_stage1_cands("conf", fine=fine)
        first_pass = [cand for cand in cands if all(eval_c(pk, cand, False) is not None for pk in pk_first)]
        for cand in first_pass:
            if all(eval_c(pk, cand, True) is not None for pk in pk_all):
                w_map = _w_map_from_cand_fast(rep_by_p, pk_all, *cand)
                passing_params.append({"mode": cand[0], "threshold": cand[1], "k": cand[2], "n": cand[3], "refractory": cand[4]})
                passing_wmaps.append(w_map)
        if passing_params:
            break
    assert passing_params, ("conf stage1 param search found 0 matching candidates", tag)
    eval_groups, meta = _order_groups_and_meta(passing_params, passing_wmaps, pk_all, {
        "json": rel_json, "tag": tag, "kind": "conf", "used_fine_grid": used_fine, "search_elapsed_s": round(time.time() - t0, 2),
    })
    _assert_wmap_matches_sweep_for_groups(eval_groups, rep_by_p, pk_all)
    label_cn = f"方案 A 异构置信度门控（c={conf_thr:g}, unc_weight={uw:g}，strict 流）"
    builder = _make_group_job_builder_conf(tag, label_cn, j, rep_by_p, pd_by_p, dmap, keys_by_p)
    jobs, meta2 = _package_groups_into_jobs(tag, label_cn, eval_groups, builder, param_pass=True)
    meta.update(meta2)
    print(f"[hetero search OK] {tag}: n_pass_params={meta['n_passing_param_tuples']} distinct_wal={meta['n_distinct_wal_streams_total']} mc_streams={meta['n_streams_mc_evaluated']} fine={used_fine} preferred={meta['preferred_param']} ({time.time()-t0:.1f}s)", flush=True)
    return jobs, [meta]


def apply_hetero_stream_robustness(m_index, flat_rows, het_metas, B):
    """Update primary hetero m_index entries (and flat_rows) to conservative max-p across MC-evaluated distinct w_al streams."""
    extra_cols = ("p_fold_preferred_stream", "p_pat_preferred_stream", "p_fold_all_streams_max", "p_pat_all_streams_max", "hetero_n_streams_evaluated")
    for r in flat_rows:
        for c in extra_cols:
            r[c] = None

    summaries = []
    for meta in het_metas:
        tag = meta["tag"]
        jids = meta["job_ids_mc"]
        per_metric = {}
        for mkey in meta["mkeys"]:
            lst = [m_index[(jid, mkey)] for jid in jids]
            mf0, mp0 = lst[0]
            for mf, mp in lst[1:]:
                assert int(mf["obs_hits"]) == int(mf0["obs_hits"]) and int(mp["obs_hits"]) == int(mf0["obs_hits"]), ("hetero stream obs_hits differ", tag, mkey)
            p_f_list = [float(x[0]["p"]) for x in lst]
            p_p_list = [float(x[1]["p"]) for x in lst]
            p_f_max, p_p_max = max(p_f_list), max(p_p_list)
            ds_all_agree = all(((x[0]["p"] < 0.05) and (x[1]["p"] < 0.05)) == ((mf0["p"] < 0.05) and (mp0["p"] < 0.05)) for x in lst)

            mf_new, mp_new = dict(mf0), dict(mp0)
            mf_new["p"], mf_new["p_fmt"] = p_f_max, fmt_p(p_f_max, B)
            mp_new["p"], mp_new["p_fmt"] = p_p_max, fmt_p(p_p_max, B)
            mf_new["p_preferred_stream"] = float(mf0["p"])
            mp_new["p_preferred_stream"] = float(mp0["p"])
            mf_new["p_range_across_mc_streams"] = [min(p_f_list), p_f_max]
            mp_new["p_range_across_mc_streams"] = [min(p_p_list), p_p_max]
            m_index[(tag, mkey)] = (mf_new, mp_new)

            hit_rows = [r for r in flat_rows if r["job_id"] == tag and r["metric_key"] == mkey]
            assert len(hit_rows) == 1, ("flat_rows primary hetero row count != 1", tag, mkey, len(hit_rows))
            r = hit_rows[0]
            r["p_fold"], r["p_fold_fmt"] = p_f_max, fmt_p(p_f_max, B)
            r["p_pat"], r["p_pat_fmt"] = p_p_max, fmt_p(p_p_max, B)
            r["double_sig"] = bool(p_f_max < 0.05 and p_p_max < 0.05)
            r["p_fold_preferred_stream"] = float(mf0["p"])
            r["p_pat_preferred_stream"] = float(mp0["p"])
            r["p_fold_all_streams_max"] = p_f_max
            r["p_pat_all_streams_max"] = p_p_max
            r["hetero_n_streams_evaluated"] = len(jids)
            # For flat_rows consistency of alternative streams, leave their own job_id rows untouched (transparent full record)
            per_metric[mkey] = {
                "obs_hits": int(mf0["obs_hits"]), "n_folds": int(mf0["n_folds"]),
                "null_hits_mean_preferred_stream": float(mf0["null_hits_mean"]),
                "p_fold_preferred_stream": float(mf0["p"]), "p_pat_preferred_stream": float(mp0["p"]),
                "p_fold_min_across_mc_streams": min(p_f_list), "p_fold_max_across_mc_streams": p_f_max,
                "p_pat_min_across_mc_streams": min(p_p_list), "p_pat_max_across_mc_streams": p_p_max,
                "p_fold_used_conservative": p_f_max, "p_pat_used_conservative": p_p_max,
                "p_fold_fmt_used": fmt_p(p_f_max, B), "p_pat_fmt_used": fmt_p(p_p_max, B),
                "double_sig_used": bool(p_f_max < 0.05 and p_p_max < 0.05),
                "double_sig_agree_across_all_mc_streams": bool(ds_all_agree),
            }
        summaries.append({
            "tag": tag, "label_cn": meta["label_cn"], "json": meta["json"], "kind": meta["kind"],
            "n_passing_param_tuples": meta["n_passing_param_tuples"],
            "n_distinct_wal_streams_total": meta["n_distinct_wal_streams_total"],
            "n_streams_mc_evaluated": meta["n_streams_mc_evaluated"],
            "stream_mc_capped": meta["stream_mc_capped"],
            "used_fine_grid": meta["used_fine_grid"],
            "preferred_param": meta["preferred_param"],
            "n_streams_mc_actually_in_m_index": len(jids),
            "metrics": per_metric,
        })
    return summaries


# ==================== MC orchestration, patch map, curated main table, output writers ====================



def _clean_scalar(v):

    if v is None:

        return None

    if isinstance(v, (bool, np.bool_)):

        return bool(v)

    if isinstance(v, (int, np.integer)):

        return int(v)

    if isinstance(v, (float, np.floating)):

        return None if math.isnan(float(v)) else float(v)

    return v





def _m_rows_clean(d):

    out = {}

    for k, v in d.items():

        out[k] = _clean_scalar(v)

    return out





def run_all_mc(point_jobs, ov_jobs, B, seed):

    B = int(B)

    all_jobs = point_jobs + ov_jobs

    results = {}

    flat_rows = []

    m_index = {}

    t0 = time.time()

    total = len(all_jobs)

    for ji, job in enumerate(all_jobs, 1):

        jid = job["job_id"]

        seed_j = int(seed) + ji * 997

        if job["kind"] == "point":

            scopes = run_point_job_mc(job, B, seed_j)

            if job["family"] in ("PD原生门控", "方案A异构", "方案A异构等价流"):

                null_model = "第一级预测报警序列循环平移（第二级检测与标签固定）"

            else:

                null_model = "自身报警/正窗序列窗口索引循环平移"

        else:

            scopes = run_ov_env_job_mc(job, B, seed_j)

            null_model = "检测事件包络区间圆环循环平移（d=0 与暴力区间代数核验）"

        results[jid] = {"job_id": jid, "family": job["family"], "label_cn": job["label_cn"], "scopes": scopes, "null_model": null_model}

        m_f_list, m_p_list = scopes["fold"], scopes["patient"]

        assert len(m_f_list) == len(m_p_list)

        for mi in range(len(m_f_list)):

            mf, mp = m_f_list[mi], m_p_list[mi]

            assert mf["key"] == mp["key"]

            m_index[(jid, mf["key"])] = (mf, mp)

            ds = bool(mf["p"] < 0.05 and mp["p"] < 0.05)

            row = {

                "job_id": jid, "family": job["family"], "job_label_cn": job["label_cn"],

                "metric_key": mf["key"], "metric_cn": mf["cn"], "stat": mf["stat"],

                "n_folds": int(mf["n_folds"]), "obs_hits": int(mf["obs_hits"]),

                "obs_sn_micro_pct": mf["obs_sn_micro"] * 100.0, "obs_sn_macro_pct": mf["obs_sn_macro"] * 100.0,

                "null_hits_fold_mean": mf["null_hits_mean"], "null_sn_fold_micro_pct": mf["null_sn_micro"] * 100.0,

                "null_sn_macro_pct": mf["null_sn_macro"] * 100.0,

                "p_fold": mf["p"], "p_pat": mp["p"], "p_fold_fmt": mf["p_fmt"], "p_pat_fmt": mp["p_fmt"],

                "double_sig": ds,

                "obs_fa": mf["obs_fa"], "null_mean_fa_fold": mf["null_mean_fa"],

                "fa_hours": mf["fa_hours"], "obs_far_pooled": mf["obs_far_pooled"],

                "null_far_pooled_mean": mf["null_far_pooled_mean"],

                "obs_far_fold_mean": mf["obs_far_fold_mean"], "null_fold_far_mean": mf["null_fold_far_mean"],

                "n_rep": B, "random_null_model": null_model,

            }

            flat_rows.append({k: _clean_scalar(v) for k, v in row.items()})

        ds_main = (m_f_list[0]["p"] < 0.05 and m_p_list[0]["p"] < 0.05)

        print(f"[MC {ji:02d}/{total}] {jid:<24s} ({time.time()-t0:.1f}s) first-metric obs={m_f_list[0]['obs_hits']}/{m_f_list[0]['n_folds']} "

              f"null={m_f_list[0]['null_hits_mean']:.2f} p={m_f_list[0]['p_fmt']}/{m_p_list[0]['p_fmt']} ds={ds_main}", flush=True)

    return results, flat_rows, m_index





def build_patch_rows(m_index):

    tmpl = [

        ("表 3-1 ", "事件级重叠豁免", "", "随机p(fold/pat)", "__PP__", "PD_DET_OV_MAIN"),

        ("表 3-1 ", "窗口级检测参考", "", "随机p(fold/pat)", "__PP__", "PD_DET_AGG_DETSUCCESS"),

        ("表 3-1 ", "paper-style 回放内 detector-only", "", "随机p(fold/pat)", "__PP__", "PD_DET_PAPER_DETONLY"),

        ("表 3-1 ", "ResConv+GFL 变体事件级检测", "", "随机p(fold/pat)", "__PP__", "PD_DET_RESCONV"),

        ("表 3-3 ", "主运行固定 0.5", "", "随机p(fold/pat)", "__PP__", "PD_PRED_MAIN05"),

        ("表 3-3 ", "paper-style 回放内 predictor", "", "随机p(fold/pat)", "__PP__", "PD_PRED_PAPER_PRED"),

        ("表 3-7 ", "原协议默认聚合", "base", "随机p(fold/pat)", "__PP__", "REP_AGG_原协议_base"),

        ("表 3-7 ", "原协议默认聚合", "mcd", "随机p(fold/pat)", "__PP__", "REP_AGG_原协议_mcd"),

        ("表 3-7 ", "原协议默认聚合", "mmcd", "随机p(fold/pat)", "__PP__", "REP_AGG_原协议_mmcd"),

        ("表 3-7 ", "原协议主结果固化", "", "随机p(fold/pat)", "__PP__", "REP_SWEEP_ORIG"),

        ("表 3-7 ", "strict_v2 默认聚合", "base", "随机p(fold/pat)", "__PP__", "REP_AGG_strict_v2_base"),

        ("表 3-7 ", "strict_v2 默认聚合", "mcd", "随机p(fold/pat)", "__PP__", "REP_AGG_strict_v2_mcd"),

        ("表 3-7 ", "strict_v2 默认聚合", "mmcd", "随机p(fold/pat)", "__PP__", "REP_AGG_strict_v2_mmcd"),

        ("表 3-7 ", "strict_v2 主结果固化", "", "随机p(fold/pat)", "__PP__", "REP_SWEEP_STRICT"),

        ("表 A-3 ", "早期主报告事件级重叠豁免", "", "随机期望命中", "__NULLH__", "PD_DET_OV_MAIN"),

        ("表 A-3 ", "早期主报告事件级重叠豁免", "", "p_fold", "__PF__", "PD_DET_OV_MAIN"),

        ("表 A-3 ", "早期主报告事件级重叠豁免", "", "p_pat", "__PPAT__", "PD_DET_OV_MAIN"),

        ("表 A-19 ", "窄 8/16/32（原协议）", "", "随机p", "__PP__", "REP_W8_ORIG"),

        ("表 A-19 ", "基线 16/32/64（原协议）", "", "随机p", "__PP__", "REP_SWEEP_ORIG"),

        ("表 A-19 ", "宽 32/64/128（原协议）", "", "随机p", "__PP__", "REP_W32_ORIG"),

        ("表 A-19 ", "窄 8/16/32（strict）", "", "随机p", "__PP__", "REP_W8_STRICT"),

        ("表 A-19 ", "基线 16/32/64（strict）", "", "随机p", "__PP__", "REP_SWEEP_STRICT"),

        ("表 A-19 ", "宽 32/64/128（strict）", "", "随机p", "__PP__", "REP_W32_STRICT"),

    ]

    assert len(tmpl) == 23

    rows, seen = [], set()

    for cap, rsub, rcol1, chead, val, jid in tmpl:

        key = (cap, rsub, rcol1, chead)

        assert key not in seen, ("duplicate patch key", key)

        seen.add(key)

        mf, mp = m_index[(jid, "main")]

        if val == "__PP__":

            txt = f"{mf['p_fmt']} / {mp['p_fmt']}"

        elif val == "__NULLH__":

            txt = f"{mf['null_hits_mean']:.2f}"

        elif val == "__PF__":

            txt = mf["p_fmt"]

        elif val == "__PPAT__":

            txt = mp["p_fmt"]

        else:

            raise ValueError(val)

        rows.append({

            "table_caption_prefix": cap, "row_key_substr": rsub, "row_col1_equals": rcol1,

            "col_header": chead, "new_text": txt, "job_id": jid,

        })

    assert len(rows) == 23

    return rows





def build_main_summary_table_rows(m_index):

    """28 data rows for new 表 3-15 (6 columns)."""

    spec = [

        ("PD检测", "PD_DET_OV_MAIN", "main", "事件级重叠豁免（表3-1行1）"),

        ("PD检测", "PD_DET_AGG_DETSUCCESS", "main", "det_success 折二值宏口径（表3-1行2）"),

        ("PD检测", "PD_DET_PAPER_DETONLY", "main", "paper-style detector-only（表3-1行3）"),

        ("PD检测", "PD_DET_RESCONV", "main", "ResConv+GFL 变体事件级（表3-1行5）"),

        ("PD预测", "PD_PRED_MAIN05", "main", "固定0.5 自适应SOP（表3-3行1）"),

        ("PD预测", "PD_PRED_PAPER_PRED", "main", "paper-style predictor（表3-3行2）"),

        ("RepNet", "REP_AGG_原协议_base", "main", "原协议聚合 base（表3-7行1）"),

        ("RepNet", "REP_AGG_原协议_mcd", "main", "原协议聚合 mcd（表3-7行2）"),

        ("RepNet", "REP_AGG_原协议_mmcd", "main", "原协议聚合 mmcd（表3-7行3）"),

        ("RepNet", "REP_SWEEP_ORIG", "main", "原协议固化 th=0.1 mmcd（表3-7行4）"),

        ("RepNet", "REP_AGG_strict_v2_base", "main", "strict 聚合 base（表3-7行5）"),

        ("RepNet", "REP_AGG_strict_v2_mcd", "main", "strict 聚合 mcd（表3-7行6）"),

        ("RepNet", "REP_AGG_strict_v2_mmcd", "main", "strict 聚合 mmcd（表3-7行7）"),

        ("RepNet", "REP_SWEEP_STRICT", "main", "strict 固化 th=0.1（表3-7行8）"),

        ("PD原生", "PD_NAT_NAT_NONE", "early", "none 回放 Early Sn（Combined 同值）"),

        ("PD原生", "PD_NAT_NAT_BOTH_C", "rescue", "raw both 回放 Rescue Sn"),

        ("PD原生", "PD_NAT_NAT_BOTH_C", "combined", "raw both 回放 Combined Sn"),

        ("PD原生", "PD_NAT_NAT_GATE_C", "rescue", "p≥0.70 门控回放 Rescue Sn"),

        ("PD原生", "PD_NAT_NAT_GATE_C", "combined", "p≥0.70 门控回放 Combined Sn"),

        ("PD原生", "PD_PAPER_TWO_STAGE", "main", "paper-style Two-stage（包络）"),

        ("异构A", "HET_FIX_ORIG", "stage1", "固定门控原协议流·第一级 Sn"),

        ("异构A", "HET_FIX_ORIG", "two_stage", "固定门控原协议流·two-stage Sn"),

        ("异构A", "HET_FIX_STRICT", "stage1", "固定门控strict流·第一级 Sn"),

        ("异构A", "HET_FIX_STRICT", "two_stage", "固定门控strict流·two-stage Sn"),

        ("异构A", "HET_FB_BOTH_ORIG", "combined", "原协议流 fallback both Combined"),

        ("异构A", "HET_FB_BOTH_STRICT", "combined", "strict 流 Early+ictal fallback"),

        ("异构A", "HET_FB_GATED", "combined", "det_p=0.8,minW=2 门控 Combined"),

        ("异构A", "HET_CONF_C015", "two_stage", "置信度门控 c=0.15,uw=2 two-stage"),

    ]

    assert len(spec) == 28

    header = ["类别", "工作点与口径", "观测Sn(命中/分母)", "随机期望Sn", "p_fold / p_pat", "双显著"]

    rows = [header]

    for cat, jid, mkey, label in spec:

        mf, mp = m_index[(jid, mkey)]

        if mf["stat"] == "macro":

            obs_s = f"{mf['obs_sn_macro']*100:.2f}%(宏)"

            null_s = f"{mf['null_sn_macro']*100:.2f}%(宏)"

        else:

            obs_s = f"{mf['obs_sn_micro']*100:.2f}% ({mf['obs_hits']}/{mf['n_folds']})"

            null_s = f"{mf['null_sn_micro']*100:.2f}% ({mf['null_hits_mean']:.2f}折)"

        ds = "是" if (mf["p"] < 0.05 and mp["p"] < 0.05) else "否"

        rows.append([cat, label, obs_s, null_s, f"{mf['p_fmt']} / {mp['p_fmt']}", ds])

    return rows





def write_outputs_and_zip(out_dir, args, m_index, flat_rows, patch_rows, main_tbl_rows, n_point, n_ov, n_folds_checked, tieout_notes=None, robustness_summary=None):
    tieout_notes = tieout_notes or []
    robustness_summary = robustness_summary or []
    out_dir.mkdir(parents=True, exist_ok=True)
    files = []

    def wcsv(name, rows):
        keys = list(rows[0].keys())
        ks = set(keys)
        for r in rows:
            assert set(r.keys()) == ks, (name, set(r.keys()) ^ ks)
        p = out_dir / name
        C.write_csv(p, keys, rows)
        files.append(p)

    wcsv("schemeA_random_all_metrics.csv", flat_rows)
    wcsv("paper_patch_map.csv", patch_rows)
    main_hdr = main_tbl_rows[0]
    main_dicts = [dict(zip(main_hdr, r)) for r in main_tbl_rows[1:]]
    wcsv("paper_table_3_15_rows.csv", main_dicts)

    n_het_streams_total = sum(int(s["n_streams_mc_evaluated"]) for s in robustness_summary)
    out_json = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script": "fix_schemeA_circular_random_v5_20261231.py",
        "n_rep": int(args.n_rep), "seed": int(args.seed),
        "n_point_jobs": int(n_point), "n_ov_jobs": int(n_ov), "n_total_jobs": int(n_point + n_ov),
        "preflight_tieout_summary": {
            "per_fold_json_tieout_folds_checked_min": int(n_folds_checked),
            "all_point_jobs_s0_and_4_random_shifts_eval_vs_literal_ref_passed": True,
            "all_ov_envelope_circles_d0_and_24plus_shifts_preverified": True,
            "patch_cell_count": 23, "main_summary_table_3_15_data_rows": 28,
        },
        "method_notes": {
            "point_single_model": "在 fold 的窗口索引圆环（长度 L = 该折 npz 窗数）上对报警来源窗口索引做整数循环位移；目标与误报判定固定于原时间轴；误报小时分母固定为已发布分母。所有落在掩码上的报警计数用 FFT 循环互相关 irfft(conj(rfft(cnt))*rfft(mask)) 预计算全部 L 个整数位移的整数计数表，抽样按随机整数位移直接查表。p_fold 为逐折独立均匀整数位移尺度，p_pat 为同患者共享均匀相位相位尺度（s = floor(u_p * L_f)），单侧上尾 p = (1 + #{null >= obs})/(B+1)。",
            "point_preverify": "每折每张计数表在抽样前先用 np.bincount 直接计数在 s=0 与 4 个随机整数位移上逐值核对相等；再对 s=0 及上述位移核对 eval_prim(计数表) 与基于时间戳 searchsorted 或 bisect 二分闭区间判定的独立字面参考函数 ref_fn 完全一致；且 s=0 的观测命中/误报与已发布 JSON 逐折字段严格相等。支持零报警折（任意位移命中与误报贡献恒为 0，仍保留在分母中）。",
            "point_two_stage": "固定第二级 PD 检测与全部标签/发作区间，只对第一级预测报警窗口索引序列做同样的循环平移，检验第一级预测时机是否优于随机时机；异构两阶段各折 SOP 目标窗 [onset-sop, onset) 直接取已发布 JSON folds_detail.sop 原浮点值；观测命中/误报通过 s=0 JSON 逐折对账与多随机位移独立字面 ref_fn 比对。",
            "stage1_param_discovery": f"异构第一级报警参数：固定 JSON folds_detail.sop 为目标窗，在候选网格（粗网格优先、无通过再扩细网格）内搜索使全部共同患者全部折的逐折命中/误报与时间戳/区间级字段（two_stage_latency、early_latency、alarms、triggered、detector_seconds、rescue_prediction、rescue_detection）与 JSON 100% 相等的参数组合。通过组合按实际报警窗口索引流 w_al 分组（首选组优先含 mmcd/0.1/8/10/1800）；对每组独立跑完整 B={args.n_rep} 双尺度 MC（本次异构共 {n_het_streams_total} 个流 MC，单文件上限 {HET_MAX_STREAMS_MC} 个，超出按参数 repr 字典序截取），主结果表异构行的 p_fold/p_pat 采用所覆盖等价流中的最大（最保守）p 值。全部参数、流数、首选流 p 与范围见 hetero_stream_robustness 与 schemeA_random_all_metrics.csv。",
            "default_aggregate_provenance": "RepNet 默认聚合（patient_aggregate）行以 npz 保存概率复算的报警序列为平移对象；早期内存 modes 记录与 npz 复算之间个别报警发出时刻存在轻微偏移，但预核验已硬断言全部 93/93 折逐折命中与逐折误报与 modes JSON 完全一致（聚合命中率/FPR 亦与 patient_aggregate.json 完全一致），透明记录于 aggregate_tieout_notes。",
            "envelope_pd": "对方案 A 已分组事件包络用 OV 区间包络圆环做连续监测时间平移；包络 [start-1e-4, finish+1e-8]、目标 [onset-1e-4, end+1e-4]、豁免区间 [t_ict-2, t_ict+1e-4] 与原离散判据严格等价（穷举边界测试验证），每折 d=0 与 24+ 随机位移经 OV.preverify_ov_circle 暴力对拍。",
            "scope_limit": "本批检验覆盖方案 A 正式主结果表（表 3-1 全部方案 A 行、表 3-3 全部方案 A 行、表 3-7 全部方案 A 行）、附录表 A-19 宽度 6 行、附录表 A-3 方案 A 行，以及 PD 原生回放主要工作点与方案 A 异构主要工作点；附录 A 的部分参数扫描网格行（fallback 非代表网格行、p×m 12 组网格、置信度 c 其余扫描点）仍为观测值。",
        },
        "aggregate_tieout_notes": tieout_notes,
        "hetero_stream_robustness": robustness_summary,
        "all_metrics": flat_rows,
        "paper_patch_map": patch_rows,
        "paper_table_3_15": main_tbl_rows,
    }
    j_path = out_dir / "schemeA_circular_random_v5_summary.json"
    C.atomic_write_json(j_path, out_json)
    files.append(j_path)

    md = [
        "# 方案 A 正式主结果循环时间平移随机检验（B=5000，双尺度，纯 CPU 离线补算，v5）",
        "",
        f"- 随机重复次数 B={args.n_rep}，随机种子基数 {args.seed}；任务数：点/窗口环任务 {n_point} 个 + 事件包络圆环任务 {n_ov} 个（含多终点与异构等价流稳健性合计 {len(flat_rows)} 行指标记录）。",
        "- 检验前预核验：全部任务的所有折均通过“s=0（或 d=0）观测命中/误报与已发布 JSON 逐折字段硬相等 + 独立字面参考函数多随机位移比对”，全部通过后才允许抽样；运行输出目录为全新目录，未修改任何锁定脚本或早期结果文件。",
        "- `p_fold / p_pat` 中 `p_fold` 为逐折（或逐事件项）独立相位尺度、`p_pat` 为同患者共享相位尺度；双显著 = 两尺度 p 均 <0.05。",
        "- 随机检验统计量与该行报告 Sn 口径一致：除 `det_success` 参考行为病人宏检出率外，其余各行随机 p 检验微平均 fold 命中率；两阶段行平移第一级预测报警序列（第二级检测固定）；PD 事件包络行平移事件包络。方案 A 异构行报告 MC 覆盖等价报警流中的保守 max-p（首选流 p 与范围见第 4 节）。",
    ]
    for tn in tieout_notes:
        md.append(f"- 来源对账备注：{tn}")
    md.extend([
        "",
        "## 1. 新正文汇总表（拟新增为 表 3-15，置于 表 3-14 之后）",
        "",
        "| " + " | ".join(main_hdr) + " |",
        "|" + "|".join(["---"] * len(main_hdr)) + "|",
    ])
    for r in main_tbl_rows[1:]:
        md.append("| " + " | ".join(r) + " |")
    md.extend([
        "",
        "## 2. 原表补丁映射（23 个单元格，全部已核验行键唯一）",
        "",
        "| 表题前缀 | 行匹配 | 列1限定 | 列名 | 新值 | job_id |",
        "|---|---|---|---|---|---|",
    ])
    for r in patch_rows:
        md.append(f"| {r['table_caption_prefix'].strip()} | {r['row_key_substr']} | {r['row_col1_equals']} | {r['col_header']} | {r['new_text']} | {r['job_id']} |")
    md.extend([
        "",
        "## 3. 全部指标（主工作点行为论文采用 p；异构等价流 Alt 行为各流自身 p）",
        "",
        "| job_id | metric | 观测Sn微(命中/折) | 随机期望命中 | p_fold | p_pat | 双显著 | obs_FA(随机均值FA) |",
        "|---|---|---|---|---|---|---|---|",
    ])
    for r in flat_rows:
        fas = "—" if r["obs_fa"] is None else f"{r['obs_fa']}（{r['null_mean_fa_fold']:.1f}）"
        md.append(f"| {r['job_id']} | {r['metric_key']} | {r['obs_sn_micro_pct']:.2f}% ({r['obs_hits']}/{r['n_folds']}) | {r['null_hits_fold_mean']:.2f} | {r['p_fold_fmt']} | {r['p_pat_fmt']} | {'是' if r['double_sig'] else '否'} | {fas} |")
    md.extend(_het_robustness_md_lines(robustness_summary, args.n_rep))
    md_p = out_dir / "SUMMARY.md"
    C.atomic_write_text(md_p, "\n".join(md))
    files.append(md_p)

    zp = out_dir / "schemeA_circular_random_v5_review.zip"
    C.make_zip(zp, files)
    C.publish_review(zp)
    return zp, md_p, j_path

def main():
    ap = argparse.ArgumentParser(description="方案 A 正式主结果循环时间平移随机检验 v5（纯 CPU、只读早期 npz/JSON）")
    ap.add_argument("--base-dir", default=str(Path.home() / "simulation" / "epilepsy_repro_full"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "schemeA_circular_random_20261231_v5"))
    ap.add_argument("--n-rep", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        with C.isolated_review_env():
            _self_test()
            _self_test_hetero_v5()
        return

    t_all = time.time()
    out_dir = Path(args.out).expanduser().resolve()
    base_dir = Path(args.base_dir).expanduser().resolve()
    assert out_dir != base_dir and base_dir not in out_dir.parents and out_dir not in HERE.parents and out_dir != HERE, f"unsafe --out: {out_dir}"
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"--out 目录非空，拒绝覆盖已有结果: {out_dir}")

    print("================================================================================", flush=True)
    print(f"方案 A 正式主结果循环时间平移随机检验 v5（纯 CPU，B={args.n_rep}，双尺度）", flush=True)
    print("阶段 0/1：文件与参数预检 + 逐折 JSON 硬对账 + 抽样前独立参考函数暴力比对（零抽样）...", flush=True)
    pd_cache, rep_cache = {}, {}
    pd_jobs, _pm_unused, job_ptwo = build_pd_family_jobs(base_dir, pd_cache)
    rep_jobs, _pm2 = build_rep_family_jobs(base_dir, rep_cache)
    native_jobs = build_native_pd_jobs(base_dir, pd_cache)

    het_fix_p, het_fix_a, meta_fix = build_het_fixed_jobs(base_dir, rep_cache, pd_cache)
    het_fb_p, het_fb_a, meta_fb = build_het_fallback_jobs(base_dir, rep_cache, pd_cache)
    het_conf_p, meta_conf = build_het_confidence_job(base_dir, rep_cache, pd_cache)
    het_primary_jobs = het_fix_p + het_fb_p + het_conf_p
    het_alt_jobs = het_fix_a + het_fb_a
    het_metas = meta_fix + meta_fb + meta_conf

    ov_jobs = [j for j in pd_jobs if j["kind"] == "ov_env"] + [job_ptwo]
    point_jobs = (
        [j for j in pd_jobs if j["kind"] == "point"]
        + rep_jobs + native_jobs + het_primary_jobs + het_alt_jobs
    )
    n_folds_checked = sum(len(j["fold_recs"]) for j in point_jobs) + sum(len(j["models"]) for j in ov_jobs)
    print(f"[phase 0/1 预核验全部通过] 点任务 {len(point_jobs)} 个（含异构主任务 {len(het_primary_jobs)}、异构等价流补充任务 {len(het_alt_jobs)}）、包络圆环任务 {len(ov_jobs)} 个；累计折级对账 {n_folds_checked} 折次；耗时 {time.time()-t_all:.1f}s。", flush=True)
    print(f"阶段 2：开始 Monte Carlo B={args.n_rep}（双尺度）...", flush=True)
    results, flat_rows, m_index = run_all_mc(point_jobs, ov_jobs, args.n_rep, args.seed)
    robustness_summary = apply_hetero_stream_robustness(m_index, flat_rows, het_metas, args.n_rep)
    patch_rows = build_patch_rows(m_index)
    main_tbl_rows = build_main_summary_table_rows(m_index)

    zp, md_p, j_p = write_outputs_and_zip(
        out_dir, args, m_index, flat_rows, patch_rows, main_tbl_rows,
        len(point_jobs), len(ov_jobs), n_folds_checked,
        tieout_notes=[j["tieout_note"] for j in (point_jobs + ov_jobs) if j.get("tieout_note")],
        robustness_summary=robustness_summary,
    )
    print(f"\nSCHEME A CIRCULAR RANDOM V5 DONE in {time.time()-t_all:.1f}s -> zip={zp}\nMD={md_p}\nJSON={j_p}", flush=True)

# ==================== Local self-test (synthetic data only, <20s, no server files touched) ====================



def _self_test():

    t0 = time.time()

    from collections import deque



    assert fmt_p(1.0 / 5001.0, 5000) == "≤0.0002"

    assert fmt_p(0.04523, 5000) == f"{0.04523:.4g}"



    rng = np.random.default_rng(123)

    # 1) Postprocess replicas vs literal deque implementations

    for _ in range(20):

        L = int(rng.integers(1, 300))

        times = 1000.0 + np.cumsum(rng.choice([15.0, 15.0, 15.0, 17.0, 22.0], size=L))

        probs = rng.uniform(0.0, 1.0, size=L)

        for thr in (0.3, 0.7):

            al = sweep_alarms_rep(times, probs, thr, 3, 5, refractory=45.0)

            dq = deque(maxlen=5)

            ref = []

            last = -1e18

            for t, p in zip(times.tolist(), probs.tolist()):

                dq.append(p >= thr)

                if len(dq) == 5 and sum(dq) >= 3 and t - last >= 45.0:

                    ref.append(t)

                    last = t

            assert al == ref

        pal = pd_alarms_q(times, probs, 0.5, 3, 5)

        dq = deque(maxlen=5)

        refp = []

        for t, p in zip(times.tolist(), probs.tolist()):

            dq.append(p >= 0.5)

            if len(dq) == 5 and sum(dq) >= 3:

                refp.append(t)

        assert pal == refp



    # group_events_pd independent check with simple positive index slicing

    for _ in range(50):

        times = 100.0 + np.cumsum(rng.choice([2.0, 2.0, 3.0, 5.0, 40.0], size=200))

        pos = rng.random(200) < 0.08

        evs = group_events_pd(times, pos, 2.0, 30.0)

        # independent brute over positive positions with explicit pairwise merge rules

        pidx = [i for i, x in enumerate(pos.tolist()) if x]

        groups = []

        for i in pidx:

            if not groups:

                groups.append([i, i])

            elif times[i] - times[groups[-1][1]] <= 2.0:

                groups[-1][1] = i

            else:

                groups.append([i, i])

        merged = []

        for s0, s1 in groups:

            a, b = float(times[s0]), float(times[s1])

            if merged and a - merged[-1][1] < 30.0:

                merged[-1] = (merged[-1][0], max(merged[-1][1], b))

            else:

                merged.append((a, b))

        assert evs == merged



    # point_region_vec vs literal scalar point_region

    seiz = [(5000.0, 5040.0), (9000.0, 9060.0), (14000.0, 14020.0)]

    ts_test = np.array([1000.0 + 13.0 * i for i in range(2000)])



    def point_region_scalar(t):

        for o, _e in seiz:

            if (o - 2100.0) <= t < (o - 300.0):

                return 1

        for o, e in seiz:

            if (o - 14400.0) <= t < (e + 14400.0):

                return -1

        return 0



    pv = point_region_vec(ts_test, seiz)

    assert all(int(pv[i]) == point_region_scalar(float(ts_test[i])) for i in range(len(ts_test)))



    # gate_arrays_for_adaptive vs scalar gate_for_alarm

    p_mode = rng.uniform(0, 1, size=500)

    base, mcd, mmcd = rng.uniform(0, 1, size=500), rng.uniform(0, 1, size=500), rng.uniform(0, 1, size=500)

    act_v, gate_v = gate_arrays_for_adaptive(p_mode, base, mcd, mmcd, 1800.0, 0.15, 2.0, 600.0, 3900.0)



    def gate_scalar(idx):

        unc = 0.5 * (abs(float(base[idx]) - float(mcd[idx])) + abs(float(mcd[idx]) - float(mmcd[idx])))

        conf = float(p_mode[idx]) * max(0.0, 1.0 - 2.0 * unc)

        conf = min(1.0, max(0.0, conf))

        if conf < 0.15:

            return False, 0.0

        g = 600.0 + (3900.0 - 600.0) * (1.0 - conf)

        g = max(g, 1800.0 + 300.0)

        g = min(g, 3900.0)

        return True, float(g)



    for i in range(500):

        a_s, g_s = gate_scalar(i)

        assert bool(act_v[i]) == a_s

        if a_s:

            assert abs(float(gate_v[i]) - g_s) < 1e-9



    # 2) Exhaustive boundary equivalence for OV envelope paddings

    for onset_off, end_off in ((0.0, 0.0), (0.5, -0.3), (1.0, 2.7)):

        onset, end = 1400.0 + onset_off, 1440.0 + end_off

        times = np.arange(1000.0, 3000.0, 2.0)

        ictal_mask = np.zeros(len(times), dtype=bool)

        ictal_mask[200:215] = True

        all_ictal = C.merge_intervals([(float(t) - 2.0, float(t) + 1e-4) for t in times[ictal_mask]])

        t_iv = [(onset - 1e-4, end + 1e-4)]

        for i0 in range(190, 230):

            for i1 in range(i0, i0 + 10):

                a0, b0 = float(times[i0]), float(times[i1])

                oh = int(a0 <= end and b0 >= onset)

                ofa = int(not np.any(ictal_mask & (times >= a0) & (times <= b0)))

                E = (a0 - 1e-4, b0 + 1e-8)

                t_ov = sum(max(0.0, min(E[1], b) - max(E[0], a)) for a, b in t_iv)

                i_ov = sum(max(0.0, min(E[1], b) - max(E[0], a)) for a, b in all_ictal)

                assert (oh, ofa) == (int(t_ov > 1e-6), int(i_ov <= 1e-6)), ("boundary equiv fail", a0, b0)



    # 3) Synthetic PD streams through build_ov_env_job (summarize, paper_det, paper_two) + OV MC

    synth_pd = []

    for pi in range(3):

        for k in range(2):

            base = 1_000_000.0 + pi * 100_000.0 + k * 30_000.0

            onset, end = base + 2500.0, base + 2550.0

            times = base + 2.0 * np.arange(5000, dtype=np.float64)

            det = np.zeros((len(times), 11), dtype=np.float64)

            det[:, 0] = 0.8

            det[:, 1:4] = 0.03

            det[:, 7:] = 0.02

            # positive bursts including one touching onset boundary and one false burst

            for b0, b1, cl in ((onset - 30.0, onset + 40.0, 4), (onset - 1200.0, onset - 1180.0, 5), (onset + 500.0, onset + 540.0, 6)):

                m = (times >= b0) & (times <= b1)

                det[m, :] = 0.05

                det[m, cl] = 0.85

            ict = (times >= onset) & (times <= end)

            pred = np.full(len(times), 0.2, dtype=np.float64)

            pred[(times >= onset - 900.0) & (times <= onset - 100.0)] = 0.85

            synth_pd.append({

                "p": f"chb0{pi + 1}", "heldout": k, "onset": onset, "end": end, "sop": 1800.0,

                "L": len(times), "times": times, "pred": pred, "det": det,

                "auc_labels": np.where((times >= onset - 300.0) & (times <= onset), 1, np.where(ict, -1, 0)),

                "is_ictal": ict, "fjson": {"det_success": bool(np.any((det.argmax(1) >= 4) & (det.argmax(1) <= 6) & ict))},

            })



    for kind_spec in ("summarize", "paper_det", "paper_two"):

        dmap = {}

        for st in synth_pd:

            times, det, ict = st["times"], st["det"], st["is_ictal"]

            onset, end = st["onset"], st["end"]

            det_pos = (det.argmax(axis=1) >= 4) & (det.argmax(axis=1) <= 6)

            if kind_spec in ("summarize", "paper_det"):

                evs = group_events_pd(times, det_pos, 2.0, 30.0)

            else:

                pal = pd_alarms_q(times, st["pred"], 0.5, 9, 15)

                ivs = activation_intervals_pd(pal, onset, end, st["sop"])

                evs = []

                for a, b in ivs:

                    mk = (times >= a) & (times <= b)

                    if np.any(mk):

                        evs.extend(group_events_pd(times[mk], det_pos[mk], 2.0, 30.0))

            hit = int(any(a <= end and b >= onset for a, b in evs))

            fa = 0

            for a, b in evs:

                if not np.any(ict & (times >= a) & (times <= b)):

                    fa += 1

            fk = (st["p"], st["heldout"])

            if kind_spec == "summarize":

                dmap[fk] = {"event_success": bool(hit), "false_events": fa, "event_count": len(evs)}

            elif kind_spec == "paper_det":

                dmap[fk] = {"detector_success": bool(hit), "detector_false_events": fa, "detector_events": len(evs), "detector_hours": float(np.sum(~ict) * 2.0 / 3600.0)}

            else:

                dmap[fk] = {"two_stage_success": bool(hit), "two_stage_false_events": fa, "two_stage_events": len(evs)}

        job_o = build_ov_env_job(f"SELF_{kind_spec}", "T", "self", synth_pd, dmap, kind_spec, [], "self", "pooled")

        sc = run_ov_env_job_mc(job_o, 100, 17)

        assert sc["fold"][0]["obs_hits"] == sum(int(x) for x in [m["hit"] for m in job_o["models"]])

        assert 0.0 < sc["fold"][0]["p"] <= 1.0 and sc["patient"][0]["p_fmt"]



    # 4) Synthetic point job with mask adapter + composite prim-table eval / literal ref + late-binding stress

    def _mk_comp_ep(const_b):

        def eval_prim(P):

            h = ((np.asarray(P["mA"]) > 0) & (np.asarray(P["mB"]) > 0)) | (np.asarray(P["mC"]) > 0)

            if const_b:

                h = h | (np.asarray(P["mA"]) > 2)

            f = np.asarray(P["fm"], dtype=np.int64)

            return h, None

        return eval_prim



    def _mk_comp_ref(a0, a1, b0, b1, c0, c1, const_b):

        def ref_fn(ts_2d):

            hs = []

            for row in ts_2d:

                inA = any((a0 <= float(t) < a1) for t in row)

                inB = any((b0 <= float(t) < b1) for t in row)

                nB = sum(1 for t in row if (b0 <= float(t) < b1))

                inC = any((c0 <= float(t) < c1) for t in row)

                h = (inA and inB) or inC

                if const_b and inA and nB >= 3:

                    h = True

                hs.append(bool(h))

            return np.array(hs, dtype=bool), None

        return ref_fn



    fold_recs = []

    for i in range(8):

        L = 300

        t_arr = 100_000.0 + i * 7000.0 + np.cumsum(rng.choice([2.0, 2.0, 5.0, 2.0], size=L))

        w_al = np.sort(rng.choice(L, size=40, replace=False)).astype(np.int64)

        base_i = 100_000.0 + i * 7000.0

        a0, a1 = base_i + 20.0, base_i + 180.0

        b0, b1 = base_i + 200.0, base_i + 380.0

        c0, c1 = base_i + 400.0, base_i + 480.0

        mA = (t_arr >= a0) & (t_arr < a1)

        mB = (t_arr >= b0) & (t_arr < b1)

        C_m = (t_arr >= c0) & (t_arr < c1)

        fm = np.zeros(L, dtype=bool)

        fm[10:30] = True

        const_b = (i % 2 == 0)

        ep = _mk_comp_ep(const_b)

        rf = _mk_comp_ref(a0, a1, b0, b1, c0, c1, const_b)

        o_h = int(rf(t_arr[w_al][None, :])[0][0])

        m_comp = {"key": "comp", "cn": "comp", "stat": "micro", "obs_hit": o_h, "obs_fa": None, "fa_hours": 0.0, "eval_prim": ep, "ref_fn": rf}

        fold_recs.append({"p": f"chb0{(i // 2) + 1}", "L": L, "times": t_arr, "w_al": w_al,

                          "prim_masks": {"mA": mA, "mB": mB, "mC": C_m, "fm": fm}, "metrics": [m_comp]})

    job_p = build_point_job("SELF_PT", "测试", "self", fold_recs)

    s1 = run_point_job_mc(job_p, 200, 999)

    s2 = run_point_job_mc(job_p, 200, 999)

    assert s1["fold"][0]["p"] == s2["fold"][0]["p"]

    assert 0.0 < s1["fold"][0]["p"] <= 1.0 and 0.0 < s1["patient"][0]["p"] <= 1.0

    assert s1["fold"][0]["obs_hits"] == sum(fr["metrics"][0]["obs_hit"] for fr in fold_recs)



    fold_auto = []

    for i in range(4):

        L = 200

        t_arr = 200_000.0 + i * 5000.0 + 2.0 * np.arange(L)

        hm2 = (t_arr > 200_100.0) & (t_arr < 200_160.0)

        fm2 = (t_arr > 200_300.0) & (t_arr < 200_400.0)

        w_al2 = np.array([20, 30, 80, 90, 150], dtype=np.int64)

        fold_auto.append({"p": f"chb0{i+1}", "L": L, "times": t_arr, "w_al": w_al2,

                          "metrics": [{"key": "main", "cn": "m", "stat": "micro", "obs_hit": int(hm2[w_al2].any()), "obs_fa": int(fm2[w_al2].sum()), "fa_hours": 20.0, "hit_mask": hm2, "fa_mask": fm2}]})

    job_auto = build_point_job("SELF_AUTO", "测试", "auto", fold_auto)

    sa = run_point_job_mc(job_auto, 200, 321)

    assert 0.0 < sa["fold"][0]["p"] <= 1.0 and sa["fold"][0]["obs_hits"] == sum(f["metrics"][0]["obs_hit"] for f in fold_auto)



    # 5) Patch map & curated 28-row summary table key completeness against real builder IDs

    real_point_main_ids = [

        "PD_DET_AGG_DETSUCCESS", "PD_PRED_MAIN05", "PD_PRED_PAPER_PRED",

        "REP_AGG_原协议_base", "REP_AGG_原协议_mcd", "REP_AGG_原协议_mmcd", "REP_SWEEP_ORIG",

        "REP_AGG_strict_v2_base", "REP_AGG_strict_v2_mcd", "REP_AGG_strict_v2_mmcd", "REP_SWEEP_STRICT",

        "REP_W8_ORIG", "REP_W32_ORIG", "REP_W8_STRICT", "REP_W32_STRICT",

        "PD_NAT_NAT_NONE", "PD_NAT_NAT_BOTH_C", "PD_NAT_NAT_GATE_C",

        "HET_FIX_ORIG", "HET_FIX_STRICT", "HET_FB_BOTH_ORIG", "HET_FB_BOTH_STRICT", "HET_FB_GATED", "HET_CONF_C015",

        "PD_DET_OV_MAIN", "PD_DET_PAPER_DETONLY", "PD_DET_RESCONV", "PD_PAPER_TWO_STAGE",

    ]

    dummy_m = {

        "obs_hits": 50, "n_folds": 100, "obs_sn_micro": 0.5, "obs_sn_macro": 0.5,

        "null_sn_micro": 0.3, "null_sn_macro": 0.3, "null_hits_mean": 30.0, "p_fmt": "≤0.0002", "p": 0.0001, "stat": "micro",

    }

    m_index_mock = {}

    for jid in real_point_main_ids:

        for mk in ("main", "early", "rescue", "combined", "stage1", "two_stage"):

            m_index_mock[(jid, mk)] = (dict(dummy_m), dict(dummy_m))

    pr = build_patch_rows(m_index_mock)

    mt = build_main_summary_table_rows(m_index_mock)

    assert len(pr) == 23 and len(mt) == 29

    # Verify all patch job_ids exist in real_point_main_ids (catches any job_id typo in build_patch_rows)

    real_set = set(real_point_main_ids)

    assert all(r["job_id"] in real_set for r in pr)

    keys_needed = set()

    # Re-run main summary with strict m_index that raises on unknown job_id not in real_set

    class _StrictMap(dict):

        def __getitem__(self, k):

            assert k[0] in real_set, f"unknown job_id in main summary spec: {k[0]}"

            return super().__getitem__(k)

    sm = _StrictMap(m_index_mock)

    mt2 = build_main_summary_table_rows(sm)

    assert len(mt2) == 29



    print(f"SCHEME A SELF-TEST PASSED in {time.time()-t0:.2f}s (postprocess replicas, boundary equivalence, 3 OV envelope modes, point engine, patch & main-table key checks)", flush=True)





def _het_robustness_md_lines(robustness_summary, B):
    if not robustness_summary:
        return []
    lines = [
        "",
        "## 4. 方案 A 异构第一级参数搜索与多等价报警流稳健性明细",
        "",
        "口径说明：异构两阶段各折目标窗固定取已发布 JSON 的 `folds_detail.sop`（`[onset-sop, onset)`），第二级 PD 检测与全部标签固定，仅平移第一级报警流。参数搜索要求候选参数在该 JSON 全部共同患者全部折上的逐折命中/误报以及时间戳/区间级字段与 JSON 100% 相等。通过参数按实际报警窗口索引流 `w_al` 分组；首选组优先包含文档默认参数（`mmcd, th=0.1, k=8, n=10, refr=1800`）的组。对最多 8 个不同 `w_al` 组各跑完整双尺度 MC；正文 `表 3-15` 与汇总行的 `p_fold / p_pat` 采用这些 MC 覆盖等价流中的最大（最保守）p 值，`首选流 p` 与各流范围同时列出以便审计。",
        "",
        "| 工作点 | 通过参数组数 | 不同w_al流总数 | 本次MC覆盖流数 | 是否截断 | 首选参数 |",
        "|---|---|---|---|---|---|",
    ]
    for s in robustness_summary:
        lines.append(f"| {s['tag']} | {s['n_passing_param_tuples']} | {s['n_distinct_wal_streams_total']} | {s['n_streams_mc_evaluated']} | {'是' if s['stream_mc_capped'] else '否'} | `{json.dumps(s['preferred_param'], ensure_ascii=False)}` |")
    lines.extend([
        "",
        "| 工作点 | 指标 | 观测命中/折 | 首选流 p_fold / p_pat | MC 覆盖流 p_fold 范围 | MC 覆盖流 p_pat 范围 | 论文采用保守 p_fold / p_pat | 双显著 | 各覆盖流双显著结论一致 |",
        "|---|---|---|---|---|---|---|---|---|",
    ])
    for s in robustness_summary:
        for mk, m in s["metrics"].items():
            pf_pref = fmt_p(m["p_fold_preferred_stream"], B)
            pp_pref = fmt_p(m["p_pat_preferred_stream"], B)
            pf_rng = f"{fmt_p(m['p_fold_min_across_mc_streams'], B)}~{fmt_p(m['p_fold_max_across_mc_streams'], B)}"
            pp_rng = f"{fmt_p(m['p_pat_min_across_mc_streams'], B)}~{fmt_p(m['p_pat_max_across_mc_streams'], B)}"
            lines.append(
                f"| {s['tag']} | {mk} | {m['obs_hits']}/{m['n_folds']} | "
                f"{pf_pref} / {pp_pref} | {pf_rng} | {pp_rng} | "
                f"{m['p_fold_fmt_used']} / {m['p_pat_fmt_used']} | {'是' if m['double_sig_used'] else '否'} | {'是' if m['double_sig_agree_across_all_mc_streams'] else '否'} |"
            )
    lines.append("")
    return lines

def _self_test_hetero_v5():
    rng = np.random.default_rng(20261231)
    for _ in range(40):
        L = int(rng.integers(20, 500))
        times = 1000.0 + np.cumsum(rng.choice([10.0, 15.0, 15.0, 20.0], size=L))
        probs = rng.uniform(0.0, 1.0, size=L)
        for thr, k, n, refr in ((0.1, 8, 10, 1800.0), (0.3, 5, 10, 0.0), (0.15, 9, 15, 45.0)):
            a = kofn_fast(times, probs, thr, k, n, refr).tolist()
            b = sweep_alarms_rep(times, probs, thr, k, n, refractory=refr)
            assert a == b
    # merge_seconds check vs brute coverage sampling on integer grid
    for _ in range(50):
        ivs = [(int(x), int(x) + int(y) + 1) for x, y in zip(rng.integers(0, 100, size=20), rng.integers(0, 15, size=20))]
        got = _merge_seconds_lit(ivs)
        cov = set()
        for a, b in ivs:
            for t in range(a, b):
                cov.add(t)
        assert abs(got - float(len(cov))) < 1e-9

    # Mock m_index + flat_rows with 2 equivalent streams to verify conservative max-p override
    tag = "HET_FIX_ORIG"
    m_index, flat_rows = {}, []
    for jid, pf, pp in ((tag, 0.01, 0.02), (f"{tag}__S1", 0.08, 0.03)):
        mf = {"key": "stage1", "cn": "s1", "stat": "micro", "obs_hit": 8, "obs_hits": 8, "n_folds": 10, "obs_sn_micro": 0.8,
              "obs_sn_macro": 0.8, "null_hits_mean": 4.0, "null_sn_micro": 0.4, "p": pf, "p_fmt": fmt_p(pf, 5000),
              "obs_fa": 2, "null_mean_fa": 3.0, "fa_hours": 100.0, "obs_far_pooled": 0.02, "obs_far_fold_mean": 0.02,
              "null_far_pooled_mean": 0.03, "null_fold_far_mean": 0.03}
        mp = dict(mf)
        mp["p"], mp["p_fmt"] = pp, fmt_p(pp, 5000)
        m_index[(jid, "stage1")] = (mf, mp)
        m_index[(jid, "two_stage")] = (dict(mf, key="two_stage"), dict(mp, key="two_stage"))
        for mkey in ("stage1", "two_stage"):
            m0 = m_index[(jid, mkey)][0]
            flat_rows.append({"job_id": jid, "metric_key": mkey, "family": "方案A异构" if jid == tag else "方案A异构等价流",
                              "p_fold": m0["p"], "p_pat": m_index[(jid, mkey)][1]["p"],
                              "p_fold_fmt": m0["p_fmt"], "p_pat_fmt": m_index[(jid, mkey)][1]["p_fmt"],
                              "double_sig": bool(m0["p"] < 0.05 and m_index[(jid, mkey)][1]["p"] < 0.05)})
    metas = [{
        "tag": tag, "label_cn": "test", "json": "x.json", "kind": "fixed", "mkeys": ["stage1", "two_stage"],
        "job_ids_mc": [tag, f"{tag}__S1"], "n_passing_param_tuples": 5, "n_distinct_wal_streams_total": 2,
        "n_streams_mc_evaluated": 2, "stream_mc_capped": False, "used_fine_grid": False,
        "preferred_param": {"mode": "mmcd", "threshold": 0.1, "k": 8, "n": 10, "refractory": 1800.0},
    }]
    summ = apply_hetero_stream_robustness(m_index, flat_rows, metas, 5000)
    mf_u, mp_u = m_index[(tag, "stage1")]
    assert abs(mf_u["p"] - 0.08) < 1e-15 and abs(mp_u["p"] - 0.03) < 1e-15
    assert abs(mf_u["p_preferred_stream"] - 0.01) < 1e-15
    pr_row = [r for r in flat_rows if r["job_id"] == tag][0]
    alt_row = [r for r in flat_rows if r["job_id"] == tag + "__S1"][0]
    assert abs(pr_row["p_fold"] - 0.08) < 1e-15 and not pr_row["double_sig"]
    assert abs(alt_row["p_fold"] - 0.08) < 1e-15
    assert all(set(r.keys()) == set(flat_rows[0].keys()) for r in flat_rows)
    assert summ[0]["metrics"]["stage1"]["double_sig_used"] is False and summ[0]["metrics"]["stage1"]["double_sig_agree_across_all_mc_streams"] is False
    assert len(_het_robustness_md_lines(summ, 5000)) > 5


if __name__ == "__main__":

    main()

