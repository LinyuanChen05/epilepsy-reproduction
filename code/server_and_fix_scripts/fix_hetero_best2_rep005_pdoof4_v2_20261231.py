#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""异构“预测+检测”事后最佳组合离线联测：RepNet th=0.05 (C2口径来源) 门控 + PDNet 重叠豁免 OOF(预算4.0/h) 门内确认。

NEW standalone script; 纯 CPU；只读已有正式运行概率缓存与已发布 OOF 阈值表；不修改任何锁定脚本、缓存或旧输出目录。
组合性质声明（所有输出表均带 post_hoc 标记）：
  - 第一级 RepNet 方案 B（全局 <15 min 合并，main_v4）严格因果 MMCD（D=2 causal）在 th=0.05 的 C2 87.00% 是事后低阈值扫描点，非预注册主工作点（预注册为 0.5）。
  - 第二级 PDNet 检测在允许重叠豁免判据 + 无偏 OOF 选参的目标 FAR 预算 4.0/h 下 Sn 88.78% (87/98) 是 4 档预算里最高的一档；
    虽然每折阈值只用其他折（N-1 折）选出（单折层面无泄漏），但把预算 4.0/h 挑出来与 th=0.05 拼在一起属于事后组合。
  - 配对只用 [onset,end] 精确相等的 75 对零泄漏配对（17 个共同患者，fix_hetero_repnet_pdnet_clean_20261230.find_strict_pairs），绝不按 fold 下标配对。
  - 三套口径并列输出，全部配 B=5000 循环时间平移随机检验（pair 与 patient 双尺度），且所有圆环模型在第一次 Monte Carlo 前全部暴力区间代数对拍通过：
      1) C2 包络覆盖口径（复用 HC = fix_hetero_c2_convention_20261230.py，共享 false_domain 分母）
      2) 允许重叠豁免事件口径（复用 OV = fix_pdnet_det_overlap_4emit_v2_20261231.py 的包络与包络圆环；目标窗分别为 [-35m,-5m)∩M 与 [onset,end]，误报豁免为与 all_ictal 重叠 >1e-6s，分母为 M 扣除 all_ictal 后的小时数）
      3) 用户通知点口径（复用 HP = fix_hetero_repnet_pdnet_clean_20261230.py；Strategy A 门起点通知与 Strategy B 门内 PD 确认时刻通知）

运行前硬对账（任一不过立即中止，绝不抽样）：
  - 第一级全 100 折 C2 @ th=0.05 必须重现 87/100、FA=243、FAR=0.6901677136/h（若本地存在 c2_lowthr_summary.json 亦逐项核对）。
  - 第二级按 overlap_oof_chosen_per_fold.csv 中预算 4.0/h 的每折 chosen_ci 在无门控全 98 折重放，必须重现 87/98 (88.78%)、FA=2073、FAR=2.1749032808/h（若存在 overlap_oof_summary.csv 亦逐项核对）；
    且对每一对校验 CSV 所用 PD 流与配对 PD 流 times/det 完全一致，确保 fold_k 与 heldout 一一对应。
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
from collections import Counter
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
assert not torch.cuda.is_available() and not torch.cuda.is_initialized(), "Strictly CPU-only (CUDA_VISIBLE_DEVICES=-1)."

import fix_common_20261229 as C
import fix_pdnet_det_pathA_offline_20261230 as PA
import fix_repnet_v4_rescore_conventions_20261230 as RC
import fix_hetero_repnet_pdnet_clean_20261230 as HP
import fix_hetero_c2_convention_20261230 as HC
import fix_pdnet_det_overlap_4emit_v2_20261231 as OV

for _mod, _fn in (
    (C, "fix_common_20261229.py"), (PA, "fix_pdnet_det_pathA_offline_20261230.py"),
    (RC, "fix_repnet_v4_rescore_conventions_20261230.py"), (HP, "fix_hetero_repnet_pdnet_clean_20261230.py"),
    (HC, "fix_hetero_c2_convention_20261230.py"), (OV, "fix_pdnet_det_overlap_4emit_v2_20261231.py"),
):
    assert Path(_mod.__file__).resolve() == (HERE / _fn).resolve(), f"unexpected module path {_mod.__file__}"

POST_HOC_NOTE = (
    "事后组合（非预注册）：第一级 RepNet 因果 MMCD th=0.05 为事后低阈值扫描点；第二级 PDNet 重叠豁免 OOF 预算 4.0/h "
    "为 4 档预算中事后挑选档（每折阈值本身仅用其他折 OOF 选出）。"
)
REP_MAC_PER_15S = 42_016_864.0
PD_DET_MAC_PER_2S = 7_373_504.0
MAC_BASE_PER_SEC = REP_MAC_PER_15S / 15.0 / 1e6
MAC_DET_PER_SEC = PD_DET_MAC_PER_2S / 2.0 / 1e6

# Analytic per-stage MACs cross-check against verified report budget C(d)=2.8011+d*3.6868 M MACs/s
assert abs(MAC_BASE_PER_SEC - 2.801124266666667) < 1e-12
assert abs(MAC_DET_PER_SEC - 3.686752) < 1e-12

C2_METHOD_CN = {
    "S1_C2_Rep_alone": "参照：RepNet 单独 C2（th=0.05 段包络 ∩ M）",
    "PD_alone_OOF_C2": "参照：PDNet 常开单独（每折 OOF ci 包络 ∩ M，C2 口径）",
    "Strategy_A_C2_gate_only": "参照：仅门控开启区间本身（无 PD 确认，看门覆盖上限）",
    "Strategy_B_C2": "两级串联：RepNet(th=0.05) 门控 + 门内 PD(OOF ci) 确认（C2 口径）",
}
OV_METHOD_CN = {
    "PD_alone_OOF_ex": "参照：PDNet 常开单独（每折 OOF ci，允许重叠豁免）",
    "PD_fixed05_alone_ex": "参照：PDNet 常开单独（固定 argmax/0.5/refr30，允许重叠豁免）",
    "Strategy_B_ex": "两级串联：RepNet(th=0.05) 门控 + 门内 PD(OOF ci) 确认（允许重叠豁免）",
}
PT_METHOD_CN = {
    "S1_Rep_issue_point": "参照：RepNet 原始段发出时刻点（th=0.05，公共域 M 内）",
    "PD_alone_OOF_point": "参照：PDNet 常开单独发出点（每折 OOF ci，公共域 M 内）",
    "Strategy_A_point": "策略 A（门起点立即通知用户）",
    "Strategy_B_point": "策略 B（门内 PD 确认后才通知用户）",
}


def _sec(iv):
    return float(sum(float(b) - float(a) for a, b in iv))


def _merge_gap(ivs, gap=1e-4):
    pts = sorted((float(a), float(b)) for a, b in ivs if float(b) - float(a) > 1e-12)
    if not pts:
        return []
    out = [list(pts[0])]
    for a, b in pts[1:]:
        if a - out[-1][1] <= gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(float(a), float(b)) for a, b in out]


def _dom_pieces_from_intervals(ivs, dom, merge_gap_sec=1e-4, min_piece_sec=1e-5):
    """Clip raw intervals to dom (M) such that every returned piece lies inside ONE dom piece,
    pieces are sorted and pairwise disjoint, and tiny boundary slivers <= min_piece_sec are merged (never dropped)."""
    dom_m = C.merge_intervals(dom)
    base = _merge_gap(ivs, gap=merge_gap_sec)
    raw_pieces = C.intersect_intervals(base, dom_m)
    pieces = _merge_gap(raw_pieces, gap=min_piece_sec)
    out = []
    for a, b in pieces:
        if b - a > min_piece_sec:
            # Guarantee each piece lies inside a single dom piece even after tiny-gap merge
            for ma, mb in dom_m:
                lo, hi = max(a, ma), min(b, mb)
                if hi - lo > min_piece_sec:
                    out.append((float(lo), float(hi)))
    out = _merge_gap(out, gap=min_piece_sec)
    final = []
    for a, b in out:
        if b - a > min_piece_sec:
            final.append((float(a), float(b)))
    for i in range(len(final) - 1):
        assert final[i][1] <= final[i + 1][0] + 1e-6, ("pieces overlap after clean", final[i], final[i + 1])
    for a, b in final:
        assert any(ma - 1e-6 <= a and b <= mb + 1e-6 for ma, mb in dom_m), ("piece outside single M piece", a, b)
    return final


def _in_M(arr, M):
    a = np.asarray(arr, dtype=np.float64)
    if a.size == 0:
        return np.empty(0, dtype=np.float64)
    return a[HP.h_open_mask(a, M)]


def build_gate(spec_kind, gate_sec, cond_iv, issue_ts, M):
    """Return (G_raw, G_open, gate_duty_pct, U_A_points). G_open subset of M asserted."""
    if spec_kind == "env_C2":
        G_raw = C.merge_intervals(cond_iv)
    elif spec_kind == "run_G":
        ts_in = _in_M(issue_ts, M)
        G_raw = C.merge_intervals([(float(t), float(t) + float(gate_sec)) for t in ts_in])
    else:
        raise ValueError(f"unknown gate kind {spec_kind}")
    G_open = C.intersect_intervals(G_raw, M)
    assert abs(_sec(G_open) - _sec(C.intersect_intervals(G_open, M))) < 1e-4, "G_open not subset of M"
    duty = 100.0 * C.interval_hours(G_open) / C.interval_hours(M)
    U_A = np.array([float(g[0]) for g in G_raw if HP.h_open_mask(np.array([float(g[0])], dtype=np.float64), M)[0]],
                   dtype=np.float64)
    if len(U_A):
        assert bool(HP.h_open_mask(U_A, M).all()), "Strategy A start outside M"
    return G_raw, G_open, duty, U_A


def stage2_pd_events(st_P, ci, eff_event_gap, G_open=None):
    cfg = PA.FIXED_CONFIGS[int(ci)]
    active_mask = HP.h_open_mask(st_P["times"], G_open) if G_open is not None else None
    ev = C.group_detection_events(
        st_P["times"], st_P["det"], seg_ids=st_P["seg"], expected_dt=st_P["step_sec"],
        event_gap=float(eff_event_gap), refractory=float(cfg["refractory"]),
        decision=cfg["decision"], prob_threshold=float(cfg["thr"]), active_mask=active_mask,
    )
    envs = [(float(e["t"]) - float(st_P["step_sec"]), float(e["t_end"])) for e in ev]
    ts = np.array([float(e["t"]) for e in ev], dtype=np.float64)
    return cfg, ev, envs, ts


def load_oof_chosen_map(csv_path, budget):
    p = Path(csv_path).expanduser()
    if not p.is_file():
        raise RuntimeError(
            f"missing OOF chosen CSV: {p}\n请确认服务器已跑完 fix_pdnet_det_overlap_4emit_v2_20261231.py，"
            f"或用 --oof-chosen-csv 指定 overlap_oof_chosen_per_fold.csv 的实际路径。"
        )
    with open(p, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    sel = [r for r in rows if abs(float(r["budget_target_far"]) - float(budget)) < 1e-9]
    assert len(sel) == 98, f"expected 98 rows for budget {budget}, got {len(sel)} in {p}"
    chosen, labels = {}, {}
    for r in sel:
        key = (str(r["patient"]), int(r["fold_k"]))
        assert key not in chosen, f"duplicate OOF key {key}"
        ci = int(r["chosen_ci"])
        assert ci in OV.OOF_CAND_CIS, f"ci {ci} not in OOF_CAND_CIS {OV.OOF_CAND_CIS}"
        assert PA.cfg_label(PA.FIXED_CONFIGS[ci]) == r["chosen_label"], ("ci/label mismatch", ci, r["chosen_label"])
        chosen[key] = ci
        labels[key] = r["chosen_label"]
    return chosen, labels


def run_anchors_and_load_pd(args):
    t0 = time.time()
    # --- Stage-1 anchor on all 100 RepNet folds via locked RC contexts & C2 scorer ---
    rep_run = Path(args.rep_run_dir).expanduser().resolve()
    rs = json.loads((rep_run / "summary.json").read_text(encoding="utf-8"))
    assert int(rs["total_folds"]) == 100 and not rs["allow_partial"]
    contexts, _, _ = RC.build_fold_contexts(rs, rep_run, args.rep_cache, 100)
    mmcd_d = int(rs["mmcd_D"])
    k_p, n_p = int(contexts[0]["k_pred"]), int(contexts[0]["n_pred"])
    refr_r = float(contexts[0]["refractory"])
    probs = [C.apply_mmcd(c["st"]["pred_mc1"], c["st"]["seg"], D=mmcd_d, causal=True) for c in contexts]
    rows, cond_by_onset, issue_by_onset, st_by_onset = [], {}, {}, {}
    for ci in range(len(contexts)):
        c = contexts[ci]
        raw = RC._verify_cond_against_official(c["st"], probs[ci], k_p, n_p, float(args.rep_thr), refr_r)
        m, _me = RC.score_convention("C2", c, raw)
        m["patient"] = c["p"]
        m["k"] = c["k"]
        rows.append(m)
        key = (c["p"], round(float(c["st"]["onset"]), 3))
        assert key not in cond_by_onset
        cond_by_onset[key] = raw["cond_iv"]
        issue_by_onset[key] = list(raw["issue_ts"])
        st_by_onset[key] = c["st"]
    obs_c2_100 = RC.summarize_fold_metrics(rows)
    c2_tie_info = {"checked_json": False}
    if abs(float(args.rep_thr) - 0.05) < 1e-12:
        assert int(obs_c2_100["hits"]) == 87, ("Rep C2 th0.05 hits anchor failed", obs_c2_100["hits"])
        assert int(obs_c2_100["fa_count"]) == 243, ("Rep C2 th0.05 FA anchor failed", obs_c2_100["fa_count"])
        assert abs(float(obs_c2_100["far_pooled_per_h"]) - 0.6901677135946002) < 1e-9
    c2_json = Path(args.c2_lowthr_json).expanduser() if args.c2_lowthr_json else (
        Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "c2_lowthr_scan_20261230" / "c2_lowthr_summary.json"
    )
    if c2_json.is_file():
        ref_j = json.loads(c2_json.read_text(encoding="utf-8"))
        match = [r for r in ref_j["results"] if abs(float(r["threshold"]) - float(args.rep_thr)) < 1e-9]
        if match:
            ro = match[0]["obs_full100"]
            assert int(ro["hits"]) == int(obs_c2_100["hits"]) and int(ro["fa_count"]) == int(obs_c2_100["fa_count"])
            assert abs(float(ro["far_pooled_per_h"]) - float(obs_c2_100["far_pooled_per_h"])) < 1e-9
            c2_tie_info = {"checked_json": True, "path": str(c2_json)}
    print(f"[anchor 1 OK] RepNet 因果 MMCD th={args.rep_thr} 全100折 C2: hits={obs_c2_100['hits']}/100, "
          f"FA={obs_c2_100['fa_count']} 段 ({obs_c2_100['far_pooled_per_h']:.4f}/h) ({time.time()-t0:.1f}s)", flush=True)
    del contexts, probs, rows, st_by_onset

    # --- Stage-2 anchor: OOF chosen ci per fold on ungated PD 98 folds ---
    chosen_map, label_map = load_oof_chosen_map(args.oof_chosen_csv, args.pd_oof_budget)
    summary_pd, per_csv, streams, dom_by_fk, all_seiz_by_p, fold_keys = OV.load_formal_pd(args.pd_run_dir, args.pd_cache)
    assert set(chosen_map.keys()) == set(fold_keys), "OOF chosen keys != PD formal 98 fold keys"
    recs_oof, recs_fixed_ov, recs_strict = [], [], []
    for fk in fold_keys:
        st, dom, all_s = streams[fk], dom_by_fk[fk], all_seiz_by_p[fk[0]]
        ci = chosen_map[fk]
        cfg = PA.FIXED_CONFIGS[ci]
        r = OV.eval_overlap_fold(st, dom, all_s, cfg["decision"], cfg["thr"], cfg["refractory"],
                                 event_gap=max(st["step_sec"], 2.0))
        recs_oof.append({"p": fk[0], "k": fk[1], "hit": r["hit"], "fa": r["fa"], "fh": r["fh"], "latency": r["latency"]})
        # Fixed argmax/refr30 under overlap-exemption (OV criterion)
        r0 = OV.eval_overlap_fold(st, dom, all_s, "argmax_ictal", 0.5, 30.0,
                                  event_gap=max(st["step_sec"], 2.0))
        recs_fixed_ov.append({"p": fk[0], "k": fk[1], "hit": r0["hit"], "fa": r0["fa"], "fh": r0["fh"], "latency": r0["latency"]})
        # Fixed argmax/refr30 under official strict-start criterion (stream-integrity anchor, separate function)
        _ts_s, ms = PA.official_det_eval(st, dom, all_s, max(st["step_sec"], 2.0), 30.0, "argmax_ictal", 0.5)
        recs_strict.append({"p": fk[0], "k": fk[1], "hit": ms["hit"], "fa": ms["fa"], "fh": ms["fh"], "latency": ms["latency"]})
    agg_oof = OV.aggregate_fold_records(recs_oof)
    agg_fixed_ov = OV.aggregate_fold_records(recs_fixed_ov)
    agg_strict = OV.aggregate_fold_records(recs_strict)

    # Three separate non-confusable anchors (strict official 55/98 vs overlap-exemption fixed 97/98 vs OOF budget 4.0 87/98)
    assert int(agg_strict["hits"]) == 55 and int(agg_strict["total_false_events"]) == 8324, ("PD official strict-start baseline anchor failed", agg_strict["hits"], agg_strict["total_false_events"])
    assert abs(float(agg_strict["far_pooled"]) - 8.733186159865358) < 1e-9, ("strict baseline FAR mismatch", agg_strict["far_pooled"])
    assert int(agg_fixed_ov["hits"]) == 97 and int(agg_fixed_ov["total_false_events"]) == 8241, ("PD overlap-exemption fixed argmax/refr30 anchor failed", agg_fixed_ov["hits"], agg_fixed_ov["total_false_events"])
    assert abs(float(agg_fixed_ov["far_pooled"]) - 8.646106096041617) < 1e-9, ("overlap fixed FAR mismatch", agg_fixed_ov["far_pooled"])

    oof_tie_info = {"checked_summary_csv": False, "checked_fixed45_csv": False}
    oof_sum_csv = Path(args.oof_summary_csv).expanduser() if args.oof_summary_csv else (
        Path(args.oof_chosen_csv).expanduser().resolve().parent / "overlap_oof_summary.csv"
    )
    if oof_sum_csv.is_file():
        with open(oof_sum_csv, encoding="utf-8-sig", newline="") as f:
            srows = list(csv.DictReader(f))
        mrows = [r for r in srows if abs(float(r["target_far"]) - float(args.pd_oof_budget)) < 1e-9]
        assert len(mrows) == 1, ("oof summary budget row not unique", len(mrows))
        sr = mrows[0]
        assert int(agg_oof["hits"]) == int(sr["hits"]), ("OOF CSV summary hits mismatch", agg_oof["hits"], sr["hits"])
        assert int(agg_oof["total_false_events"]) == int(sr["total_false_events"])
        assert abs(float(agg_oof["far_pooled"]) - float(sr["far_pooled"])) < 1e-9
        assert abs(float(agg_oof["sn_fold_micro"]) - float(sr["sn_fold_micro"])) < 1e-12
        oof_tie_info["checked_summary_csv"] = True
        oof_tie_info["summary_csv_path"] = str(oof_sum_csv)
    f45_csv = Path(args.oof_chosen_csv).expanduser().resolve().parent / "overlap_vs_strict_fixed45.csv"
    if f45_csv.is_file():
        with open(f45_csv, encoding="utf-8-sig", newline="") as f:
            r2 = [r for r in csv.DictReader(f) if int(r["ci"]) == int(PA.BASE_CI)][0]
        assert int(agg_fixed_ov["hits"]) == int(r2["hits"]) and int(agg_fixed_ov["total_false_events"]) == int(r2["total_false_events"])
        assert abs(float(agg_fixed_ov["far_pooled"]) - float(r2["far_pooled"])) < 1e-9
        assert int(round(float(agg_strict["sn_fold_micro"]) * 98)) == int(round(float(r2["strict_sn_micro"]) * 98))
        assert abs(float(agg_strict["far_pooled"]) - float(r2["strict_far_pooled"])) < 1e-9
        oof_tie_info["checked_fixed45_csv"] = True
    if abs(float(args.pd_oof_budget) - 4.0) < 1e-12:
        assert int(agg_oof["hits"]) == 87 and int(agg_oof["total_false_events"]) == 2073, ("PD OOF 4.0 anchor failed", agg_oof["hits"], agg_oof["total_false_events"])
        assert abs(float(agg_oof["far_pooled"]) - 2.174903280802605) < 1e-9
    ci_dist = dict(sorted(Counter(chosen_map.values()).items()))
    ci_dist_named = {PA.cfg_label(PA.FIXED_CONFIGS[ci]): int(n) for ci, n in sorted(ci_dist.items())}
    print(f"[anchor 2 OK] PD 基线与 OOF 三锚点全部通过：严格起点 argmax/refr30 = {agg_strict['hits']}/98 (FA {agg_strict['total_false_events']}, {agg_strict['far_pooled']:.4f}/h)；"
          f"允许重叠豁免固定 argmax/refr30 = {agg_fixed_ov['hits']}/98 (FA {agg_fixed_ov['total_false_events']}, {agg_fixed_ov['far_pooled']:.4f}/h)；"
          f"重叠豁免 OOF 预算 {args.pd_oof_budget}/h = {agg_oof['hits']}/98 ({100*agg_oof['sn_fold_micro']:.2f}%, FA {agg_oof['total_false_events']}, FAR pooled {agg_oof['far_pooled']:.4f}/h)；"
          f"OOF 阈值分布={ci_dist_named} ({time.time()-t0:.1f}s)", flush=True)

    anchors = {
        "rep_c2_th_full100": {k: obs_c2_100[k] for k in (
            "folds", "hits", "sn_fold_micro", "sn_patient_macro", "fa_count", "fa_hours",
            "far_pooled_per_h", "far_patient_macro_per_h", "state_time_pct_pooled", "target_cov_pct_pooled")},
        "rep_c2_tie": c2_tie_info,
        "pd_oof_ungated_98_overlap": {k: agg_oof[k] for k in (
            "hits", "n_folds", "sn_fold_micro", "sn_patient_macro", "far_pooled", "far_patient_macro",
            "total_false_events", "total_false_hours", "latency_patient_macro")},
        "pd_fixed05_ungated_98_strict": {k: agg_strict[k] for k in (
            "hits", "n_folds", "sn_fold_micro", "sn_patient_macro", "far_pooled", "total_false_events")},
        "pd_fixed05_ungated_98_overlap_ex": {k: agg_fixed_ov[k] for k in (
            "hits", "n_folds", "sn_fold_micro", "sn_patient_macro", "far_pooled", "total_false_events")},
        "oof_budget": float(args.pd_oof_budget), "rep_thr": float(args.rep_thr),
        "oof_chosen_ci_dist": ci_dist_named,
        "oof_tie": oof_tie_info,
    }
    meta_info = {
        "mmcd_d": mmcd_d, "k_p": k_p, "n_p": n_p, "refr_r": refr_r,
        "sph_c": float(rs["label_config"]["sph_sec"]), "sop_c": float(rs["label_config"]["sop_sec"]),
    }
    return chosen_map, label_map, all_seiz_by_p, streams, dom_by_fk, anchors, meta_info, cond_by_onset, issue_by_onset



# ==================== Per-pair three-block computation (all verification BEFORE any MC) ====================

def _dom_pieces_from_intervals(ivs, dom, merge_gap_sec=1e-3):
    """Intersect raw envelopes with disjoint domain M so that EVERY returned piece lies strictly inside ONE
    interval of M, pieces are sorted by start and pairwise non-overlapping, and nothing is dropped by length
    (merge sub-ms adjacent raw envelope fragments BEFORE clipping so fragment counts are stable)."""
    dom_m = C.merge_intervals(dom)
    base = _merge_gap(ivs, gap=merge_gap_sec)
    pieces = C.intersect_intervals(base, dom_m)
    out = [(float(a), float(b)) for a, b in pieces if b - a > 1e-9]
    for i in range(len(out) - 1):
        assert out[i][1] <= out[i + 1][0] + 1e-7, ("pieces overlap", out[i], out[i + 1])
    for a, b in out:
        assert any(ma - 1e-6 <= a and b <= mb + 1e-6 for ma, mb in dom_m), ("piece not in single M piece", a, b)
    return out


def _pack_c2_unit(pb, S_iv, duty):
    M = pb["M"]
    t_pre_mon = C.intersect_intervals(M, pb["t_pre"])
    t_sys_mon = C.intersect_intervals(M, pb["t_sys"])
    fd = pb["false_domain"]
    m = HC.score_c2_pair(S_iv, M, t_pre_mon, t_sys_mon, fd, duty)
    m["p"] = pb["p"]
    m["pair_key"] = pb["pair_key"]
    fc = HC._build_triple_circle(M, t_pre_mon, t_sys_mon, fd, S_iv)
    model = {
        "p": pb["p"], "pair_key": pb["pair_key"], "fc": fc, "S_iv": S_iv, "obs": m,
        "observable": bool(pb["pre_mon_h"] > 0.0 and pb["sys_mon_h"] > 0.0),
    }
    HC.verify_triple_circle(model, n_random_shifts=8)
    return m, model


def _pack_ov_unit(pb, envs_dom, target_iv, target_kind, fa_hours_ex, all_seiz_p, verify_seed):
    M = pb["M"]
    t_orig, i_orig = OV._direct_orig_overlap_per_env(envs_dom, target_iv, all_seiz_p)
    obs_hit = int((t_orig > 1e-6).any())
    obs_fa = int((i_orig <= 1e-6).sum())
    if obs_hit and target_kind == "sys_ex":
        first_a = min(float(envs_dom[j][0]) for j in range(len(envs_dom)) if t_orig[j] > 1e-6)
        lat = float(max(0.0, first_a - float(pb["onset"])))
    else:
        lat = float("nan")
    fc = OV.build_ov_circle(M, target_iv, all_seiz_p, envs_dom, ctx={"pair_key": pb["pair_key"], "target_kind": target_kind})
    OV.preverify_ov_circle(fc, obs_hit, obs_fa, n_rand=24, seed=verify_seed)
    target_sec = _sec(C.intersect_intervals(target_iv, M))
    observable = bool(target_sec > 1e-6)
    model = {
        "p": pb["p"], "pair_key": pb["pair_key"], "hit": obs_hit, "fa": obs_fa,
        "L": float(fc["L"]), "circle": fc, "observable": observable,
    }
    rec = {"p": pb["p"], "hit": obs_hit, "fa": obs_fa, "fh": float(fa_hours_ex), "latency": lat}
    meta_row = {
        "p": pb["p"], "pair_key": pb["pair_key"], "hit": obs_hit, "fa": obs_fa,
        "fa_hours_nonict": float(fa_hours_ex), "target_sec_in_M": float(target_sec),
        "observable": observable,
    }
    return rec, model, meta_row


def _pack_pt_unit(pb, u_arr, duty):
    u_arr = np.asarray(u_arr, dtype=np.float64)
    M = pb["M"]
    m = HP.score_user_stream(u_arr, M, pb["t_pre"], pb["t_sys"], pb["false_domain"], pb["onset"], pb["end"])
    m["p"] = pb["p"]
    m["pair_key"] = pb["pair_key"]
    m["gate_duty_pct"] = float(duty)
    fc = HP._build_dual_circle(M, pb["t_pre"], pb["t_sys"], pb["false_domain"], list(u_arr))
    model = {
        "p": pb["p"], "pair_key": pb["pair_key"], "fc": fc, "hit_pre": m["hit_pre"], "hit_sys": m["hit_sys"],
        "fa": m["fa"], "fa_hours": m["fa_hours"], "M": M, "t_pre": pb["t_pre"], "t_sys": pb["t_sys"],
        "false_domain": pb["false_domain"], "observable": bool(pb["pre_mon_h"] > 0.0 and pb["sys_mon_h"] > 0.0),
    }
    HP.verify_dual_models([model])
    return m, model


def eval_one_pair_systems(pb, pi, rep_probs_causal_mmcd, meta_info, th_r, chosen_map, label_map,
                          oof_streams, all_seiz_p, gate_specs, cond_by_onset=None, pair_idx=0):
    st_R, st_P, M = pb["rep_st"], pb["pd_st"], pb["M"]
    p = pb["p"]
    fk_pd = (p, int(pi["pd_heldout"]))
    assert fk_pd in chosen_map, f"pair PD fold {fk_pd} missing from OOF chosen table"
    st_pd_oof = oof_streams[fk_pd]
    assert np.allclose(st_P["times"], st_pd_oof["times"], atol=1e-6, rtol=0.0), ("PD times mismatch with OOF stream", fk_pd)
    assert np.allclose(st_P["det"], st_pd_oof["det"], atol=1e-8, rtol=0.0), ("PD det mismatch with OOF stream", fk_pd)
    assert abs(float(st_P["onset"]) - float(st_pd_oof["onset"])) < 1e-3 and abs(float(st_P["end"]) - float(st_pd_oof["end"])) < 1e-3
    ci = int(chosen_map[fk_pd])
    ci_label = label_map[fk_pd]

    raw_rep = RC._verify_cond_against_official(
        st_R, rep_probs_causal_mmcd, int(meta_info["k_p"]), int(meta_info["n_p"]), float(th_r), float(meta_info["refr_r"])
    )
    cond_iv = raw_rep["cond_iv"]
    issue_ts = list(raw_rep["issue_ts"])
    if cond_by_onset is not None:
        key_r = (p, round(float(pb["onset"]), 3))
        ref_civ = cond_by_onset[key_r]
        assert len(ref_civ) == len(cond_iv) and all(
            abs(a1 - b1) < 1e-6 and abs(a2 - b2) < 1e-6 for (a1, a2), (b1, b2) in zip(ref_civ, cond_iv)
        ), ("pair Rep cond_iv != full-100 anchor cond_iv", key_r)

    t_pre_m = C.intersect_intervals(M, pb["t_pre"])
    t_sys_ex_target = [(float(pb["onset"]), float(pb["end"]))]
    fa_hours_ex = C.interval_hours(C.subtract_intervals(M, all_seiz_p))
    assert fa_hours_ex > 1e-6 and pb["fa_hours"] > 1e-6

    c2_list, ov_list, pt_list = [], [], []

    # --- Unconditional references (computed once per pair) ---
    S_s1 = C.intersect_intervals(cond_iv, M)
    m, md = _pack_c2_unit(pb, S_s1, 100.0)
    c2_list.append(("REF_ALONE", "S1_C2_Rep_alone", m, md))

    _, _, env_pd_oof_raw, ts_pd_oof_raw = stage2_pd_events(st_P, ci, pb["eff_event_gap"], G_open=None)
    S_pd_oof = C.intersect_intervals(C.merge_intervals(env_pd_oof_raw), M)
    m, md = _pack_c2_unit(pb, S_pd_oof, 100.0)
    c2_list.append(("REF_ALONE", "PD_alone_OOF_C2", m, md))

    envs_pd_oof_dom = _dom_pieces_from_intervals(env_pd_oof_raw, M)
    cfg_f05, _, env_pd_f05_raw, _ = stage2_pd_events(st_P, PA.BASE_CI, pb["eff_event_gap"], G_open=None)
    assert cfg_f05["decision"] == "argmax_ictal" and abs(cfg_f05["thr"] - 0.5) < 1e-12 and cfg_f05["refractory"] == 30.0
    envs_pd_f05_dom = _dom_pieces_from_intervals(env_pd_f05_raw, M)

    for target_kind, t_iv in (("pre_ex", t_pre_m), ("sys_ex", t_sys_ex_target)):
        rec, md_o, mrow = _pack_ov_unit(pb, envs_pd_oof_dom, t_iv, target_kind, fa_hours_ex, all_seiz_p, 1000 + pair_idx * 17)
        ov_list.append(("REF_ALONE", "PD_alone_OOF_ex", target_kind, rec, md_o, mrow))
        rec2, md_o2, mrow2 = _pack_ov_unit(pb, envs_pd_f05_dom, t_iv, target_kind, fa_hours_ex, all_seiz_p, 2000 + pair_idx * 19)
        ov_list.append(("REF_ALONE", "PD_fixed05_alone_ex", target_kind, rec2, md_o2, mrow2))

    m, md = _pack_pt_unit(pb, _in_M(ts_pd_oof_raw, M), 100.0)
    pt_list.append(("REF_ALONE", "PD_alone_OOF_point", m, md))
    m, md = _pack_pt_unit(pb, _in_M(issue_ts, M), 100.0)
    pt_list.append(("REF_ALONE", "S1_Rep_issue_point", m, md))

    # --- Per gate specification ---
    for g_tag, spec_kind, gate_sec in gate_specs:
        G_raw, G_open, duty, U_A = build_gate(spec_kind, gate_sec, cond_iv, issue_ts, M)

        m, md = _pack_c2_unit(pb, G_open, duty)
        c2_list.append((g_tag, "Strategy_A_C2_gate_only", m, md))

        _, gated_ev, env_gated_raw, ts_gated = stage2_pd_events(st_P, ci, pb["eff_event_gap"], G_open=G_open)
        env_gated_in_gate = []
        for (a, b) in env_gated_raw:
            env_gated_in_gate.extend(C.intersect_intervals([(a, b)], G_open))
        S_b = C.intersect_intervals(C.merge_intervals(env_gated_in_gate), M)
        envs_ov_b = _dom_pieces_from_intervals(env_gated_in_gate, M)

        m, md = _pack_c2_unit(pb, S_b, duty)
        c2_list.append((g_tag, "Strategy_B_C2", m, md))

        for target_kind, t_iv in (("pre_ex", t_pre_m), ("sys_ex", t_sys_ex_target)):
            rec, md_o, mrow = _pack_ov_unit(pb, envs_ov_b, t_iv, target_kind, fa_hours_ex, all_seiz_p,
                                           3000 + pair_idx * 23 + (0 if target_kind == "pre_ex" else 7))
            ov_list.append((g_tag, "Strategy_B_ex", target_kind, rec, md_o, mrow))

        u_a_ok = np.asarray(U_A, dtype=np.float64)
        u_b_ok = np.asarray(ts_gated, dtype=np.float64)
        if len(u_a_ok):
            assert bool(HP.h_open_mask(u_a_ok, M).all()), "U_A outside M"
        if len(u_b_ok):
            assert bool(HP.h_open_mask(u_b_ok, G_open).all()), "gated PD event t outside G_open"
            assert bool(HP.h_open_mask(u_b_ok, M).all()), "gated PD event t outside M"

        m, md = _pack_pt_unit(pb, u_a_ok, duty)
        pt_list.append((g_tag, "Strategy_A_point", m, md))
        m, md = _pack_pt_unit(pb, u_b_ok, duty)
        pt_list.append((g_tag, "Strategy_B_point", m, md))

    info_row = {
        "pair_key": pb["pair_key"], "patient": p,
        "rep_heldout": int(pi["rep_heldout"]), "pd_heldout": int(pi["pd_heldout"]),
        "chosen_ci": ci, "chosen_label": ci_label,
        "M_hours": float(pb["M_hours"]), "false_domain_hours": float(pb["fa_hours"]),
        "nonictal_hours_M": float(fa_hours_ex), "pre_mon_h": float(pb["pre_mon_h"]), "sys_mon_h": float(pb["sys_mon_h"]),
    }
    return c2_list, ov_list, pt_list, info_row


def build_gate_specs(args):
    specs = []
    if int(args.env_gate) == 1:
        specs.append(("env_C2", "env_C2", 0.0))
    for s in str(args.gate_secs).split(","):
        if s.strip():
            g = float(s)
            assert g > 0
            specs.append((f"G{int(round(g))}s", "run_G", g))
    assert specs and len({x[0] for x in specs}) == len(specs)
    return specs


def group_label_cn(g_tag, gate_sec_lookup):
    if g_tag == "REF_ALONE":
        return "无门控单模型参照"
    if g_tag == "env_C2":
        return "C2段包络门（门区间=RepNet C2报警段包络∩M）"
    g = gate_sec_lookup[g_tag]
    return f"固定门长 G={g/60.0:.0f}min（原始报警时刻起 [t,t+G)∩M）"


def assemble_all_jobs(pbs, pairs_info, meta_info, th_r, chosen_map, label_map, oof_streams, all_seiz_by_p,
                      gate_specs, cond_by_onset=None):
    c2_groups, ov_groups, pt_groups = {}, {}, {}
    info_rows = []
    for i, (pb, pi) in enumerate(zip(pbs, pairs_info)):
        all_s = all_seiz_by_p[pb["p"]]
        c2_l, ov_l, pt_l, irow = eval_one_pair_systems(
            pb, pi, pb["_rep_probs_causal"], meta_info, th_r, chosen_map, label_map,
            oof_streams, all_s, gate_specs, cond_by_onset=cond_by_onset, pair_idx=i,
        )
        info_rows.append(irow)
        for g_tag, mname, row, model in c2_l:
            key = (g_tag, mname)
            if key not in c2_groups:
                c2_groups[key] = {"rows": [], "models": []}
            row2 = dict(row)
            row2["group"] = g_tag
            row2["method"] = mname
            c2_groups[key]["rows"].append(row2)
            c2_groups[key]["models"].append(model)
        for g_tag, mname, tkind, rec, model, mrow in ov_l:
            key = (g_tag, mname, tkind)
            if key not in ov_groups:
                ov_groups[key] = {"recs": [], "models": [], "meta_rows": []}
            mrow2 = dict(mrow)
            mrow2.update({"group": g_tag, "method": mname, "target_kind": tkind})
            ov_groups[key]["recs"].append(rec)
            ov_groups[key]["models"].append(model)
            ov_groups[key]["meta_rows"].append(mrow2)
        for g_tag, mname, row, model in pt_l:
            key = (g_tag, mname)
            if key not in pt_groups:
                pt_groups[key] = {"rows": [], "models": []}
            row2 = dict(row)
            row2["group"] = g_tag
            row2["method"] = mname
            pt_groups[key]["rows"].append(row2)
            pt_groups[key]["models"].append(model)

    n_pairs = len(pbs)
    for k, g in c2_groups.items():
        assert len(g["rows"]) == n_pairs and len(g["models"]) == n_pairs, ("c2 group size mismatch", k)
    for k, g in ov_groups.items():
        assert len(g["recs"]) == n_pairs and len(g["models"]) == n_pairs and len(g["meta_rows"]) == n_pairs, ("ov group size mismatch", k)
    for k, g in pt_groups.items():
        assert len(g["rows"]) == n_pairs and len(g["models"]) == n_pairs, ("pt group size mismatch", k)
    return c2_groups, ov_groups, pt_groups, info_rows



# ==================== Phase 2: Monte Carlo on pre-verified circle models & summaries ====================

def _p_fmt(p, B):
    return f"<={1.0/(int(B)+1):.4g}" if float(p) <= (1.0 / (int(B) + 1.0) + 1e-15) else f"{float(p):.4g}"


def _d_sig(p1, p2):
    return bool(float(p1) < 0.05 and float(p2) < 0.05)


def _assert_uniform_keys(rows):
    if not rows:
        return []
    keys = list(rows[0].keys())
    ks = set(keys)
    for r in rows:
        assert set(r.keys()) == ks, ("CSV row keys differ", set(r.keys()) ^ ks)
    return keys


def run_c2_jobs_mc(c2_groups, ordered_keys, n_rep, seed, gate_sec_lookup):
    B = int(n_rep)
    jobs_out, csv_rows = [], []
    for ji, (g_tag, mname) in enumerate(ordered_keys, 1):
        g = c2_groups[(g_tag, mname)]
        rows, models = g["rows"], g["models"]
        seed_j = int(seed) + ji * 41
        scopes = HC.run_c2_dual_random(models, B, seed_j)
        obs = HC.summarize_c2(rows)
        sub_mask = [bool(m["observable"]) for m in models]
        sub_rows = [r for r, ok in zip(rows, sub_mask) if ok]
        sub_models = [m for m, ok in zip(models, sub_mask) if ok]
        assert sub_rows and len(sub_rows) == len(sub_models)
        sub_is_full = len(sub_rows) == len(rows)
        if sub_is_full:
            obs_sub, sub_scopes = obs, scopes
        else:
            obs_sub = HC.summarize_c2(sub_rows)
            sub_scopes = HC.run_c2_dual_random(sub_models, B, seed_j + 99991)
        ex_rows = [r for r in rows if r["p"] != "chb08"]
        obs_ex = HC.summarize_c2(ex_rows) if ex_rows else None

        rf, rp = scopes["pair"], scopes["patient"]
        rsf, rsp = sub_scopes["pair"], sub_scopes["patient"]
        duty = float(obs["gate_duty_pct"])
        mac_avg = MAC_BASE_PER_SEC + (duty / 100.0) * MAC_DET_PER_SEC
        is_combo = (mname == "Strategy_B_C2")
        rec = {
            "group": g_tag, "group_cn": group_label_cn(g_tag, gate_sec_lookup),
            "method": mname, "method_cn": C2_METHOD_CN[mname], "is_two_stage_combo": int(is_combo),
            "post_hoc_note": POST_HOC_NOTE if is_combo or "OOF" in mname or "Rep" in mname else "门区间本身参照",
            "pairs": obs["pairs"], "hit_pre": obs["hit_pre"], "sn_pre_micro_pct": 100.0 * obs["sn_pre_micro"],
            "sn_pre_macro_pct": 100.0 * obs["sn_pre_macro"],
            "hit_sys": obs["hit_sys"], "sn_sys_micro_pct": 100.0 * obs["sn_sys_micro"],
            "sn_sys_macro_pct": 100.0 * obs["sn_sys_macro"],
            "null_pre_hits_pair": rf["null_expected_hits_pre"], "null_pre_sn_micro_pct": 100.0 * rf["null_expected_sn_pre_micro"],
            "p_pre_pair": rf["p_pre_upper"], "p_pre_pat": rp["p_pre_upper"],
            "p_pre_pair_fmt": rf["p_pre_formatted"], "p_pre_pat_fmt": rp["p_pre_formatted"],
            "double_sig_pre": _d_sig(rf["p_pre_upper"], rp["p_pre_upper"]),
            "null_sys_hits_pair": rf["null_expected_hits_sys"], "null_sn_sys_micro_pct": 100.0 * rf["null_expected_sn_sys_micro"],
            "p_sys_pair": rf["p_sys_upper"], "p_sys_pat": rp["p_sys_upper"],
            "p_sys_pair_fmt": rf["p_sys_formatted"], "p_sys_pat_fmt": rp["p_sys_formatted"],
            "double_sig_sys": _d_sig(rf["p_sys_upper"], rp["p_sys_upper"]),
            "fa_count": obs["fa_count"], "fa_hours": obs["fa_hours"], "far_per_h": obs["far_per_h"],
            "far_macro_per_h": obs["far_macro"], "null_far_per_h": rf["null_mean_far_per_h"],
            "fa_time_pct": obs["fa_time_pct"], "null_fa_time_pct": rf["null_mean_fa_time_pct"],
            "pre_cov_pct": obs["pre_cov_pct_pooled"], "sys_cov_pct": obs["sys_cov_pct_pooled"],
            "gate_duty_pct": duty, "analytic_mac_m_per_s": mac_avg,
            "sub_pairs": obs_sub["pairs"], "sub_sn_pre_pct": 100.0 * obs_sub["sn_pre_micro"],
            "sub_sn_sys_pct": 100.0 * obs_sub["sn_sys_micro"], "sub_far_per_h": obs_sub["far_per_h"],
            "sub_p_pre_pair_fmt": rsf["p_pre_formatted"], "sub_p_pre_pat_fmt": rsp["p_pre_formatted"],
            "sub_p_sys_pair_fmt": rsf["p_sys_formatted"], "sub_p_sys_pat_fmt": rsp["p_sys_formatted"],
            "excl_chb08_pairs": (obs_ex["pairs"] if obs_ex else 0),
            "excl_chb08_sn_pre_pct": (100.0 * obs_ex["sn_pre_micro"] if obs_ex else float("nan")),
            "excl_chb08_sn_sys_pct": (100.0 * obs_ex["sn_sys_micro"] if obs_ex else float("nan")),
            "excl_chb08_far_per_h": (obs_ex["far_per_h"] if obs_ex else float("nan")),
        }
        csv_rows.append(rec)
        jobs_out.append({
            "group": g_tag, "method": mname, "method_cn": C2_METHOD_CN[mname], "is_two_stage_combo": bool(is_combo),
            "obs_full": obs, "obs_excl_chb08": obs_ex, "obs_subset": obs_sub, "subset_equals_full": sub_is_full,
            "random_full": scopes, "random_subset": sub_scopes,
        })
        print(f"[C2 MC {ji:02d}/{len(ordered_keys)}] {g_tag:<9s} {mname:<26s} pre={obs['hit_pre']}/{obs['pairs']}({100*obs['sn_pre_micro']:.2f}%) "
              f"sys={obs['hit_sys']}/{obs['pairs']}({100*obs['sn_sys_micro']:.2f}%) FAR段/h={obs['far_per_h']:.4f} "
              f"亮灯={obs['fa_time_pct']:.2f}% 占空={duty:.2f}% p_pre={rf['p_pre_formatted']}/{rp['p_pre_formatted']} "
              f"p_sys={rf['p_sys_formatted']}/{rp['p_sys_formatted']}", flush=True)
    return jobs_out, csv_rows


def run_ov_jobs_mc(ov_groups, ordered_keys, n_rep, seed, gate_sec_lookup):
    B = int(n_rep)
    jobs_out, csv_rows = [], []
    for ji, (g_tag, mname, tkind) in enumerate(ordered_keys, 1):
        g = ov_groups[(g_tag, mname, tkind)]
        recs, models, mrows = g["recs"], g["models"], g["meta_rows"]
        seed_j = int(seed) + 7000 + ji * 43
        fa_list = [float(r["fh"]) for r in recs]
        assert abs(sum(fa_list) - sum(float(x["fa_hours_nonict"]) for x in mrows)) < 1e-6
        res_full = OV.run_dual_mc(models, OV._score_ov_circle, "hit", "fa", fa_list, B, seed_j)
        obs_agg = OV.aggregate_fold_records(recs)
        assert int(obs_agg["hits"]) == int(res_full["obs_h"]) and int(obs_agg["total_false_events"]) == int(res_full["obs_fa"])
        sub_mask = [bool(m["observable"]) for m in models]
        sub_recs = [r for r, ok in zip(recs, sub_mask) if ok]
        sub_models = [m for m, ok in zip(models, sub_mask) if ok]
        assert sub_recs and len(sub_recs) == len(sub_models)
        sub_is_full = len(sub_recs) == len(recs)
        if sub_is_full:
            obs_sub, res_sub = obs_agg, res_full
        else:
            obs_sub = OV.aggregate_fold_records(sub_recs)
            res_sub = OV.run_dual_mc(sub_models, OV._score_ov_circle, "hit", "fa", [float(r["fh"]) for r in sub_recs], B, seed_j + 77777)
        ex_recs = [r for r in recs if r["p"] != "chb08"]
        obs_ex = OV.aggregate_fold_records(ex_recs) if ex_recs else None

        ff, fp = res_full["fold"], res_full["patient"]
        sf, sp = res_sub["fold"], res_sub["patient"]
        is_combo = (mname == "Strategy_B_ex")
        t_cn = ("纯提前目标 [-35m,-5m)∩M 包络正重叠" if tkind == "pre_ex" else "系统目标 [onset,end] 包络正重叠（含发作期确认）")
        rec = {
            "group": g_tag, "group_cn": group_label_cn(g_tag, gate_sec_lookup),
            "method": mname, "method_cn": OV_METHOD_CN[mname], "target_kind": tkind, "target_cn": t_cn,
            "is_two_stage_combo": int(is_combo), "post_hoc_note": POST_HOC_NOTE if is_combo else "参照（同为离线评估口径）",
            "pairs": int(obs_agg["n_folds"]), "hits": int(obs_agg["hits"]),
            "sn_micro_pct": 100.0 * float(obs_agg["sn_fold_micro"]), "sn_macro_pct": 100.0 * float(obs_agg["sn_patient_macro"]),
            "fa_count": int(obs_agg["total_false_events"]), "fa_hours_nonict": float(obs_agg["total_false_hours"]),
            "far_pooled_per_h": float(obs_agg["far_pooled"]), "far_macro_per_h": float(obs_agg["far_patient_macro"]),
            "null_hits_pair": float(ff["null_exp_hits"]), "null_hits_pat": float(fp["null_exp_hits"]),
            "null_sn_micro_pct": 100.0 * float(ff["null_exp_sn_micro"]), "null_far_per_h": float(ff["null_mean_far"]),
            "p_pair": float(ff["p_up"]), "p_pat": float(fp["p_up"]),
            "p_pair_fmt": ff["p_up_fmt"], "p_pat_fmt": fp["p_up_fmt"],
            "double_sig": _d_sig(ff["p_up"], fp["p_up"]),
            "sub_pairs": int(obs_sub["n_folds"]), "sub_hits": int(obs_sub["hits"]),
            "sub_sn_micro_pct": 100.0 * float(obs_sub["sn_fold_micro"]), "sub_far_per_h": float(obs_sub["far_pooled"]),
            "sub_p_pair_fmt": sf["p_up_fmt"], "sub_p_pat_fmt": sp["p_up_fmt"],
            "excl_chb08_pairs": (int(obs_ex["n_folds"]) if obs_ex else 0),
            "excl_chb08_hits": (int(obs_ex["hits"]) if obs_ex else 0),
            "excl_chb08_sn_pct": (100.0 * float(obs_ex["sn_fold_micro"]) if obs_ex else float("nan")),
            "excl_chb08_far_per_h": (float(obs_ex["far_pooled"]) if obs_ex else float("nan")),
        }
        csv_rows.append(rec)
        jobs_out.append({
            "group": g_tag, "method": mname, "method_cn": OV_METHOD_CN[mname], "target_kind": tkind,
            "is_two_stage_combo": bool(is_combo), "obs_full": obs_agg, "obs_excl_chb08": obs_ex,
            "obs_subset": obs_sub, "subset_equals_full": sub_is_full, "random_full": res_full, "random_subset": res_sub,
        })
        print(f"[OV MC {ji:02d}/{len(ordered_keys)}] {g_tag:<9s} {mname:<22s} {tkind:<6s} hit={obs_agg['hits']}/{obs_agg['n_folds']}({100*obs_agg['sn_fold_micro']:.2f}%) "
              f"FAR={obs_agg['far_pooled']:.4f}/h 非发作分母h={obs_agg['total_false_hours']:.2f} nullH={ff['null_exp_hits']:.2f} "
              f"p={ff['p_up_fmt']}/{fp['p_up_fmt']}", flush=True)
    return jobs_out, csv_rows


def run_pt_jobs_mc(pt_groups, ordered_keys, n_rep, seed, gate_sec_lookup):
    B = int(n_rep)
    jobs_out, csv_rows = [], []
    for ji, (g_tag, mname) in enumerate(ordered_keys, 1):
        g = pt_groups[(g_tag, mname)]
        rows, models = g["rows"], g["models"]
        seed_j = int(seed) + 21000 + ji * 47
        scopes = HP.run_dual_random(models, B, seed_j)
        obs = HP.summarize_users(rows)
        assert int(obs["hit_pre"]) == int(scopes["pair"]["obs_hits_pre"]) and int(obs["fa"]) == int(scopes["pair"]["obs_fa"])
        sub_mask = [bool(m["observable"]) for m in models]
        sub_rows = [r for r, ok in zip(rows, sub_mask) if ok]
        sub_models = [m for m, ok in zip(models, sub_mask) if ok]
        assert sub_rows and len(sub_rows) == len(sub_models)
        sub_is_full = len(sub_rows) == len(rows)
        if sub_is_full:
            obs_sub, sub_scopes = obs, scopes
        else:
            obs_sub = HP.summarize_users(sub_rows)
            sub_scopes = HP.run_dual_random(sub_models, B, seed_j + 88888)
        ex_rows = [r for r in rows if r["p"] != "chb08"]
        obs_ex = HP.summarize_users(ex_rows) if ex_rows else None

        rf, rp = scopes["pair"], scopes["patient"]
        rsf, rsp = sub_scopes["pair"], sub_scopes["patient"]
        duty = float(obs["gate_duty_pct_mean"])
        mac_avg = MAC_BASE_PER_SEC + (duty / 100.0) * MAC_DET_PER_SEC
        is_combo = (mname == "Strategy_B_point")
        rec = {
            "group": g_tag, "group_cn": group_label_cn(g_tag, gate_sec_lookup),
            "method": mname, "method_cn": PT_METHOD_CN[mname], "is_two_stage_combo": int(is_combo),
            "post_hoc_note": POST_HOC_NOTE if is_combo or "OOF" in mname or "Rep" in mname else "参照",
            "pairs": obs["pairs"], "hit_pre": obs["hit_pre"], "sn_pre_micro_pct": 100.0 * obs["sn_pre_micro"],
            "sn_pre_macro_pct": 100.0 * obs["sn_pre_patient_macro"],
            "hit_sys": obs["hit_sys"], "sn_sys_micro_pct": 100.0 * obs["sn_sys_micro"],
            "sn_sys_macro_pct": 100.0 * obs["sn_sys_patient_macro"],
            "fa": obs["fa"], "fa_hours": obs["fa_hours"], "far_pooled_per_h": obs["far_pooled_per_h"],
            "far_patient_macro_per_h": obs["far_patient_macro_per_h"],
            "null_pre_hits_pair": rf["null_expected_hits_pre"], "null_sys_hits_pair": rf["null_expected_hits_sys"],
            "null_sn_pre_pct": 100.0 * rf["null_expected_sn_pre_micro"], "null_sn_sys_pct": 100.0 * rf["null_expected_sn_sys_micro"],
            "p_pre_pair": rf["p_pre_upper"], "p_pre_pat": rp["p_pre_upper"],
            "p_pre_pair_fmt": rf["p_pre_formatted"], "p_pre_pat_fmt": rp["p_pre_formatted"],
            "double_sig_pre": _d_sig(rf["p_pre_upper"], rp["p_pre_upper"]),
            "p_sys_pair": rf["p_sys_upper"], "p_sys_pat": rp["p_sys_upper"],
            "p_sys_pair_fmt": rf["p_sys_formatted"], "p_sys_pat_fmt": rp["p_sys_formatted"],
            "double_sig_sys": _d_sig(rf["p_sys_upper"], rp["p_sys_upper"]),
            "null_far_per_h": rf["null_mean_far_per_h"],
            "lead_pre_min_mean": obs["lead_pre_min_mean"], "ictal_lat_sec_mean": obs["ictal_lat_sec_mean"],
            "gate_duty_pct": duty, "analytic_mac_m_per_s": mac_avg,
            "sub_pairs": obs_sub["pairs"], "sub_sn_pre_pct": 100.0 * obs_sub["sn_pre_micro"],
            "sub_sn_sys_pct": 100.0 * obs_sub["sn_sys_micro"], "sub_far_per_h": obs_sub["far_pooled_per_h"],
            "sub_p_pre_pair_fmt": rsf["p_pre_formatted"], "sub_p_pre_pat_fmt": rsp["p_pre_formatted"],
            "excl_chb08_pairs": (obs_ex["pairs"] if obs_ex else 0),
            "excl_chb08_sn_pre_pct": (100.0 * obs_ex["sn_pre_micro"] if obs_ex else float("nan")),
            "excl_chb08_sn_sys_pct": (100.0 * obs_ex["sn_sys_micro"] if obs_ex else float("nan")),
            "excl_chb08_far_per_h": (obs_ex["far_pooled_per_h"] if obs_ex else float("nan")),
        }
        csv_rows.append(rec)
        jobs_out.append({
            "group": g_tag, "method": mname, "method_cn": PT_METHOD_CN[mname], "is_two_stage_combo": bool(is_combo),
            "obs_full": obs, "obs_excl_chb08": obs_ex, "obs_subset": obs_sub, "subset_equals_full": sub_is_full,
            "random_full": scopes, "random_subset": sub_scopes,
        })
        print(f"[PT MC {ji:02d}/{len(ordered_keys)}] {g_tag:<9s} {mname:<20s} pre={obs['hit_pre']}/{obs['pairs']}({100*obs['sn_pre_micro']:.2f}%) "
              f"sys={obs['hit_sys']}/{obs['pairs']}({100*obs['sn_sys_micro']:.2f}%) FAR点/h={obs['far_pooled_per_h']:.4f} 占空={duty:.2f}% "
              f"p_pre={rf['p_pre_formatted']}/{rp['p_pre_formatted']} p_sys={rf['p_sys_formatted']}/{rp['p_sys_formatted']}", flush=True)
    return jobs_out, csv_rows


def ordered_method_keys(gate_specs, kind):
    g_order = ["REF_ALONE"] + [x[0] for x in gate_specs]
    if kind == "c2":
        m_by_g = {
            "REF_ALONE": ["S1_C2_Rep_alone", "PD_alone_OOF_C2"],
            "GATE": ["Strategy_A_C2_gate_only", "Strategy_B_C2"],
        }
        return [(g, m) for g in g_order for m in (m_by_g["REF_ALONE"] if g == "REF_ALONE" else m_by_g["GATE"])]
    if kind == "pt":
        m_by_g = {
            "REF_ALONE": ["S1_Rep_issue_point", "PD_alone_OOF_point"],
            "GATE": ["Strategy_A_point", "Strategy_B_point"],
        }
        return [(g, m) for g in g_order for m in (m_by_g["REF_ALONE"] if g == "REF_ALONE" else m_by_g["GATE"])]
    if kind == "ov":
        keys = [("REF_ALONE", "PD_alone_OOF_ex", "pre_ex"), ("REF_ALONE", "PD_alone_OOF_ex", "sys_ex"),
                ("REF_ALONE", "PD_fixed05_alone_ex", "pre_ex"), ("REF_ALONE", "PD_fixed05_alone_ex", "sys_ex")]
        for g in g_order[1:]:
            keys.extend([(g, "Strategy_B_ex", "pre_ex"), (g, "Strategy_B_ex", "sys_ex")])
        return keys
    raise ValueError(kind)



# ==================== Output tables (CSV / JSON / SUMMARY.md) & human-readable printout ====================

def _c2_md_lines(c2_rows):
    lines = [
        "## 表 1：C2 包络覆盖口径（共享 false_domain 分母，75 对零泄漏配对）",
        "",
        "- 命中规则：`S_iv`（有效物理区间）与目标区间正重叠 >1e-6 s；`C2_pre` 目标 = `[-35m,-5m)∩M`（纯提前），`C2_sys` 目标 = `[-35m,end)∩M`（含发作前 SPH 与 onset 后确认的系统窗，不等同纯提前预警）。",
        "- FA 为 `S_iv ∩ false_domain` 的合并段数（单位：段/小时），`false_domain` 为公共域 M 扣除所有发作 `[sj-35m, ej)` 后的剩余区间；亮灯时间占比为误报域内 `S_iv` 物理时长占比；同时列出同次 B=5000 平移下的随机亮灯%以便对照。",
        "- `p_pre/p_sys` 格式为 `pair尺度(每对独立平移)/patient尺度(同患者共享相位)`，B=5000 循环时间平移，圆环全部在抽样前通过暴力对拍。",
        "",
        "| 门控/参照组 | 方法 | Sn_pre 命中(微) | Sn_sys 命中(微) | 随机Sn_sys期望% | p_pre(pair/pat) | p_sys(pair/pat) | FA段/h | 亮灯%(随机%) | 占空% | 可观测子集对数 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in c2_rows:
        lines.append(
            f"| {r['group']} | {r['method']} | {r['hit_pre']}/{r['pairs']} ({r['sn_pre_micro_pct']:.2f}%) | "
            f"{r['hit_sys']}/{r['pairs']} ({r['sn_sys_micro_pct']:.2f}%) | {r['null_sn_sys_micro_pct']:.2f}% | "
            f"{r['p_pre_pair_fmt']}/{r['p_pre_pat_fmt']} | {r['p_sys_pair_fmt']}/{r['p_sys_pat_fmt']} | "
            f"{r['far_per_h']:.4f} | {r['fa_time_pct']:.2f}% ({r['null_fa_time_pct']:.2f}%) | {r['gate_duty_pct']:.2f}% | {r['sub_pairs']} |"
        )
    lines.append("")
    return lines


def _ov_md_lines(ov_rows):
    lines = [
        "## 表 2：允许重叠豁免事件口径（与 PD OOF 88.78% 判据同源；分母为公共域 M 扣 all_ictal 后的非发作小时）",
        "",
        "- 命中规则：门内 PD 事件包络（门外线窗非阳性后按锁定 `group_detection_events` 分组）与目标区间正重叠 >1e-6 s；`sys_ex` 目标 = `[onset,end]`，`pre_ex` 目标 = `[-35m,-5m)∩M`。",
        "- 误报豁免规则：包络片段与全部发作区间并集 `all_ictal` 总重叠 >1e-6 s 即整段豁免；FAR 分母为该对 `M \\ all_ictal` 的实际小时数（因此与表 1 的 `false_domain` 段/h 分母不同，不可混比数值）。",
        "- `p(pair/pat)` 为每对独立平移尺度 / 同患者共享相位尺度的 B=5000 区间包络循环平移上侧 p。",
        "",
        "| 门控/参照组 | 方法 | 目标口径 | Sn 命中(微/宏) | 随机期望命中 | p(pair/pat) | 双显著 | FAR豁免后/h | 非发作小时分母(h) | 可观测子集命中(p) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in ov_rows:
        lines.append(
            f"| {r['group']} | {r['method']} | {r['target_kind']} | {r['hits']}/{r['pairs']} ({r['sn_micro_pct']:.2f}%/{r['sn_macro_pct']:.2f}%) | "
            f"{r['null_hits_pair']:.2f} | {r['p_pair_fmt']}/{r['p_pat_fmt']} | {'是' if r['double_sig'] else '否'} | "
            f"{r['far_pooled_per_h']:.4f} | {r['fa_hours_nonict']:.2f} | {r['sub_hits']}/{r['sub_pairs']} ({r['sub_p_pair_fmt']}/{r['sub_p_pat_fmt']}) |"
        )
    lines.append("")
    return lines


def _pt_md_lines(pt_rows):
    lines = [
        "## 表 3：用户通知点口径（与报告异构点口径表同源，共享 false_domain 分母）",
        "",
        "- 命中规则：用户通知时间戳点落入目标区间（`t_pre = [-35m,-5m)` 记 `Sn_pre`，`t_sys = [-35m,end)` 记 `Sn_sys`，均为公共域 M 内判定）；FA 为落入 `false_domain` 的通知点数（次/小时）。",
        "- 策略 A 在每个连续门控开启段起点立即通知用户；策略 B 在门内 PD 确认事件发出时刻 `e.t` 通知用户。",
        "",
        "| 门控/参照组 | 方法 | Sn_pre 命中(微) | Sn_sys 命中(微) | 随机Sn_pre/Sn_sys期望% | p_pre(pair/pat) | p_sys(pair/pat) | FA次/h(随机) | 提前min均值 | 发作后确认延迟s均值 | 占空% |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in pt_rows:
        la = f"{r['lead_pre_min_mean']:.2f}" if math.isfinite(float(r["lead_pre_min_mean"])) else "—"
        la2 = f"{r['ictal_lat_sec_mean']:.2f}" if math.isfinite(float(r["ictal_lat_sec_mean"])) else "—"
        lines.append(
            f"| {r['group']} | {r['method']} | {r['hit_pre']}/{r['pairs']} ({r['sn_pre_micro_pct']:.2f}%) | "
            f"{r['hit_sys']}/{r['pairs']} ({r['sn_sys_micro_pct']:.2f}%) | {r['null_sn_pre_pct']:.2f}%/{r['null_sn_sys_pct']:.2f}% | "
            f"{r['p_pre_pair_fmt']}/{r['p_pre_pat_fmt']} | {r['p_sys_pair_fmt']}/{r['p_sys_pat_fmt']} | "
            f"{r['far_pooled_per_h']:.4f} ({r['null_far_per_h']:.4f}) | {la} | {la2} | {r['gate_duty_pct']:.2f}% |"
        )
    lines.append("")
    return lines


def write_all_outputs(out_dir, args, anchors, gate_specs, meta_info, c2_jobs, c2_csv, ov_jobs, ov_csv, pt_jobs, pt_csv,
                      c2_groups, ov_groups, pt_groups, info_rows):
    out_dir.mkdir(parents=True, exist_ok=True)

    ci_by_pair = {r["pair_key"]: (r["chosen_ci"], r["chosen_label"]) for r in info_rows}
    c2_per_pair, pt_per_pair, ov_per_pair = [], [], []
    for (g_tag, mname), g in sorted(c2_groups.items()):
        for r in g["rows"]:
            d = dict(r)
            d["chosen_ci"], d["chosen_label"] = ci_by_pair[r["pair_key"]]
            c2_per_pair.append(d)
    for (g_tag, mname), g in sorted(pt_groups.items()):
        for r in g["rows"]:
            d = dict(r)
            d["chosen_ci"], d["chosen_label"] = ci_by_pair[r["pair_key"]]
            pt_per_pair.append(d)
    for (g_tag, mname, tkind), g in sorted(ov_groups.items()):
        for r in g["meta_rows"]:
            d = dict(r)
            d["chosen_ci"], d["chosen_label"] = ci_by_pair[r["pair_key"]]
            ov_per_pair.append(d)

    files = []
    csv_specs = [
        ("best2_oof_fold_map.csv", info_rows),
        ("best2_c2_jobs.csv", c2_csv),
        ("best2_ov_exemption_jobs.csv", ov_csv),
        ("best2_point_jobs.csv", pt_csv),
        ("best2_per_pair_c2.csv", c2_per_pair),
        ("best2_per_pair_ov_exemption.csv", ov_per_pair),
        ("best2_per_pair_point.csv", pt_per_pair),
    ]
    for fname, rows in csv_specs:
        keys = _assert_uniform_keys(rows)
        p = out_dir / fname
        C.write_csv(p, keys, rows)
        files.append(p)

    summary_json = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "experiment_status": "POST-HOC exploratory combination (non-pre-registered); pure CPU offline replay",
        "post_hoc_declaration": POST_HOC_NOTE,
        "params": {
            "rep_thr": float(args.rep_thr), "rep_prob_mode": "mmcd_causal_mc (D=2 causal on pred_mc1), k-of-n from main_v4 (8,10), raw run envelopes refractory=0",
            "pd_oof_budget": float(args.pd_oof_budget), "pd_oof_candidates_ci": list(OV.OOF_CAND_CIS),
            "pd_oof_fallback": OV.OOF_FALLBACK, "pd_decision_threshold_source": "per-fold chosen_ci from overlap_oof_chosen_per_fold.csv (PA.select_oof_config output), refractory=30s fixed",
            "gate_specs": [{"tag": t, "kind": k, "gate_sec": s} for t, k, s in gate_specs],
            "expect_pairs": int(args.expect_pairs), "n_rep": int(args.n_rep), "seed": int(args.seed),
        },
        "anchors_and_tieouts": anchors,
        "convention_notes": {
            "C2": "HC.score_c2_pair; S_iv positive overlap (>1e-6s) with t_pre=[-35m,-5m)∩M (hit_pre) or t_sys=[-35m,end)∩M (hit_sys); FA=segments in S_iv∩false_domain over shared false_domain hours; B=5000 interval-envelope circle shift (pair & patient).",
            "overlap_exemption": "OV.build_ov_circle / preverify_ov_circle; PD gated event envelopes clipped to M; hit=envelope overlap with target >1e-6s (pre_ex target [-35m,-5m)∩M, sys_ex target [onset,end]); FA=envelope piece with all_ictal overlap <=1e-6s; FA hours = hours(M \\ all_ictal); B=5000 circle shift (independent per pair = pair scale, shared patient phase = patient scale).",
            "point": "HP.score_user_stream; user timestamps in M; pre target [-35m,-5m), sys target [-35m,end); FA=points in false_domain over shared false_domain hours; Strategy A gate-start notify vs Strategy B PD-confirmed notify at e.t; B=5000 point circle shift.",
            "observable_subset_rule": "Primary denominator is full 75 pairs (zero-target pairs kept with hit=0 and null hit=0). Observable subset (pre_mon_h>0 & sys_mon_h>0 for C2/point; target_sec_in_M>0 for OV) is reported alongside with its OWN re-run random p on that subset.",
        },
        "c2_jobs": c2_jobs,
        "overlap_exemption_jobs": ov_jobs,
        "point_jobs": pt_jobs,
        "per_pair_oof_map": info_rows,
    }
    j_path = out_dir / "hetero_best2_rep005_pdoof4_v2_summary.json"
    C.atomic_write_json(j_path, summary_json)
    files.append(j_path)

    md = [
        "# 异构最佳点组合离线联测结果（事后组合，非预注册主结果）",
        "",
        f"**组合声明**：{POST_HOC_NOTE}",
        "",
        "## 0. 运行前硬对账结果（全部通过后才进行 Monte Carlo）",
        f"- 第一级 RepNet 方案 B 因果 MMCD th={anchors['rep_thr']} 全 100 折 C2：命中 **{anchors['rep_c2_th_full100']['hits']}/100**，"
        f"干净误报 **{anchors['rep_c2_th_full100']['fa_count']} 段**（分母 {anchors['rep_c2_th_full100']['fa_hours']:.4f} h → "
        f"**{anchors['rep_c2_th_full100']['far_pooled_per_h']:.4f}/h**），亮灯时间 {anchors['rep_c2_th_full100']['state_time_pct_pooled']:.2f}%。",
        f"- 第二级 PDNet 重叠豁免无偏 OOF 预算 {anchors['oof_budget']}/h 全 98 折无门控重放：命中 **{anchors['pd_oof_ungated_98_overlap']['hits']}/{anchors['pd_oof_ungated_98_overlap']['n_folds']} "
        f"({100*anchors['pd_oof_ungated_98_overlap']['sn_fold_micro']:.2f}%)**，FA {anchors['pd_oof_ungated_98_overlap']['total_false_events']}，"
        f"FAR pooled {anchors['pd_oof_ungated_98_overlap']['far_pooled']:.4f}/h（预算 4.0/h 档位每折阈值分布：{json.dumps(anchors['oof_chosen_ci_dist'], ensure_ascii=False)}）。",
        f"- 基线交叉校验（两种判据分开核对，不混用数字）：固定 argmax/refr30 在严格起点官方判据下为 "
        f"{anchors['pd_fixed05_ungated_98_strict']['hits']}/98（FA {anchors['pd_fixed05_ungated_98_strict']['total_false_events']}，FAR {anchors['pd_fixed05_ungated_98_strict']['far_pooled']:.4f}/h），"
        f"在允许重叠豁免判据下为 {anchors['pd_fixed05_ungated_98_overlap_ex']['hits']}/98（FA {anchors['pd_fixed05_ungated_98_overlap_ex']['total_false_events']}，FAR {anchors['pd_fixed05_ungated_98_overlap_ex']['far_pooled']:.4f}/h）。",
        "",
    ]
    md.extend(_c2_md_lines(c2_csv))
    md.extend(_ov_md_lines(ov_csv))
    md.extend(_pt_md_lines(pt_csv))
    md.extend([
        "## 4. 阅读提醒（避免误读高 Sn）",
        "1. `Sn_sys`（表 1、表 3）与 `sys_ex`（表 2）均允许发作开始后（onset 之后）的确认，不等于纯提前预警；纯提前请看 `Sn_pre` / `pre_ex`。",
        "2. 低阈值 + 高预算组合若占空比与亮灯时间很高，表观 Sn 上升可能只是门开得更久/报警更密：务必对比“随机期望 Sn/亮灯%/FA”和 `p_pre/p_sys` 双尺度 p，并核对门控占空比。",
        "3. `Strategy_A_C2_gate_only`（只算门开着区间本身）给出“不做 PD 确认光靠门覆盖能拿多少 C2”的上界参照；`Strategy_B_C2` 才是门内 PD 确认后的系统区间。",
        "4. 论文/报告如引用，必须写明：事后探索性组合（第一级 th=0.05 事后低阈值，第二级 OOF 预算 4.0/h 事后选档），分母为 75 对公共配对，并同时报告 Sn_pre、Sn_sys、FAR、亮灯/占空与随机 p。",
        "",
    ])
    md_path = out_dir / "SUMMARY.md"
    C.atomic_write_text(md_path, "\n".join(md))
    files.append(md_path)

    zp = out_dir / "hetero_best2_rep005_pdoof4_v2_review.zip"
    C.make_zip(zp, files)
    C.publish_review(zp)
    return zp, md_path, j_path



# ==================== Self-test (synthetic e2e of production functions, <30s, no server files) ====================

def _synthetic_streams_for_pair(p, s, e, p_idx, make_pre_gap=False):
    base = s - 4000.0
    # Rep 15s windows over 36000s with two EDF breaks: one common 100s break, and optional pre-window gap for pair 0
    t = np.arange(base + 15.0, base + 36000.0, 15.0, dtype=np.float64)
    keep = ~((t >= base + 12000.0) & (t <= base + 12100.0))
    if make_pre_gap:
        keep &= ~((t >= (s - 2200.0)) & (t <= (s - 200.0)))
    times_r = t[keep]
    t_start_r = times_r - 15.0
    seg_r = C.contiguous_segment_ids(times_r, None, expected_dt=15.0)
    rng = np.random.default_rng(777 + p_idx * 131 + int(s % 997))
    pm = rng.uniform(0.05, 0.30, size=len(times_r))
    pre_burst = (times_r >= s - 1500.0) & (times_r <= s - 420.0)
    pm[pre_burst] = rng.uniform(0.80, 0.95, size=int(pre_burst.sum()))
    far_burst = (times_r >= s - 9000.0) & (times_r <= s - 8820.0) & ((p_idx % 2) == 0)
    pm[far_burst] = rng.uniform(0.75, 0.90, size=int(far_burst.sum()))
    st_R = {
        "times": times_r, "t_start": t_start_r, "step": 15.0, "win": 15.0, "seg": seg_r,
        "pred_mc1": pm, "pred_eval": pm.copy(), "pred_mcd": pm.copy(), "onset": float(s), "end": float(e),
    }

    tp = np.arange(base + 2.0, base + 36000.0, 2.0, dtype=np.float64)
    keep_p = ~((tp >= base + 12000.0) & (tp <= base + 12100.0))
    times_p = tp[keep_p]
    t_start_p = times_p - 2.0
    seg_p = C.contiguous_segment_ids(times_p, None, expected_dt=2.0)
    det = np.zeros((len(times_p), 11), dtype=np.float64)
    det[:, 0] = 0.90
    det[:, 1] = 0.02
    det[:, 2] = 0.02
    for (b0, b1, cls, strength) in (
        (s - 60.0, s + 30.0, 4, 0.85),
        (s - 420.0, s - 360.0, 5, 0.45),
        (s - 6400.0 - 300 * (p_idx % 3), s - 6350.0 - 300 * (p_idx % 3), 6, 0.65),
    ):
        m = (times_p >= b0) & (times_p <= b1)
        det[m, :] = 0.02
        det[m, 0] = 0.03
        det[m, cls] = strength
    st_P = {
        "times": times_p, "t_start": t_start_p, "step": 2.0, "step_sec": 2.0, "seg": seg_p,
        "det": det, "pred": np.zeros(len(times_p)), "onset": float(s), "end": float(e),
    }
    return st_R, st_P


def _self_test():
    t0 = time.time()
    # 1) Pure interval piece helper checks
    M_test = [(1000.0, 2000.0), (2050.0, 4000.0)]
    iv_test = [(900.0, 1500.0), (1500.05, 1700.0), (1990.0, 2100.0), (2500.0, 2600.0)]
    pcs = _dom_pieces_from_intervals(iv_test, M_test)
    assert len(pcs) >= 3
    for a, b in pcs:
        assert any(ma - 1e-6 <= a and b <= mb + 1e-6 for ma, mb in M_test)
    assert abs(_sec(pcs) - _sec(C.intersect_intervals(iv_test, M_test))) < 1e-2

    # 2) OOF chosen CSV loader + label mismatch guard on synthetic 98-row CSV
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "fake_chosen.csv"
        fields = ["budget_target_far", "patient", "fold_k", "chosen_ci", "chosen_label",
                  "target_met_on_other_folds", "fallback_no_other_folds"]
        rows = []
        for i in range(98):
            ci = OV.OOF_CAND_CIS[i % len(OV.OOF_CAND_CIS)]
            rows.append({
                "budget_target_far": "4.0", "patient": f"chb{(i % 20) + 1:02d}", "fold_k": str(i // 20),
                "chosen_ci": str(ci), "chosen_label": PA.cfg_label(PA.FIXED_CONFIGS[ci]),
                "target_met_on_other_folds": "True", "fallback_no_other_folds": "False",
            })
        # Make fold_k unique per patient
        cnt = Counter()
        for r in rows:
            k = cnt[r["patient"]]
            r["fold_k"] = str(k)
            cnt[r["patient"]] += 1
        C.write_csv(csv_p, fields, rows)
        # Budget filter test: 98 for 4.0 (0 others)
        cm, lm = load_oof_chosen_map(csv_p, 4.0)
        assert len(cm) == 98 and len(lm) == 98
        # Corrupt label must trip assertion
        rows_bad = [dict(r) for r in rows]
        rows_bad[0]["chosen_label"] = "WRONG_LABEL"
        C.write_csv(csv_p, fields, rows_bad)
        raised = False
        try:
            load_oof_chosen_map(csv_p, 4.0)
        except AssertionError:
            raised = True
        assert raised, "corrupt chosen_label did not trigger guard"

        # 3) Full synthetic e2e through production pair builder + assemble_all_jobs + Phase-2 MC + file writers
        pats = ["chb01", "chb02", "chb03"]
        pbs, pairs_info, chosen_map, label_map, oof_streams, all_seiz_by_p = [], [], {}, {}, {}, {}
        ph_idx = 0
        for pi_p, p in enumerate(pats):
            base = 1_000_000.0 + pi_p * 100_000.0
            seiz = [(base + 4000.0, base + 4060.0), (base + 24000.0, base + 24060.0)]
            all_seiz_by_p[p] = seiz
            for j, (s, e) in enumerate(seiz):
                st_R, st_P = _synthetic_streams_for_pair(p, s, e, ph_idx, make_pre_gap=(ph_idx == 0))
                pi = {"p": p, "rep_heldout": j, "pd_heldout": j, "onset": s, "end": e,
                      "rep_npz": "syn", "pd_npz": "syn"}
                rep_meta = {"evaluable_seizures_abs": seiz}
                pd_meta = {"all_global_seizures_abs": seiz, "evaluable_seizures_abs": seiz}
                pb = HP.build_pair_base(pi, st_R, st_P, rep_meta, pd_meta, 300.0, 1800.0)
                pb["_rep_probs_causal"] = C.apply_mmcd(st_R["pred_mc1"], st_R["seg"], D=2, causal=True)
                pbs.append(pb)
                pairs_info.append(pi)
                fk = (p, j)
                ci = OV.OOF_CAND_CIS[(ph_idx * 3) % len(OV.OOF_CAND_CIS)]
                chosen_map[fk] = ci
                label_map[fk] = PA.cfg_label(PA.FIXED_CONFIGS[ci])
                oof_streams[fk] = dict(st_P)
                ph_idx += 1
        assert pbs[0]["pre_mon_h"] == 0.0 and pbs[0]["sys_mon_h"] > 0.0, ("synthetic zero-pre target setup failed", pbs[0]["pre_mon_h"])

        meta_info = {"mmcd_d": 2, "k_p": 3, "n_p": 10, "refr_r": 1800.0, "sph_c": 300.0, "sop_c": 1800.0}
        gate_specs = [("env_C2", "env_C2", 0.0), ("G900s", "run_G", 900.0)]
        gate_sec_lookup = {"G900s": 900.0}
        c2g, ovg, ptg, info_rows = assemble_all_jobs(
            pbs, pairs_info, meta_info, 0.6, chosen_map, label_map, oof_streams, all_seiz_by_p, gate_specs, cond_by_onset=None
        )
        assert len(c2g) == 6 and len(ovg) == 8 and len(ptg) == 6, (len(c2g), len(ovg), len(ptg))

        B = 80
        c2_j, c2_csv = run_c2_jobs_mc(c2g, ordered_method_keys(gate_specs, "c2"), B, 1234, gate_sec_lookup)
        ov_j, ov_csv = run_ov_jobs_mc(ovg, ordered_method_keys(gate_specs, "ov"), B, 2345, gate_sec_lookup)
        pt_j, pt_csv = run_pt_jobs_mc(ptg, ordered_method_keys(gate_specs, "pt"), B, 3456, gate_sec_lookup)
        # Repeatability check for deterministic seeds
        _pt_j2, pt_csv2 = run_pt_jobs_mc(ptg, ordered_method_keys(gate_specs, "pt"), B, 3456, gate_sec_lookup)
        assert [r["p_pre_pair"] for r in pt_csv] == [r["p_pre_pair"] for r in pt_csv2], "MC not seed-deterministic"

        for r in c2_csv:
            assert 0.0 < r["p_pre_pair"] <= 1.0 and 0.0 < r["p_sys_pat"] <= 1.0
            assert r["sub_pairs"] == 5, ("zero-pre pair must be excluded from observable subset", r["sub_pairs"])
        for r in ov_csv:
            assert 0.0 < r["p_pair"] <= 1.0 and 0.0 < r["p_pat"] <= 1.0
            exp_sub = 5 if r["target_kind"] == "pre_ex" else 6
            assert r["sub_pairs"] == exp_sub, ("OV observable subset count wrong", r["target_kind"], r["sub_pairs"], exp_sub)
        for r in pt_csv:
            assert r["sub_pairs"] == 5

        # Smoke-test both PD anchor functions and aggregate_det key compatibility on synthetic streams
        syn_recs_s, syn_recs_o = [], []
        for fk_s, st_s in sorted(oof_streams.items()):
            dom_s = C.domain_intervals_from_mask(st_s["times"], np.ones(len(st_s["times"]), dtype=bool), st_s["step_sec"])
            all_s_s = all_seiz_by_p[fk_s[0]]
            _ts, ms_s = PA.official_det_eval(st_s, dom_s, all_s_s, 2.0, 30.0, "argmax_ictal", 0.5)
            syn_recs_s.append({"p": fk_s[0], "k": fk_s[1], "hit": ms_s["hit"], "fa": ms_s["fa"], "fh": ms_s["fh"], "latency": ms_s["latency"]})
            r_o = OV.eval_overlap_fold(st_s, dom_s, all_s_s, "argmax_ictal", 0.5, 30.0, event_gap=2.0)
            syn_recs_o.append({"p": fk_s[0], "k": fk_s[1], "hit": r_o["hit"], "fa": r_o["fa"], "fh": r_o["fh"], "latency": r_o["latency"]})
        agg_s_t = OV.aggregate_fold_records(syn_recs_s)
        agg_o_t = OV.aggregate_fold_records(syn_recs_o)
        for a_t in (agg_s_t, agg_o_t):
            assert all(k in a_t for k in ("hits", "total_false_events", "far_pooled", "sn_fold_micro"))

        anchors_mock = {
            "rep_thr": 0.05,
            "rep_c2_th_full100": {"hits": 87, "fa_count": 243, "fa_hours": 352.0883, "far_pooled_per_h": 0.690168, "state_time_pct_pooled": 3.78},
            "oof_budget": 4.0,
            "pd_oof_ungated_98_overlap": {"hits": 87, "n_folds": 98, "sn_fold_micro": 87 / 98, "far_pooled": 2.1749, "total_false_events": 2073},
            "oof_chosen_ci_dist": {"mock": 1},
            "pd_fixed05_ungated_98_strict": {"hits": 55, "total_false_events": 8324, "far_pooled": 8.7332},
            "pd_fixed05_ungated_98_overlap_ex": {"hits": 97, "total_false_events": 8241, "far_pooled": 8.6461},
        }
        out_mock = Path(td) / "mock_out"
        args_mock = argparse.Namespace(rep_thr=0.05, pd_oof_budget=4.0, expect_pairs=6, n_rep=B, seed=1234)
        zp, md_p, j_p = write_all_outputs(
            out_mock, args_mock, anchors_mock, gate_specs, meta_info, c2_j, c2_csv, ov_j, ov_csv, pt_j, pt_csv,
            c2g, ovg, ptg, info_rows,
        )
        assert zp.is_file() and md_p.is_file() and j_p.is_file()
        import zipfile
        with zipfile.ZipFile(zp) as zf:
            assert zf.testzip() is None and len(zf.namelist()) == 9, zf.namelist()
    print(f"[self-test] synthetic e2e OK in {time.time()-t0:.2f}s", flush=True)


# ==================== Formal entry ====================

def _print_best2_overview(gate_specs, c2_csv, ov_csv, pt_csv):
    c2_map = {(r["group"], r["method"]): r for r in c2_csv}
    ov_map = {(r["group"], r["method"], r["target_kind"]): r for r in ov_csv}
    pt_map = {(r["group"], r["method"]): r for r in pt_csv}
    lines = [
        "",
        "================ 核心速览：两个事后最佳点拼成的两级系统（75 对零泄漏配对，全量主分母） ================",
        "【单模型/参照基线（同样 75 对公共分母与公共域 M，注意不是 100/98 分母的原表数字）】",
    ]
    r_s1 = c2_map[("REF_ALONE", "S1_C2_Rep_alone")]
    r_pdo = ov_map[("REF_ALONE", "PD_alone_OOF_ex", "sys_ex")]
    r_pdo_pre = ov_map[("REF_ALONE", "PD_alone_OOF_ex", "pre_ex")]
    lines.append(
        f"  - RepNet 单独 (th=0.05 因果MMCD) C2 口径在75对上：C2_sys={r_s1['hit_sys']}/{r_s1['pairs']} ({r_s1['sn_sys_micro_pct']:.2f}%)，"
        f"C2_pre={r_s1['hit_pre']}/{r_s1['pairs']} ({r_s1['sn_pre_micro_pct']:.2f}%)，FAR段/h={r_s1['far_per_h']:.4f}"
    )
    lines.append(
        f"  - PDNet 检测常开单独 (每折 OOF ci) 允许重叠豁免在75对公共域M上：sys_ex={r_pdo['hits']}/{r_pdo['pairs']} ({r_pdo['sn_micro_pct']:.2f}%, FAR={r_pdo['far_pooled_per_h']:.4f}/h 非发作分母)，"
        f"pre_ex={r_pdo_pre['hits']}/{r_pdo_pre['pairs']} ({r_pdo_pre['sn_micro_pct']:.2f}%)"
    )
    lines.append("")
    lines.append("【两级串联组合（第一级 RepNet th=0.05 门控，第二级门内 PD 该折 OOF ci 确认）】")
    for g_tag, _, _ in gate_specs:
        a = c2_map[(g_tag, "Strategy_B_C2")]
        b_pre = ov_map[(g_tag, "Strategy_B_ex", "pre_ex")]
        b_sys = ov_map[(g_tag, "Strategy_B_ex", "sys_ex")]
        c = pt_map[(g_tag, "Strategy_B_point")]
        lines.append(f"\n  ▶ 门控方式 {g_tag}：门控占空比 {a['gate_duty_pct']:.2f}%，解析平均算力 {a['analytic_mac_m_per_s']:.4f} M MACs/s")
        lines.append(
            f"    [C2 包络覆盖] C2_pre={a['hit_pre']}/{a['pairs']} ({a['sn_pre_micro_pct']:.2f}%, 随机期望 {a['null_pre_hits_pair']:.2f} 折, p={a['p_pre_pair_fmt']}/{a['p_pre_pat_fmt']}, 双显著={'是' if a['double_sig_pre'] else '否'})；"
            f"C2_sys={a['hit_sys']}/{a['pairs']} ({a['sn_sys_micro_pct']:.2f}%, 随机期望 {a['null_sys_hits_pair']:.2f} 折, p={a['p_sys_pair_fmt']}/{a['p_sys_pat_fmt']}, 双显著={'是' if a['double_sig_sys'] else '否'})；"
            f"FA={a['far_per_h']:.4f} 段/h, 亮灯={a['fa_time_pct']:.2f}%(随机 {a['null_fa_time_pct']:.2f}%)"
        )
        lines.append(
            f"    [重叠豁免事件] sys_ex([onset,end]重叠)={b_sys['hits']}/{b_sys['pairs']} ({b_sys['sn_micro_pct']:.2f}%, 随机 {b_sys['null_hits_pair']:.2f}, p={b_sys['p_pair_fmt']}/{b_sys['p_pat_fmt']}, 双显著={'是' if b_sys['double_sig'] else '否'}, FAR豁免后={b_sys['far_pooled_per_h']:.4f}/h)；"
            f"pre_ex([-35m,-5m)重叠)={b_pre['hits']}/{b_pre['pairs']} ({b_pre['sn_micro_pct']:.2f}%, p={b_pre['p_pair_fmt']}/{b_pre['p_pat_fmt']}, FAR={b_pre['far_pooled_per_h']:.4f}/h)"
        )
        lines.append(
            f"    [用户通知点·策略B] 点Sn_pre={c['hit_pre']}/{c['pairs']} ({c['sn_pre_micro_pct']:.2f}%, 随机 {c['null_sn_pre_pct']:.2f}%, p={c['p_pre_pair_fmt']}/{c['p_pre_pat_fmt']})；"
            f"点Sn_sys={c['hit_sys']}/{c['pairs']} ({c['sn_sys_micro_pct']:.2f}%, p={c['p_sys_pair_fmt']}/{c['p_sys_pat_fmt']})；FA={c['far_pooled_per_h']:.4f} 次/h(随机 {c['null_far_per_h']:.4f})"
        )
    print("\n".join(lines), flush=True)


def main():
    ap = argparse.ArgumentParser(description="异构事后最佳组合：RepNet th0.05 C2门控 + PDNet OOF预算4.0/h门内确认（纯CPU离线）")
    base_fix = Path.home() / "simulation" / "epilepsy_fix_20261229"
    ap.add_argument("--rep-run-dir", default=str(base_fix / "repnet_r1_loso" / "main_v4"))
    ap.add_argument("--rep-cache", default=str(base_fix / "p07_data" / "cache" / "repnet"))
    ap.add_argument("--pd-run-dir", default=str(base_fix / "p05_pdnet" / "main_classbal_eq9"))
    ap.add_argument("--pd-cache", default=str(base_fix / "p07_data" / "cache" / "pdnet"))
    ap.add_argument("--oof-chosen-csv", default=str(base_fix / "p05_pdnet" / "det_overlap_4emit_v2_20261231" / "overlap_oof_chosen_per_fold.csv"))
    ap.add_argument("--oof-summary-csv", default="")
    ap.add_argument("--c2-lowthr-json", default="")
    ap.add_argument("--rep-thr", type=float, default=0.05)
    ap.add_argument("--pd-oof-budget", type=float, default=4.0)
    ap.add_argument("--gate-secs", default="900,1800,3600", help="逗号分隔的固定门长秒数（默认 15/30/60 min）")
    ap.add_argument("--env-gate", type=int, default=1, choices=[0, 1], help="1=额外计算 C2 报警段包络门（默认开）")
    ap.add_argument("--expect-pairs", type=int, default=75)
    ap.add_argument("--n-rep", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261231)
    ap.add_argument("--out", default=str(base_fix / "hetero_best2_rep005_pdoof4_20261231_v2"))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        with C.isolated_review_env():
            _self_test()
        return

    t_all = time.time()
    out_dir = Path(args.out).expanduser().resolve()
    rep_run = Path(args.rep_run_dir).expanduser().resolve()
    pd_run = Path(args.pd_run_dir).expanduser().resolve()
    for forbidden in (rep_run, pd_run, HERE):
        assert out_dir != forbidden and out_dir not in forbidden.parents, f"--out unsafe (inside/equals {forbidden}): {out_dir}"
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"--out 目录非空，拒绝覆盖已有结果（请换全新目录）: {out_dir}")

    print("================================================================================================", flush=True)
    print("异构事后最佳组合离线联测（纯 CPU，只读；输出目录全新）", flush=True)
    print("声明：" + POST_HOC_NOTE, flush=True)
    print("================================================================================================", flush=True)

    chosen_map, label_map, all_seiz_by_p, oof_streams, dom_by_fk, anchors, meta_info, cond_by_onset, issue_by_onset = (
        run_anchors_and_load_pd(args)
    )
    rs = json.loads((rep_run / "summary.json").read_text(encoding="utf-8"))
    rep_pats = list(rs["patients_requested"])
    pd_pats = sorted({k[0] for k in oof_streams.keys()})
    common_pats = sorted(set(rep_pats) & set(pd_pats))
    assert len(common_pats) == 17, f"common patients {len(common_pats)} != 17"

    rep_idx = HP.load_fold_index(rep_run, "rep", rep_pats, int(rs["total_folds"]))
    pd_idx = HP.load_fold_index(pd_run, "pd", pd_pats, 98)
    rep_metas = {p: C.load_clean_cache_meta(Path(args.rep_cache) / p) for p in rep_pats}
    pd_metas = {p: C.load_clean_cache_meta(Path(args.pd_cache) / p) for p in pd_pats}
    pairs_info = HP.find_strict_pairs(rep_idx, pd_idx, rep_metas, pd_metas, common_pats)
    assert len(pairs_info) == int(args.expect_pairs), f"pairs {len(pairs_info)} != expect {args.expect_pairs}"
    if int(args.expect_pairs) == 75:
        got_pp = Counter(m["p"] for m in pairs_info)
        assert dict(got_pp) == HP.AUDIT_EXPECT_PAIRS_PER_PATIENT, (dict(got_pp), HP.AUDIT_EXPECT_PAIRS_PER_PATIENT)

    mmcd_d = int(meta_info["mmcd_d"])
    pbs = []
    for pi in pairs_info:
        rst, pst = HP._load_rep_stream(pi["rep_npz"]), HP._load_pd_stream(pi["pd_npz"])
        all_s = all_seiz_by_p[pi["p"]]
        assert len(all_s) == len(pd_metas[pi["p"]]["all_global_seizures_abs"])
        assert all(abs(a1 - b1) < 1e-3 and abs(a2 - b2) < 1e-3 for (a1, a2), (b1, b2) in zip(all_s, pd_metas[pi["p"]]["all_global_seizures_abs"]))
        pb = HP.build_pair_base(pi, rst, pst, rep_metas[pi["p"]], pd_metas[pi["p"]], meta_info["sph_c"], meta_info["sop_c"])
        pb["_rep_probs_causal"] = C.apply_mmcd(rst["pred_mc1"], rst["seg"], D=mmcd_d, causal=True)
        pbs.append(pb)

    gate_specs = build_gate_specs(args)
    gate_sec_lookup = {t: s for t, k, s in gate_specs if k == "run_G"}
    t1 = time.time()
    print(f"[phase 1] 构建全部 {len(pbs)} 对 × {len(gate_specs)} 门控配置的观测指标与三套圆环模型，并逐对暴力对拍（零抽样）...", flush=True)
    c2_groups, ov_groups, pt_groups, info_rows = assemble_all_jobs(
        pbs, pairs_info, meta_info, float(args.rep_thr), chosen_map, label_map,
        oof_streams, all_seiz_by_p, gate_specs, cond_by_onset=cond_by_onset,
    )
    n_c2_ver = sum(len(g["models"]) for g in c2_groups.values())
    n_ov_ver = sum(len(g["models"]) for g in ov_groups.values())
    n_pt_ver = sum(len(g["models"]) for g in pt_groups.values())
    print(f"[phase 1 OK] 全部圆环模型抽样前暴力对拍通过：C2 {n_c2_ver} 个（含 pre/sys 双目标共享相位）、"
          f"OV {n_ov_ver} 个包络圆环、PT {n_pt_ver} 个点圆环；耗时 {time.time()-t1:.1f}s。开始 Monte Carlo B={args.n_rep}...", flush=True)

    c2_j, c2_csv = run_c2_jobs_mc(c2_groups, ordered_method_keys(gate_specs, "c2"), args.n_rep, args.seed, gate_sec_lookup)
    ov_j, ov_csv = run_ov_jobs_mc(ov_groups, ordered_method_keys(gate_specs, "ov"), args.n_rep, args.seed, gate_sec_lookup)
    pt_j, pt_csv = run_pt_jobs_mc(pt_groups, ordered_method_keys(gate_specs, "pt"), args.n_rep, args.seed, gate_sec_lookup)

    _print_best2_overview(gate_specs, c2_csv, ov_csv, pt_csv)
    zp, md_p, j_p = write_all_outputs(
        out_dir, args, anchors, gate_specs, meta_info, c2_j, c2_csv, ov_j, ov_csv, pt_j, pt_csv,
        c2_groups, ov_groups, pt_groups, info_rows,
    )
    print(f"\nDONE in {time.time()-t_all:.1f}s -> zip={zp}\nMD={md_p}\nJSON={j_p}", flush=True)


if __name__ == "__main__":
    main()
