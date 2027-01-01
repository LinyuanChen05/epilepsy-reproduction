#!/usr/bin/env python
"""RepNet 宽度消融后汇总与 4 种第一级发射器对打 v2（纯 CPU 离线重评分，训练与 postprocess 已完成之后运行）。

v2 相对已失败的 fix_width_ablation_4emit_eval_20261230.py 的唯一逻辑修正与加固：
  1. 修复 baseline 分支断言 bug：v1 对 idx=0 的 baseline（run_dir 就是 main_v4 本身）也断言 diff_keys == ["widths"]，
     导致 diff_keys=[] 保护性退出。v2 对 baseline 断言 tc_w == base_tc（diff_keys == []），
     仅对 narrow / wide 断言 train_config 与 main_v4 仅差 'widths' 一键。
  2. 额外逐折强校验：100 个 fold JSON 的 train_config 与该宽度 run_config_shard*.json 全等、
     model_profile 与 shard 头全等；三个宽度的 unfused/fused 参数量互不相同；cache_root 一致。
  3. out_dir 非空检查前置到计算之前（失败快速退出，不白跑 MC）；lead/FA 打印防 None/NaN；
     新增跨宽度并排总表（表 D）。

单变量硬保护（全部保留并加强）：
  - 三个宽度均为 100 折非 partial 完整 LOSO（18 病人）；测试窗 times 与 (onset,end) 逐折 np.array_equal。
  - 每个宽度的 SEG_START_REFR C0@0.5 与各自 summary.json 的 mmcd_causal_mc C0 hits/FA/Sn/FPR 误差 <1e-12。
  - baseline 额外通过 V2.core_compare 对 rescore_conventions_summary.json 的 C0/C1/C2/S2B 观测与原种子随机硬对账。
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import argparse
import contextlib
import csv
import hashlib
import io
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

PINNED = {
    "fix_common_20261229.py": "3598b99eeb740f69590a0a1f6a48e240a3ce8d8af56379dd3c7f606e004aeb2c",
    "fix_repnet_v4_rescore_conventions_20261230.py": "36aaf0db9a2ee4034da7421245211506fa4a4d1c79f7b89be465812d11aea6bf",
    "fix_repnet_old_vs_new_postproc_v2_20261230.py": "46400bb3e5732b26291446d5dccdbcdcee1db630f7c2643e0103611d7d25718d",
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
assert not torch.cuda.is_available() and not torch.cuda.is_initialized(), "Strictly CPU-only evaluation."

from fix_common_20261229 import load_clean_cache_meta, atomic_write_json, atomic_write_text, write_csv, make_zip, publish_review
import fix_repnet_v4_rescore_conventions_20261230 as R
import fix_repnet_old_vs_new_postproc_v2_20261230 as V2

assert Path(R.__file__).resolve() == (HERE / "fix_repnet_v4_rescore_conventions_20261230.py").resolve()
assert Path(V2.__file__).resolve() == (HERE / "fix_repnet_old_vs_new_postproc_v2_20261230.py").resolve()


def assert_single_variable_tc(base_tc, tc_w, expected_widths, is_baseline=False):
    assert tc_w["widths"] == list(expected_widths), ("widths field mismatch", tc_w["widths"], expected_widths)
    diff_keys = sorted(k for k in set(base_tc.keys()) | set(tc_w.keys()) if base_tc.get(k) != tc_w.get(k))
    if is_baseline:
        assert diff_keys == [], ("baseline train_config must equal main_v4 train_config exactly", diff_keys)
    else:
        assert diff_keys == ["widths"], ("width ablation must differ ONLY in 'widths' train_config key", diff_keys)
    return diff_keys


def tieout_width_c0(c0_row_from_core, summary_c0):
    assert int(c0_row_from_core["hits"]) == int(summary_c0["hits"]), ("width C0 hits mismatch vs summary.json", c0_row_from_core["hits"], summary_c0["hits"])
    assert int(c0_row_from_core["fa_count"]) == int(summary_c0["false_events_clean_interictal"]), "width C0 FA mismatch"
    for a, b in ((c0_row_from_core["sn_micro"], summary_c0["sn_fold_micro"]),
                 (c0_row_from_core["sn_macro"], summary_c0["sn_patient_macro"]),
                 (c0_row_from_core["far_per_h"], summary_c0["fpr_pooled_per_h"]),
                 (c0_row_from_core["fa_hours"], summary_c0["false_hours_clean_interictal"])):
        assert abs(float(a) - float(b)) < 1e-12, ("width C0 float tie-out", a, b)


def read_shard_train_configs(run_dir):
    files = sorted(Path(run_dir).glob("run_config_shard*.json"))
    assert len(files) == 2, f"expect 2 run_config_shard*.json in {run_dir}, found {len(files)}"
    cfgs = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    tc0, tc1 = cfgs[0]["train_config"], cfgs[1]["train_config"]
    assert tc0 == tc1, f"shard train_config mismatch in {run_dir}"
    return tc0, cfgs


def verify_folds_and_mean_seconds(run_dir, tc_w, prof_expected):
    fjs = sorted((Path(run_dir) / "folds").glob("*.json"))
    assert len(fjs) == 100, f"expect 100 fold JSONs in {run_dir}/folds, got {len(fjs)}"
    vals = []
    for f in fjs:
        d = json.loads(f.read_text(encoding="utf-8"))
        assert d["train_config"] == tc_w, ("fold train_config != run_config train_config", f.name)
        assert d["model_profile"] == prof_expected, ("fold model_profile != shard model_profile", f.name)
        if "train_and_eval_seconds" in d and d["train_and_eval_seconds"] is not None:
            vals.append(float(d["train_and_eval_seconds"]))
    return float(np.mean(vals)) if vals else float("nan")


def run_one_width_core(contexts, mmcd_d, modes, thrs, n_rep, seed, prev_rescore, common82_mask):
    return V2.core_compare(contexts, list(modes), list(thrs), int(mmcd_d), int(n_rep), int(seed),
                           prev_rescore=prev_rescore, do_mc=True, common82_mask=common82_mask)


def write_csv_strict(path, rows):
    fields = list(rows[0].keys())
    fset = set(fields)
    for i, r in enumerate(rows):
        assert set(r.keys()) == fset, ("inconsistent CSV keys", path.name, i)
    write_csv(path, fields, rows)
    return path


def _fmt_lead(v):
    if v is None:
        return "—"
    fv = float(v)
    if math.isnan(fv):
        return "—"
    return f"{fv:.1f}m"


def _fmt_far_and_null(r):
    if r["null_far_per_h"] is None:
        return f"{r['far_per_h']:.4f}"
    return f"{r['far_per_h']:.4f}（随{float(r['null_far_per_h']):.3f}）"


def main_eval(args):
    t_start = time.time()
    main_v4 = Path(args.main_v4_dir).expanduser()
    abl_root = Path(args.ablation_root).expanduser()
    out_dir = Path(args.out).expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"输出目录已存在且非空，拒绝覆盖：{out_dir}。请换全新 --out 路径。")

    base_tc, base_cfgs = read_shard_train_configs(main_v4)
    assert base_tc["widths"] == [16, 32, 64], base_tc["widths"]

    width_specs = [
        ("baseline_16_32_64", [16, 32, 64], main_v4, True),
        ("narrow_8_16_32", [8, 16, 32], abl_root / "w8_16_32", False),
        ("wide_32_64_128", [32, 64, 128], abl_root / "w32_64_128", False),
    ]

    modes = [x.strip() for x in args.eval_modes.split(",") if x.strip()]
    assert "mmcd_causal_mc" in modes, "eval-modes must include mmcd_causal_mc for C0/C1 anchor tie-outs"
    thrs = [float(x) for x in args.thrs.split(",") if x.strip()]
    assert 0.5 in thrs and 0.1 in thrs, "thrs must include 0.5 and 0.1 for anchor tie-outs"

    prev_rescore = json.loads(Path(args.rescore_json).expanduser().read_text(encoding="utf-8")) if Path(args.rescore_json).expanduser().is_file() else None
    if prev_rescore is None:
        raise SystemExit(f"missing rescore summary for baseline anchor tie-out: {args.rescore_json}")

    # Phase 1: cheap config/fold guards for ALL widths BEFORE any core_compare / Monte Carlo
    prepared = []
    base_cache_str = str(Path(base_cfgs[0]["cache_root"]).expanduser())
    for label, exp_w, run_dir, is_main in width_specs:
        assert run_dir.is_dir(), f"missing run_dir {run_dir}"
        s_path = run_dir / "summary.json"
        assert s_path.is_file(), f"missing aggregated summary.json (postprocess must complete first): {s_path}"
        s_json = json.loads(s_path.read_text(encoding="utf-8"))
        assert int(s_json["total_folds"]) == 100 and not s_json["allow_partial"] and int(s_json["patient_count"]) == 18, (
            label, "incomplete/partial summary", s_json["total_folds"], s_json["allow_partial"])

        tc_w, _cfgs = read_shard_train_configs(run_dir)
        diff_keys = assert_single_variable_tc(base_tc, tc_w, exp_w, is_baseline=is_main)
        assert str(Path(_cfgs[0]["cache_root"]).expanduser()) == base_cache_str, (label, "cache_root differs from main_v4")
        prof_u = s_json["model_profile"]["unfused"]
        prof_f = s_json["model_profile"]["fused"]
        assert _cfgs[0]["model_profile"] == s_json["model_profile"], (label, "shard model_profile != summary model_profile")
        mean_sec = verify_folds_and_mean_seconds(run_dir, tc_w, s_json["model_profile"])
        prepared.append({"label": label, "exp_w": exp_w, "run_dir": run_dir, "is_main": is_main,
                         "s_json": s_json, "cfgs": _cfgs, "mean_sec": mean_sec, "diff_keys": diff_keys,
                         "prof_u": prof_u, "prof_f": prof_f})
        kind = f"train_config identical to main_v4 (diff_keys={diff_keys})" if is_main else f"train_config differs from main_v4 ONLY in widths (diff_keys={diff_keys})"
        print(f"[pre-flight config guard OK] {label}: {kind}, widths={exp_w}, 100 fold train_config/model_profile exact match", flush=True)
    assert len({it["prof_u"]["params"] for it in prepared}) == 3, "unfused param counts must differ across 3 widths"
    assert len({it["prof_f"]["params"] for it in prepared}) == 3, "fused param counts must differ across 3 widths"

    # Phase 2: load contexts and verify cross-width test stream/target identity BEFORE any Monte Carlo
    contexts_by_label = {}
    for item in prepared:
        label = item["label"]
        _cfgs = item["cfgs"]
        contexts, _fp, _mp = R.build_fold_contexts(item["s_json"], item["run_dir"], Path(_cfgs[0]["cache_root"]), 100)
        assert len(contexts) == 100
        contexts_by_label[label] = contexts

    cb = contexts_by_label["baseline_16_32_64"]
    assert [c["key"] for c in cb] == [c["key"] for c in contexts_by_label["narrow_8_16_32"]] == [c["key"] for c in contexts_by_label["wide_32_64_128"]]
    for label in ("baseline_16_32_64", "narrow_8_16_32", "wide_32_64_128"):
        cw = contexts_by_label[label]
        for i in range(100):
            assert np.array_equal(cb[i]["st"]["times"], cw[i]["st"]["times"]), (label, i, "test times differ across widths")
            assert float(cb[i]["st"]["onset"]) == float(cw[i]["st"]["onset"]) and float(cb[i]["st"]["end"]) == float(cw[i]["st"]["end"]), (label, i, "onset/end differ")
    print("[pre-flight cross-width stream & target identity OK] All 100 folds have bit-identical test times and (onset,end) across 3 widths", flush=True)

    # Phase 3: heavy 4-emitter core_compare + per-width C0 tie-out
    width_train_rows = []
    point_all_rows = []
    c2_all_rows = []
    per_fold_all = []
    for idx, item in enumerate(prepared):
        label, exp_w, is_main = item["label"], item["exp_w"], item["is_main"]
        s_json, prof_u, prof_f, mean_sec = item["s_json"], item["prof_u"], item["prof_f"], item["mean_sec"]
        mc_sum = s_json["systems"]["fixed"]["mmcd_causal_mc"]
        be_sum = s_json["systems"]["fixed"]["base_eval"]
        pm_sum = s_json["systems"]["fixed"]["mmcd_paper_mc"]
        print(f"[core start] {label}: running 4-emitter core_compare (modes={modes}, thrs={thrs}, B={args.n_rep}) ...", flush=True)
        prev_for_core = prev_rescore if is_main else None
        res = run_one_width_core(contexts_by_label[label], int(s_json["mmcd_D"]), modes, thrs, args.n_rep,
                                 int(args.seed) + idx * 100000, prev_for_core, None)

        c0_row = next(r for r in res["point_rows"] if r["emitter"] == "SEG_START_REFR" and r["conv"] == "C0"
                      and r["mname"] == "mmcd_causal_mc" and abs(r["thr"] - 0.5) < 1e-9)
        tieout_width_c0(c0_row, mc_sum)
        print(f"[C0 tie-out OK] {label}: locked harness C0@0.5 = {c0_row['hits']}/100, FA={c0_row['fa_count']}, FH={c0_row['fa_hours']:.4f} matches summary.json bit-exact ({time.time() - t_start:.1f}s elapsed)", flush=True)
        if is_main:
            print(f"[baseline rescore tie-out] {res['tie_msg']}", flush=True)

        width_train_rows.append({
            "width_label": label, "widths": str(exp_w), "source": "formal_main_v4_readonly" if is_main else "new_loso_training",
            "params_unfused": prof_u["params"], "params_fused": prof_f["params"],
            "macs_unfused": prof_u["macs"], "macs_fused": prof_f["macs"],
            "auc_causal_mc": mc_sum["auc_window_oof_fold_macro"], "valid_auc_folds": mc_sum["folds_with_valid_auc"],
            "auc_base_eval": be_sum["auc_window_oof_fold_macro"], "auc_paper_mc": pm_sum["auc_window_oof_fold_macro"],
            "formal_c0_sn_micro": mc_sum["sn_fold_micro"], "formal_c0_sn_macro": mc_sum["sn_patient_macro"],
            "formal_c0_fpr_pooled": mc_sum["fpr_pooled_per_h"], "formal_c0_fpr_macro": mc_sum["fpr_patient_macro_per_h"],
            "mean_fold_train_eval_sec": mean_sec,
        })

        for r in res["point_rows"]:
            point_all_rows.append({"width_label": label, "widths_str": str(exp_w), **r})
        for r in res["c2_rows"]:
            c2_all_rows.append({"width_label": label, "widths_str": str(exp_w), **r})
        for r in res["per_fold_rows"]:
            per_fold_all.append({"width_label": label, **r})

    out_dir.mkdir(parents=True, exist_ok=True)

    files = [
        write_csv_strict(out_dir / "width_training_summary.csv", width_train_rows),
        write_csv_strict(out_dir / "width_4emit_point_all.csv", point_all_rows),
        write_csv_strict(out_dir / "width_4emit_c2_ref.csv", c2_all_rows),
        write_csv_strict(out_dir / "width_per_fold_diagnostics.csv", per_fold_all),
    ]
    summary_out = {
        "script_version": "v2", "n_rep": args.n_rep, "modes": modes, "thrs": thrs,
        "width_train_rows": width_train_rows,
        "width_4emit_point_rows": point_all_rows, "width_c2_rows": c2_all_rows,
        "baseline_rescore_tie_msg": "see stdout [baseline rescore tie-out] line",
        "elapsed_sec": time.time() - t_start, "pinned_sha256": PINNED,
    }
    pj = out_dir / "width_ablation_4emit_summary.json"
    atomic_write_json(pj, summary_out); files.append(pj)
    pr = out_dir / "README_WIDTH_ABLATION.txt"
    atomic_write_text(pr, (
        "RepNet 宽度消融 + 4 种第一级发射器对打说明 v2（只读概率与正式汇总；训练由锁定 fix_repnet_loso_v4_20261230.py 执行）。\n"
        "- 单变量硬断言：baseline 与 main_v4 train_config 完全相同；narrow/wide 与 main_v4 仅 widths 不同；100 折 fold JSON 的 train_config 与 model_profile 逐折全等；三个宽度参数量互不相同。\n"
        "- 三个宽度 100 折测试窗 times 与 (onset,end) 逐折完全相同，cache_root 一致。\n"
        "- 基线 16,32,64 只读复用正式 main_v4，并与 rescore_conventions_summary.json 做了 C0/C1/C2/S2B 观测及随机检验（原种子）硬对账；三个宽度的 C0@0.5 段首结果也均与各自 summary.json 硬对账一致。\n"
        "- 4 发射器对打直接调用 v2 已验证 core_compare：C0（[-30m,-5m]）、C1（[-35m,-5m]）、S2B（非豁免全域）点口径 + C2 包络覆盖口径；命中三分解①/②/③定义同 v2 README。\n"
        "- 统计纪律：th=0.5 为预注册固定阈值主结果；th=0.1 为阈值扫描对照点。不同宽度在同一阈值/发射器下的对比为同测试目标单变量对照；从扫描点挑最优工作点仍属事后比较，须连同随机 p、FA 与亮灯占比阅读。\n"
    )); files.append(pr)
    zp = out_dir / "width_ablation_4emit_v2_review.zip"
    make_zip(zp, files)
    dst = publish_review(zp)

    wt_rows = []
    for r in width_train_rows:
        wt_rows.append([
            r["width_label"], r["widths"],
            f"{r['params_fused']:,}", f"{r['macs_fused']/1e6:.2f}M",
            f"{r['auc_causal_mc']:.4f}", f"{r['auc_base_eval']:.4f}", f"{r['auc_paper_mc']:.4f}",
            f"{100*r['formal_c0_sn_micro']:.2f}% / {100*r['formal_c0_sn_macro']:.2f}%",
            f"{r['formal_c0_fpr_pooled']:.4f}",
            f"{r['mean_fold_train_eval_sec']:.1f}s",
        ])
    V2.print_table("表 A · 三宽度参数量/算力、窗口 AUC 与正式 C0@0.5 主结果对照（同一 100 fold 测试流硬对账）",
                   ["宽度组", "widths", "融合参数", "融合MACs", "AUC(因果MMCD)", "AUC(base)", "AUC(块MMCD)", "C0 Sn微/宏@0.5", "C0 FPRpool", "折均训练秒"], wt_rows)

    em_short = {"OLD_REEMIT": "1旧滑窗重发", "SEG_ISO_REEMIT": "2段隔离滑窗重发", "SEG_START_REFR": "3段首+30min抑制", "SEG_START_NOREFR": "4段首无抑制"}
    wl_order = ["baseline_16_32_64", "narrow_8_16_32", "wide_32_64_128"]
    w_short = {"baseline_16_32_64": "基线16,32,64", "narrow_8_16_32": "窄8,16,32", "wide_32_64_128": "宽32,64,128"}

    def get_pt(label, conv, th, em):
        return next(x for x in point_all_rows if x["width_label"] == label and x["mname"] == "mmcd_causal_mc"
                    and x["conv"] == conv and abs(x["thr"] - th) < 1e-9 and x["emitter"] == em)

    def get_c2(label, th):
        return next(x for x in c2_all_rows if x["width_label"] == label and x["mname"] == "mmcd_causal_mc"
                    and abs(x["thr"] - th) < 1e-9)

    d_rows = []
    d_rows.append(["融合参数量"] + [f"{next(w for w in width_train_rows if w['width_label'] == l)['params_fused']:,}" for l in wl_order])
    d_rows.append(["融合MACs(M)"] + [f"{next(w for w in width_train_rows if w['width_label'] == l)['macs_fused']/1e6:.2f}" for l in wl_order])
    d_rows.append(["窗口AUC(因果MMCD)"] + [f"{next(w for w in width_train_rows if w['width_label'] == l)['auc_causal_mc']:.4f}" for l in wl_order])
    for th in (0.5, 0.1):
        for em in V2.EMITTERS:
            cells = []
            for l in wl_order:
                r = get_pt(l, "C1", th, em)
                pstr = r["p_fold_fmt"] if r["p_fold_fmt"] is not None else "—"
                cells.append(f"{r['hits']}/100, FA/h={r['far_per_h']:.3f}, p={pstr}")
            d_rows.append([f"C1@{th:.2f} {em_short[em]}"] + cells)
        cells_c2 = []
        for l in wl_order:
            rc = get_c2(l, th)
            cells_c2.append(f"{rc['hits']}/100, FA段/h={rc['far_per_h']:.3f}, 亮灯{rc['state_time_pct']:.1f}%")
        d_rows.append([f"C2@{th:.2f}包络覆盖"] + cells_c2)
        cells_s2b = []
        for l in wl_order:
            rs = get_pt(l, "S2B", th, "SEG_START_NOREFR")
            cells_s2b.append(f"非豁免亮灯{rs['state_time_pct']:.2f}%, FA/h={rs['far_per_h']:.3f}")
        d_rows.append([f"S2B@{th:.2f}段首无抑制"] + cells_s2b)
    V2.print_table("表 D · 跨宽度并排总览（mmcd_causal_mc，同一 100 折目标；C1 括号外 FA/h 为干净发作间期误报/h）",
                   ["指标", "基线 16,32,64", "窄 8,16,32", "宽 32,64,128"], d_rows)

    for label in wl_order:
        rows_c1 = []
        for th in (0.5, 0.1):
            if th not in thrs:
                continue
            for em in V2.EMITTERS:
                r = get_pt(label, "C1", th, em)
                pf_sub = [x for x in per_fold_all if x["width_label"] == label and x["mname"] == "mmcd_causal_mc"
                          and x["conv"] == "C1" and abs(x["thr"] - th) < 1e-9 and x["emitter"] == em]
                assert len(pf_sub) == 100, ("per-fold diagnostic rows != 100", label, th, em, len(pf_sub))
                f1 = sum(int(x["hit_segstart_in_fold"]) for x in pf_sub)
                f2 = sum(int(x["hit_only_reemit_or_tail_fold"]) for x in pf_sub)
                f3 = sum(int(x["hit_only_cross_seg_splice_fold"]) for x in pf_sub)
                assert f1 + f2 + f3 == r["hits"]
                rows_c1.append([
                    f"{th:.2f}", em_short[em], f"{r['hits']}/{r['folds']} ({100*r['sn_micro']:.2f}%)",
                    f"{f1}/{f2}/{f3}", _fmt_far_and_null(r),
                    f"{r['p_fold_fmt']}/{r['p_pat_fmt']}" if r["p_fold_fmt"] else "—", _fmt_lead(r["lead_min_mean"]),
                ])
        V2.print_table(f"表 B · {label} · C1 点口径（[-35m,-5m]，严格因果 MMCD，全 100 折）4 发射器对打",
                       ["th", "发射器", "Sn微(命中)", "三分解①/②/③", "干净FA/h(随机)", "随机p(fold/pat)", "命中提前"], rows_c1)

        rows_c2 = []
        for th in (0.5, 0.1):
            if th not in thrs:
                continue
            rc = get_c2(label, th)
            rs = get_pt(label, "S2B", th, "SEG_START_NOREFR")
            rows_c2.append([
                f"{th:.2f}", f"{rc['hits']}/{rc['folds']} ({100*rc['sn_micro']:.2f}%)",
                f"{rc['fa_count']}段 ({rc['far_per_h']:.4f})", f"{rc['state_time_pct']:.2f}%",
                f"{rs['hits']}/100 ({100*rs['sn_micro']:.2f}%)", f"{rs['far_per_h']:.4f}", f"{rs['state_time_pct']:.2f}%",
            ])
        V2.print_table(f"表 C · {label} · C2 覆盖与 S2B 非豁免参照（看宽模型是否更易在 SIH 长亮）",
                       ["th", "C2 Sn(命中)", "C2干净FA段/h", "C2干净亮灯%", "S2B段首Sn", "S2B非豁免FA/h", "S2B非豁免亮灯%"], rows_c2)

    print(f"WIDTH 4-EMITTER EVAL DONE ({time.time() - t_start:.1f}s)", flush=True)
    print(f"[zip OK] {zp}", flush=True)
    print(f"[review published] {dst}", flush=True)
    return zp


def _make_syn_contexts(label):
    contexts = []
    keys = [f"chb{(i // 6) + 1:02d}_k{i % 6:03d}" for i in range(100)]
    for i in range(100):
        s = 100000.0 + i * 120000.0
        tc = (np.arange(1, 6001)) * 15.0 + (s - 45000.0)
        pr = np.full(len(tc), 0.05, dtype=np.float64)
        pr[(tc > s - 1800) & (tc < s - 400)] = 0.7 if i % 2 == 0 else 0.12
        from fix_common_20261229 import contiguous_segment_ids, subtract_intervals as si, intersect_intervals as ii, merge_intervals as mi
        seg = contiguous_segment_ids(tc, np.zeros(len(tc), dtype=np.int64), 15.0)
        st_iv = [(float(tc[0] - 15.0), float(tc[-1]))]
        fa_iv = si(st_iv, [(s - 14400.0, s + 90.0 + 14400.0)])
        P_old, P_lab = [(s - 1800.0, s - 300.0)], [(s - 2100.0, s - 300.0)]
        P_old_mon, P_lab_mon = ii(st_iv, P_old), ii(st_iv, P_lab)
        st = {"times": tc, "t_start": tc - 15.0, "step": 15.0, "win": 15.0, "seg": seg,
              "onset": s, "end": s + 90.0, "pred_mc1": pr, "pred_eval": pr}
        contexts.append({
            "p": f"chb{(i // 6) + 1:02d}", "k": i % 6, "key": keys[i], "st": st, "s_k": s,
            "k_pred": 8, "n_pred": 10, "refractory": 1800.0, "stream_iv": st_iv, "fa_iv": fa_iv,
            "P_old": P_old, "P_lab": P_lab, "d_old": mi(P_old_mon + fa_iv), "d_lab": mi(P_lab_mon + fa_iv),
            "P_old_mon": P_old_mon, "P_lab_mon": P_lab_mon, "T_attr_mon": P_lab_mon, "d_s2a": mi(P_lab_mon + fa_iv),
            "fd_s2a": fa_iv, "d_c2": mi(P_lab_mon + fa_iv), "fd_c2": fa_iv,
            "fd_s2b": si(st_iv, mi([(s - 2100.0, s + 90.0)])), "syn_label": label,
        })
    return contexts


def _self_test_main_eval():
    import tempfile
    from fix_common_20261229 import isolated_review_env

    base_tc = {"widths": [16, 32, 64], "epochs": 40, "batch_size": 128, "lr": 0.004}
    labels_dirs = [("baseline_16_32_64", [16, 32, 64], 39), ("narrow_8_16_32", [8, 16, 32], 41), ("wide_32_64_128", [32, 64, 128], 39)]
    syn_ctx = {l: _make_syn_contexts(l) for l, _, _ in labels_dirs}

    orig_build = R.build_fold_contexts
    orig_core = globals()["run_one_width_core"]
    state = {"bad_narrow_times": False, "core_calls": 0}

    def fake_build(s_json, run_dir, cache_root, expect_folds):
        rn = Path(run_dir).name
        lmap = {"main_v4": "baseline_16_32_64", "w8_16_32": "narrow_8_16_32", "w32_64_128": "wide_32_64_128"}
        label = lmap[rn]
        ctxs = syn_ctx[label]
        if label == "narrow_8_16_32" and state["bad_narrow_times"]:
            ctxs = [dict(c) for c in ctxs]
            st_bad = dict(ctxs[57]["st"])
            t_bad = st_bad["times"].copy(); t_bad[0] += 1.0; st_bad["times"] = t_bad
            ctxs[57] = {**ctxs[57], "st": st_bad}
        return ctxs, {}, {}

    def fake_core(contexts, mmcd_d, modes, thrs, n_rep, seed, prev_rescore, common82_mask):
        state["core_calls"] += 1
        label = contexts[0]["syn_label"]
        c0_hits = next(h for l, _, h in labels_dirs if l == label)
        point_rows, c2_rows, per_fold_rows = [], [], []
        for mname in modes:
            for th in thrs:
                for em in V2.EMITTERS:
                    for cv in ("C0", "C1", "S2B"):
                        if cv == "C0" and em == "SEG_START_REFR" and abs(th - 0.5) < 1e-9:
                            hits, fa_c, fa_h = c0_hits, 58, 352.09
                        else:
                            hits = max(1, min(100, c0_hits + (5 if em == "OLD_REEMIT" else 0) + (3 if cv == "C1" else 0) + (2 if th == 0.1 else 0)))
                            fa_c, fa_h = 60, 350.0
                        f1 = hits // 2
                        f2 = (hits - f1) if em != "OLD_REEMIT" else (hits - f1) // 2
                        f3 = hits - f1 - f2
                        far = fa_c / fa_h
                        point_rows.append({
                            "conv": cv, "emitter": em, "mname": mname, "thr": float(th), "folds": 100,
                            "hits": hits, "sn_micro": hits / 100.0, "sn_macro": hits / 100.0 - 0.01,
                            "fa_count": fa_c, "fa_hours": fa_h, "far_per_h": far,
                            "state_time_pct": 25.0, "lead_min_mean": (None if th == 0.1 and cv == "C1" else 18.5),
                            "null_far_per_h": 0.2, "p_fold_fmt": "<=0.0002", "p_pat_fmt": "0.0012",
                        })
                        for fi in range(100):
                            per_fold_rows.append({
                                "mname": mname, "thr": float(th), "emitter": em, "conv": cv, "fold_key": f"k{fi}",
                                "hit_segstart_in_fold": int(fi < f1),
                                "hit_only_reemit_or_tail_fold": int(f1 <= fi < f1 + f2),
                                "hit_only_cross_seg_splice_fold": int(f1 + f2 <= fi < f1 + f2 + f3),
                            })
                c2_rows.append({
                    "conv": "C2", "emitter": "C2包络覆盖参照", "mname": mname, "thr": float(th), "folds": 100,
                    "hits": 79, "sn_micro": 0.79, "sn_macro": 0.78, "fa_count": 100, "fa_hours": 350.0,
                    "far_per_h": 100 / 350.0, "state_time_pct": 22.0, "lead_min_mean": 18.0,
                })
        return {"point_rows": point_rows, "c2_rows": c2_rows, "per_fold_rows": per_fold_rows, "tie_msg": "stub tie ok"}

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        main_v4 = td / "main_v4"
        abl_root = td / "abl"
        dir_map = {"baseline_16_32_64": main_v4, "narrow_8_16_32": abl_root / "w8_16_32", "wide_32_64_128": abl_root / "w32_64_128"}
        for label, exp_w, c0_h in labels_dirs:
            d = dir_map[label]
            (d / "folds").mkdir(parents=True)
            tc = dict(base_tc); tc["widths"] = list(exp_w)
            prof = {"unfused": {"params": 1000 + exp_w[0] * 100, "macs": 10**7 * exp_w[0]},
                    "fused": {"params": 900 + exp_w[0] * 90, "macs": 9 * 10**6 * exp_w[0]}}
            for sh in (0, 1):
                atomic_write_json(d / f"run_config_shard{sh}.json", {"cache_root": str(td / "cache"), "train_config": tc, "model_profile": prof})
            mc = {"hits": c0_h, "false_events_clean_interictal": 58, "false_hours_clean_interictal": 352.09,
                  "sn_fold_micro": c0_h / 100.0, "sn_patient_macro": c0_h / 100.0 - 0.01,
                  "fpr_pooled_per_h": 58 / 352.09, "fpr_patient_macro_per_h": 0.37,
                  "auc_window_oof_fold_macro": 0.91 + exp_w[0] * 0.0001, "folds_with_valid_auc": 100}
            atomic_write_json(d / "summary.json", {
                "total_folds": 100, "allow_partial": False, "patient_count": 18, "mmcd_D": 2,
                "model_profile": prof,
                "systems": {"fixed": {"mmcd_causal_mc": mc, "base_eval": dict(mc, auc_window_oof_fold_macro=0.90),
                                       "mmcd_paper_mc": dict(mc, auc_window_oof_fold_macro=0.91)}},
            })
            for fi in range(100):
                atomic_write_json(d / "folds" / f"f_{fi:03d}.json", {"train_config": tc, "model_profile": prof, "train_and_eval_seconds": 70.0 + fi * 0.1})

        rescore_p = td / "rescore.json"
        atomic_write_json(rescore_p, {"synthetic": True})

        def make_args(out_p):
            return argparse.Namespace(main_v4_dir=str(main_v4), ablation_root=str(abl_root), cache_root=str(td / "cache"),
                                      rescore_json=str(rescore_p), out=str(out_p), eval_modes="mmcd_causal_mc",
                                      thrs="0.5,0.1", n_rep=5000, seed=20261230)

        R.build_fold_contexts = fake_build
        globals()["run_one_width_core"] = fake_core
        try:
            with isolated_review_env() as rev_dir:
                out_ok = td / "out_ok"
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    zp = main_eval(make_args(out_ok))
                txt = buf.getvalue()
                assert "WIDTH 4-EMITTER EVAL DONE" in txt and "表 D" in txt and "[baseline rescore tie-out]" in txt
                assert zp.is_file() and (Path(rev_dir) / zp.name).is_file()
                with zipfile.ZipFile(zp, "r") as zf:
                    names = sorted(zf.namelist())
                    assert names == sorted(["width_training_summary.csv", "width_4emit_point_all.csv", "width_4emit_c2_ref.csv",
                                            "width_per_fold_diagnostics.csv", "width_ablation_4emit_summary.json", "README_WIDTH_ABLATION.txt"]), names
                def count_csv_rows(p):
                    with open(p, encoding="utf-8-sig", newline="") as fh:
                        return sum(1 for _ in csv.DictReader(fh))
                assert count_csv_rows(out_ok / "width_training_summary.csv") == 3
                assert count_csv_rows(out_ok / "width_4emit_point_all.csv") == 72
                assert count_csv_rows(out_ok / "width_4emit_c2_ref.csv") == 6
                assert count_csv_rows(out_ok / "width_per_fold_diagnostics.csv") == 7200

                # Negative 1: narrow train_config has extra non-width diff -> must fail before core
                tc_p = abl_root / "w8_16_32" / "run_config_shard0.json"
                saved_tc_bytes = tc_p.read_bytes()
                bad = json.loads(saved_tc_bytes.decode("utf-8")); bad["train_config"]["epochs"] = 30
                atomic_write_json(tc_p, bad)
                b0 = json.loads((abl_root / "w8_16_32" / "run_config_shard1.json").read_text(encoding="utf-8"))
                b0["train_config"]["epochs"] = 30
                atomic_write_json(abl_root / "w8_16_32" / "run_config_shard1.json", b0)
                calls_before = state["core_calls"]
                raised = False
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        main_eval(make_args(td / "out_neg1"))
                except AssertionError:
                    raised = True
                assert raised and state["core_calls"] == calls_before and not (td / "out_neg1").exists(), (
                    "neg1 guard failed", raised, state["core_calls"], calls_before)
                # restore narrow configs exactly
                for sh in (0, 1):
                    d0 = json.loads((abl_root / "w8_16_32" / f"run_config_shard{sh}.json").read_text(encoding="utf-8"))
                    d0["train_config"] = dict(base_tc); d0["train_config"]["widths"] = [8, 16, 32]
                    atomic_write_json(abl_root / "w8_16_32" / f"run_config_shard{sh}.json", d0)

                # Negative 2: cross-width times mismatch on fold 57 -> identity guard stops BEFORE any MC and before out_dir write
                state["bad_narrow_times"] = True
                out_neg2 = td / "out_neg2"
                calls_before = state["core_calls"]
                raised = False
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        main_eval(make_args(out_neg2))
                except AssertionError as e:
                    raised = "test times differ across widths" in str(e)
                assert raised and not out_neg2.exists() and state["core_calls"] == calls_before, "cross-width identity guard failed"
                state["bad_narrow_times"] = False

                # Negative 3: non-empty out_dir -> SystemExit before any core call
                out_pre = td / "out_pre"
                out_pre.mkdir()
                (out_pre / "keep.txt").write_text("x", encoding="utf-8")
                calls_before = state["core_calls"]
                raised = False
                try:
                    main_eval(make_args(out_pre))
                except SystemExit:
                    raised = True
                assert raised and state["core_calls"] == calls_before
        finally:
            R.build_fold_contexts = orig_build
            globals()["run_one_width_core"] = orig_core
    print("SELF-TEST main_eval END-TO-END (positive + 3 negative guards + zip/CSV) PASSED", flush=True)


def _self_test():
    base_tc = {"widths": [16, 32, 64], "epochs": 40, "batch_size": 128}
    assert_single_variable_tc(base_tc, dict(base_tc), [16, 32, 64], is_baseline=True)
    assert_single_variable_tc(base_tc, {"widths": [8, 16, 32], "epochs": 40, "batch_size": 128}, [8, 16, 32], is_baseline=False)
    for bad_tc, is_b in ((dict(base_tc), False),  # regression test for exact v1 bug: baseline-like diff_keys=[] on non-baseline
                         ({"widths": [16, 32], "epochs": 40, "batch_size": 128}, False),
                         ({"widths": [8, 16, 32], "epochs": 30, "batch_size": 128}, False),
                         ({"widths": [16, 32, 64], "epochs": 30, "batch_size": 128}, True)):
        raised = False
        try:
            assert_single_variable_tc(base_tc, bad_tc, bad_tc["widths"] if is_b else [8, 16, 32], is_baseline=is_b)
        except AssertionError:
            raised = True
        assert raised, ("single-variable guard failed to catch mismatch", bad_tc, is_b)

    c0r = {"hits": 39, "fa_count": 58, "sn_micro": 0.39, "sn_macro": 0.36, "far_per_h": 0.165, "fa_hours": 352.0883}
    sc0 = {"hits": 39, "false_events_clean_interictal": 58, "sn_fold_micro": 0.39, "sn_patient_macro": 0.36,
           "fpr_pooled_per_h": 0.165, "false_hours_clean_interictal": 352.0883}
    tieout_width_c0(c0r, sc0)
    bad_s = dict(sc0); bad_s["hits"] = 40
    raised = False
    try:
        tieout_width_c0(c0r, bad_s)
    except AssertionError:
        raised = True
    assert raised
    assert _fmt_lead(None) == "—" and _fmt_lead(float("nan")) == "—" and _fmt_lead(12.34) == "12.3m"

    _self_test_main_eval()

    # Real v2.core_compare call on 12 synthetic contexts via our run_one_width_core wrapper
    rng = np.random.default_rng(9)
    contexts_syn = []
    for i in range(12):
        s = 100000.0 + i * 120000.0
        tc = (np.arange(1, 6000)) * 15.0 + (s - 45000.0)
        pr = rng.uniform(0.02, 0.2, size=len(tc))
        pr[(tc > s - 1800) & (tc < s - 400)] = 0.7
        st = {"times": tc, "t_start": tc - 15.0, "step": 15.0, "win": 15.0,
              "seg": np.zeros(len(tc), dtype=np.int64), "onset": s, "end": s + 90.0,
              "pred_mc1": pr, "pred_eval": pr}
        from fix_common_20261229 import contiguous_segment_ids, subtract_intervals as si, intersect_intervals as ii, merge_intervals as mi
        st["seg"] = contiguous_segment_ids(tc, st["seg"], 15.0)
        st_iv = [(float(tc[0] - 15.0), float(tc[-1]))]
        fa_iv = si(st_iv, [(s - 14400.0, s + 90.0 + 14400.0)])
        P_old, P_lab = [(s - 1800.0, s - 300.0)], [(s - 2100.0, s - 300.0)]
        P_old_mon, P_lab_mon = ii(st_iv, P_old), ii(st_iv, P_lab)
        contexts_syn.append({
            "p": f"chb{chr(65 + i // 3)}", "k": i % 3, "key": f"chb{chr(65 + i // 3)}_k{i%3:03d}", "st": st, "s_k": s,
            "k_pred": 8, "n_pred": 10, "refractory": 1800.0, "stream_iv": st_iv, "fa_iv": fa_iv,
            "P_old": P_old, "P_lab": P_lab, "d_old": mi(P_old_mon + fa_iv), "d_lab": mi(P_lab_mon + fa_iv),
            "P_old_mon": P_old_mon, "P_lab_mon": P_lab_mon, "T_attr_mon": P_lab_mon, "d_s2a": mi(P_lab_mon + fa_iv),
            "fd_s2a": fa_iv, "d_c2": mi(P_lab_mon + fa_iv), "fd_c2": fa_iv, "fd_s2b": si(st_iv, mi([(s - 2100.0, s + 90.0)])),
        })
    mask_syn = [True] * 10 + [False] * 2
    out = run_one_width_core(contexts_syn, 2, ("mmcd_causal_mc",), (0.5, 0.1), 40, 123, None, mask_syn)
    assert len(out["point_rows"]) == 24 and len(out["c2_rows"]) == 2
    print("SELF-TEST WIDTH EVAL v2 ALL PASSED", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-v4-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "main_v4"))
    ap.add_argument("--ablation-root", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "width_ablation_20261230"))
    ap.add_argument("--cache-root", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "repnet"))
    ap.add_argument("--rescore-json", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "rescore_conventions_20261230" / "rescore_conventions_summary.json"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "width_ablation_4emit_eval_v2_20261230"))
    ap.add_argument("--eval-modes", default="mmcd_causal_mc")
    ap.add_argument("--thrs", default="0.5,0.1")
    ap.add_argument("--n-rep", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=20261230)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test()
        return
    main_eval(args)


if __name__ == "__main__":
    main()
