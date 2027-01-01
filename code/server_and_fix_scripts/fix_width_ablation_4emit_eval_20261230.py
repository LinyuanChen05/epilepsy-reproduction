#!/usr/bin/env python
"""RepNet 宽度消融后汇总与 4 种发射器同模型对打（纯 CPU 离线重评分，在训练与 postprocess 之后运行）。

NEW standalone script; never modifies formal main_v4 or any locked script.
Baseline width 16,32,64 reuses formal main_v4 read-only; narrow 8,16,32 and wide 32,64,128 read from
fresh ablation subdirectories trained by locked fix_repnet_loso_v4_20261230.py (SHA f9a9d1ca...).

Hard single-variable guards:
  - run_config_shard0/shard1 train_config equal within each width and differ from main_v4 ONLY in key 'widths'.
  - All three widths have 100 non-partial folds and identical per-fold test stream times & (onset, end) targets
    (np.array_equal on every fold's times and exact target onsets/ends -> model weights are the ONLY difference).
  - For EVERY width, SEG_START_REFR at th=0.5 scored by locked _score_point_conv ('C0') must match that width's
    own formal summary.json systems.fixed.mmcd_causal_mc C0 hits/Sn/FA/hour fields to <1e-12.
  - Baseline width also passes full v2 core_compare anchor tie-outs to locked rescore summary (C0/C1/C2/S2B obs
    AND random p/null with original random seeds).
All 4-emitter scoring, circle pre-verification and B=5000 randomization are delegated to hash-pinned verified
fix_repnet_old_vs_new_postproc_v2_20261230.core_compare (SHA 46400bb3...).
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


def assert_single_variable_tc(base_tc, tc_w, expected_widths):
    assert tc_w["widths"] == list(expected_widths), ("widths field mismatch", tc_w["widths"], expected_widths)
    diff_keys = sorted(k for k in set(base_tc.keys()) | set(tc_w.keys()) if base_tc.get(k) != tc_w.get(k))
    assert diff_keys == ["widths"], ("width ablation must differ ONLY in 'widths' train_config key", diff_keys)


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


def mean_fold_train_seconds(run_dir):
    fjs = sorted((Path(run_dir) / "folds").glob("*.json"))
    assert len(fjs) == 100, f"expect 100 fold JSONs in {run_dir}/folds, got {len(fjs)}"
    vals = []
    for f in fjs:
        d = json.loads(f.read_text(encoding="utf-8"))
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


def main_eval(args):
    t_start = time.time()
    main_v4 = Path(args.main_v4_dir).expanduser()
    abl_root = Path(args.ablation_root).expanduser()
    cache_root = Path(args.cache_root).expanduser()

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

    contexts_by_label = {}
    width_train_rows = []
    point_all_rows = []
    c2_all_rows = []
    per_fold_all = []
    base_summary_json = None

    for idx, (label, exp_w, run_dir, is_main) in enumerate(width_specs):
        assert run_dir.is_dir(), f"missing run_dir {run_dir}"
        s_path = run_dir / "summary.json"
        assert s_path.is_file(), f"missing aggregated summary.json (postprocess must complete first): {s_path}"
        s_json = json.loads(s_path.read_text(encoding="utf-8"))
        assert int(s_json["total_folds"]) == 100 and not s_json["allow_partial"] and int(s_json["patient_count"]) == 18, (
            label, "incomplete/partial summary", s_json["total_folds"], s_json["allow_partial"])

        tc_w, _cfgs = read_shard_train_configs(run_dir)
        assert_single_variable_tc(base_tc, tc_w, exp_w)
        print(f"[config guard OK] {label}: train_config differs from main_v4 ONLY in widths={exp_w}", flush=True)

        cache_from_cfg = Path(_cfgs[0]["cache_root"])
        contexts, _fp, _mp = R.build_fold_contexts(s_json, run_dir, cache_from_cfg, 100)
        assert len(contexts) == 100
        contexts_by_label[label] = contexts

        # Single-variable stream/target identity across widths checked after baseline loaded
        mc_sum = s_json["systems"]["fixed"]["mmcd_causal_mc"]
        be_sum = s_json["systems"]["fixed"]["base_eval"]
        pm_sum = s_json["systems"]["fixed"]["mmcd_paper_mc"]
        prof_u = s_json["model_profile"]["unfused"]
        prof_f = s_json["model_profile"]["fused"]
        mean_sec = mean_fold_train_seconds(run_dir)

        prev_for_core = prev_rescore if is_main else None
        res = run_one_width_core(contexts, int(s_json["mmcd_D"]), modes, thrs, args.n_rep,
                                 int(args.seed) + idx * 100000, prev_for_core, None)

        # Tie out C0 SEG_START_REFR th=0.5 for EVERY width against its own formal summary C0
        c0_row = next(r for r in res["point_rows"] if r["emitter"] == "SEG_START_REFR" and r["conv"] == "C0"
                      and r["mname"] == "mmcd_causal_mc" and abs(r["thr"] - 0.5) < 1e-9)
        tieout_width_c0(c0_row, mc_sum)
        print(f"[C0 tie-out OK] {label}: locked harness C0@0.5 = {c0_row['hits']}/100, FA={c0_row['fa_count']}, FH={c0_row['fa_hours']:.4f} matches summary.json bit-exact", flush=True)
        if is_main:
            base_summary_json = s_json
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

    # Cross-width identical stream/target check on ALL 100 folds
    cb = contexts_by_label["baseline_16_32_64"]
    assert [c["key"] for c in cb] == [c["key"] for c in contexts_by_label["narrow_8_16_32"]] == [c["key"] for c in contexts_by_label["wide_32_64_128"]]
    for wi, label in ((0, "baseline_16_32_64"), (1, "narrow_8_16_32"), (2, "wide_32_64_128")):
        cw = contexts_by_label[label]
        for i in range(100):
            assert np.array_equal(cb[i]["st"]["times"], cw[i]["st"]["times"]), (label, i, "test times differ across widths")
            assert float(cb[i]["st"]["onset"]) == float(cw[i]["st"]["onset"]) and float(cb[i]["st"]["end"]) == float(cw[i]["st"]["end"]), (label, i, "onset/end differ")
    print("[cross-width stream & target identity OK] All 100 folds have bit-identical test times and (onset,end) across 3 widths", flush=True)

    out_dir = Path(args.out).expanduser().resolve()
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"输出目录已存在且非空，拒绝覆盖：{out_dir}。请换全新 --out 路径。")
    out_dir.mkdir(parents=True, exist_ok=True)

    files = [
        write_csv_strict(out_dir / "width_training_summary.csv", width_train_rows),
        write_csv_strict(out_dir / "width_4emit_point_all.csv", point_all_rows),
        write_csv_strict(out_dir / "width_4emit_c2_ref.csv", c2_all_rows),
        write_csv_strict(out_dir / "width_per_fold_diagnostics.csv", per_fold_all),
    ]
    summary_out = {
        "n_rep": args.n_rep, "modes": modes, "thrs": thrs, "width_train_rows": width_train_rows,
        "width_4emit_point_rows": point_all_rows, "width_c2_rows": c2_all_rows,
        "elapsed_sec": time.time() - t_start, "pinned_sha256": PINNED,
    }
    pj = out_dir / "width_ablation_4emit_summary.json"
    atomic_write_json(pj, summary_out); files.append(pj)
    pr = out_dir / "README_WIDTH_ABLATION.txt"
    atomic_write_text(pr, (
        "RepNet 宽度消融 + 4 种第一级发射器对打说明（只读概率与正式汇总；训练由锁定 fix_repnet_loso_v4_20261230.py 执行）。\n"
        "- 单变量硬断言：narrow/wide 与 main_v4 的 train_config 仅 widths 不同；三个宽度 100 折测试窗 times 与 (onset,end) 逐折完全相同。\n"
        "- 基线 16,32,64 只读复用正式 main_v4，并与 rescore_conventions_summary.json 做了 C0/C1/C2/S2B 观测及随机检验（原种子）硬对账；三个宽度的 C0@0.5 段首结果也均与各自 summary.json 硬对账一致。\n"
        "- 4 发射器对打直接调用 v2 已验证 core_compare：C0（[-30m,-5m]）、C1（[-35m,-5m]）、S2B（非豁免全域）点口径 + C2 包络覆盖口径；命中三分解①/②/③定义同 v2 README。\n"
        "- 统计纪律：th=0.5 为预注册固定阈值主结果；th=0.1 为阈值扫描对照点（旧版主阈值即 0.1）。不同宽度在同一阈值/发射器下的对比为同测试目标单变量对照；从扫描点挑最优工作点仍属事后比较，须连同随机 p、FA 与亮灯占比阅读。\n"
    )); files.append(pr)
    zp = out_dir / "width_ablation_4emit_review.zip"
    make_zip(zp, files)
    dst = publish_review(zp)

    # Pretty stdout summaries using v2 print_table
    wt_rows = []
    for r in width_train_rows:
        wt_rows.append([
            r["width_label"], r["widths"],
            f"{r['params_fused']:,}", f"{r['macs_fused']/1e6:.2f}M",
            f"{r['auc_causal_mc']:.4f}", f"{r['auc_base_eval']:.4f}", f"{r['auc_paper_mc']:.4f}",
            f"{100*r['formal_c0_sn_micro']:.2f}% / {100*r['formal_c0_sn_macro']:.2f}%",
            f"{r['formal_c0_fpr_pooled']:.4f}",
            f"{r['mean_fold_train_eval_sec']:.0f}s",
        ])
    V2.print_table("表 A · 三宽度参数量/算力、窗口 AUC 与正式 C0@0.5 主结果对照（同一 100 fold 测试流硬对账）",
                   ["宽度组", "widths", "融合参数", "融合MACs", "AUC(因果MMCD)", "AUC(base)", "AUC(块MMCD)", "C0 Sn微/宏@0.5", "C0 FPRpool", "折均训练秒"], wt_rows)

    em_short = {"OLD_REEMIT": "1旧滑窗重发", "SEG_ISO_REEMIT": "2段隔离滑窗重发", "SEG_START_REFR": "3段首+30min抑制", "SEG_START_NOREFR": "4段首无抑制"}
    for label in ("baseline_16_32_64", "narrow_8_16_32", "wide_32_64_128"):
        rows_c1 = []
        for th in (0.5, 0.1):
            if th not in thrs:
                continue
            for em in V2.EMITTERS:
                r = next(x for x in point_all_rows if x["width_label"] == label and x["mname"] == "mmcd_causal_mc"
                         and x["conv"] == "C1" and abs(x["thr"] - th) < 1e-9 and x["emitter"] == em)
                pf_sub = [x for x in per_fold_all if x["width_label"] == label and x["mname"] == "mmcd_causal_mc"
                          and x["conv"] == "C1" and abs(x["thr"] - th) < 1e-9 and x["emitter"] == em]
                f1 = sum(int(x["hit_segstart_in_fold"]) for x in pf_sub)
                f2 = sum(int(x["hit_only_reemit_or_tail_fold"]) for x in pf_sub)
                f3 = sum(int(x["hit_only_cross_seg_splice_fold"]) for x in pf_sub)
                assert f1 + f2 + f3 == r["hits"]
                rows_c1.append([
                    f"{th:.2f}", em_short[em], f"{r['hits']}/{r['folds']} ({100*r['sn_micro']:.2f}%)",
                    f"{f1}/{f2}/{f3}", f"{r['far_per_h']:.4f}（随{float(r['null_far_per_h']):.3f}）",
                    f"{r['p_fold_fmt']}/{r['p_pat_fmt']}", f"{r['lead_min_mean']:.1f}m",
                ])
        V2.print_table(f"表 B · {label} · C1 点口径（[-35m,-5m]，严格因果 MMCD，全 100 折）4 发射器对打",
                       ["th", "发射器", "Sn微(命中)", "三分解①/②/③", "干净FA/h(随机)", "随机p(fold/pat)", "命中提前"], rows_c1)

        rows_c2 = []
        for th in (0.5, 0.1):
            if th not in thrs:
                continue
            rc = next(x for x in c2_all_rows if x["width_label"] == label and abs(x["thr"] - th) < 1e-9)
            rs = next(x for x in point_all_rows if x["width_label"] == label and x["mname"] == "mmcd_causal_mc"
                      and x["conv"] == "S2B" and abs(x["thr"] - th) < 1e-9 and x["emitter"] == "SEG_START_NOREFR")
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


def _self_test():
    base_tc = {"widths": [16, 32, 64], "epochs": 40, "batch_size": 128}
    assert_single_variable_tc(base_tc, {"widths": [8, 16, 32], "epochs": 40, "batch_size": 128}, [8, 16, 32])
    for bad_tc in ({"widths": [16, 32], "epochs": 40, "batch_size": 128},
                   {"widths": [8, 16, 32], "epochs": 30, "batch_size": 128}):
        raised = False
        try:
            assert_single_variable_tc(base_tc, bad_tc, [8, 16, 32])
        except AssertionError:
            raised = True
        assert raised, "single-variable guard failed to catch mismatch"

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
    # Note v2 core_compare prints/works with arbitrary n82 since passed explicitly
    out = run_one_width_core(contexts_syn, 2, ("mmcd_causal_mc",), (0.5, 0.1), 40, 123, None, mask_syn)
    assert len(out["point_rows"]) == 24 and len(out["c2_rows"]) == 2
    print("SELF-TEST WIDTH EVAL PASSED", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main-v4-dir", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "main_v4"))
    ap.add_argument("--ablation-root", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "width_ablation_20261230"))
    ap.add_argument("--cache-root", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "repnet"))
    ap.add_argument("--rescore-json", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "rescore_conventions_20261230" / "rescore_conventions_summary.json"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "width_ablation_4emit_eval_20261230"))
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
