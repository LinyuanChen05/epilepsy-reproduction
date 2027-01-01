#!/usr/bin/env python
"""Generate all v2 report figures (PNG, Chinese font) from verified JSON/CSV data only.

Never modifies source data or reports. Writes PNGs + manifest into _v2_figures/.
--allow-pending permits building all non-new-zip figures before the new overlap zip is downloaded.
"""
import argparse
import csv
import json
import math
import zipfile
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
SR = HERE / "server_returns"
OUT_DIR = HERE / "_v2_figures"
OUT_DIR.mkdir(exist_ok=True)

VD = json.loads((HERE / "_v2_verified_data.json").read_text(encoding="utf-8"))
E1 = HERE / "early_json_csv_extracted"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 11.5
plt.rcParams["axes.labelsize"] = 10.5
plt.rcParams["legend.fontsize"] = 9
plt.rcParams["figure.dpi"] = 160
plt.rcParams["savefig.dpi"] = 180

C_BLUE = "#2b6cb0"
C_LBLUE = "#63b3ed"
C_ORANGE = "#dd6b20"
C_GREEN = "#2f855a"
C_GRAY = "#718096"
C_LGRAY = "#cbd5e0"
C_RED = "#c53030"
C_PURPLE = "#805ad5"


def read_csv(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def save_fig(fig, fname, title_cn, caption_cn, source):
    path = OUT_DIR / fname
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    assert path.is_file() and path.stat().st_size > 15000, (fname, path.stat().st_size if path.exists() else 0)
    return {"file": fname, "path": str(path), "title_cn": title_cn, "caption_cn": caption_cn, "source": source}


def main():
    allow_pending = "--allow-pending" in __import__("sys").argv
    manifest = {}

    # ---------------- Fig 1: Protocol timeline & evaluation window schematic ----------------
    fig, ax = plt.subplots(figsize=(12.5, 6.0), layout="constrained")
    ax.set_xlim(-45, 12)
    ax.set_ylim(-0.2, 4.4)
    ax.set_yticks([])
    ax.axvline(0, color="black", linestyle="--", linewidth=1.4, zorder=1)
    ax.text(0.4, 4.2, "发作起点 onset（t=0）", fontsize=10, fontweight="bold")

    y1 = 3.4
    ax.barh(y1, 30, left=-35, height=0.46, color=C_GREEN, alpha=0.88)
    ax.barh(y1, 5, left=-5, height=0.46, color=C_ORANGE, alpha=0.88)
    ax.barh(y1, 12, left=0, height=0.46, color="#e53e3e", alpha=0.85)
    ax.text(-41.5, y1, "RepNet\n正标签设定", va="center", ha="right", fontweight="bold")
    ax.text(-20, y1, "preictal 正标签 [-35m, -5m]\n（划分1与划分2 标签区间相同）", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
    ax.text(-2.5, y1, "SPH\n5m", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax.text(5, y1, "ictal\n发作期", ha="center", va="center", color="white", fontsize=8.5)
    ax.text(-40, y1 - 0.38, "SIH 监督盲区：Rep 为 [s−4h, s−35m)（SIH=4h），不标正也不标负", fontsize=8.8, color="#4a5568")

    y2 = 2.25
    ax.barh(y2, 30, left=-35, height=0.46, color="#edf2f7", edgecolor=C_GRAY, hatch="//")
    ax.barh(y2, 5, left=-5, height=0.46, color=C_GREEN, alpha=0.88)
    ax.barh(y2, 12, left=0, height=0.46, color="#e53e3e", alpha=0.85)
    ax.text(-41.5, y2, "PDNet\n正标签设定", va="center", ha="right", fontweight="bold")
    ax.text(-20, y2, "其余 preictal 不标正（不参与 focal 正项）", ha="center", va="center", color="#2d3748", fontsize=9)
    ax.text(-2.5, y2, "正标签\n5m", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax.text(5, y2, "CSL\n4/5/6类", ha="center", va="center", color="white", fontsize=8.5)
    ax.text(-40, y2 - 0.38, "PDNet SIH 边界 ±2h（7200s）：远离 SIH 才标明确间期类；pre/post 各 5min 分 3 类", fontsize=8.8, color="#4a5568")

    y3 = 0.9
    ax.barh(y3, 25, left=-30, height=0.32, color=C_LBLUE, alpha=0.95)
    ax.barh(y3 + 0.42, 5, left=-35, height=0.20, color=C_RED, alpha=0.9)
    ax.text(-41.5, y3 + 0.2, "Rep 评估窗\n起点差异", va="center", ha="right", fontweight="bold")
    ax.text(-17.5, y3, "C0 目标窗 [-30m, -5m]（宽度25min）", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
    ax.text(-28.8, y3 + 0.52, "C1/C2 多出的前段 [-35m, -30m]（5min）", ha="left", va="center", fontsize=9.2, color=C_RED, fontweight="bold")

    ax.set_title("图1  两种窗口划分：标签区间、SPH 与评估目标窗位置对照示意", pad=12, fontweight="bold")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_xlabel("距发作起点 onset 的时间（分钟）  （事件合并规则：划分1 为文件内<30min，划分2 为全局<15min(Rep)/<30min(PD)）", fontsize=10)
    manifest["fig01"] = save_fig(
        fig, "fig01_protocol_timeline.png", "图 1 两种窗口划分的标签区间与评估窗口位置示意图",
        "图 1 两种窗口划分标签区间与评估窗口位置对照。RepNet 两边正标签均为 [onset−35min, onset−5min]，C0 后处理评估窗从 −30min 起算而 C1/C2 与标签起点 −35min 对齐；PDNet 两边均只把最后 5min 标为正标签。事件合并规则：划分1 为同一 EDF 文件内 <30min 合并（Rep 93 fold / PD 101 fold），划分2 为全局绝对时间合并（Rep 全局<15min 得 100 fold，PD 全局<30min 得 98 fold）。",
        "协议参数（源码标签常量核对）",
    )

    # ---------------- Fig 2: PD per-patient Sn comparison ----------------
    pd_pd = VD["plot_data"]
    pats20 = sorted(pd_pd["pd1_pp_det_event_sn"].keys())
    x = np.arange(len(pats20))
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.8), sharex=True, layout="constrained")
    w = 0.38
    ax1 = axes[0]
    ax1.bar(x - w / 2, [100 * pd_pd["pd1_pp_det_event_sn"][p] for p in pats20], w, color=C_LBLUE, label="划分1 检测事件Sn（重叠豁免，总体97.03%）")
    ax1.bar(x + w / 2, [100 * pd_pd["pd2_pp_det_sn"][p] for p in pats20], w, color=C_ORANGE, label="划分2 Detector Sn（严格起点，总体56.12%）")
    ax1.set_ylabel("检测 Sn (%)")
    ax1.set_ylim(0, 108)
    ax1.set_title("(a) 检测支逐病人 Sn：判据口径与协议差异影响", fontweight="bold", pad=32)
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, fontsize=9)
    ax1.grid(axis="y", alpha=0.25)

    ax2 = axes[1]
    ax2.bar(x - w / 2, [100 * pd_pd["pd1_pp_pred_sn"][p] for p in pats20], w, color=C_LBLUE, label="划分1 预测Sn（固定0.5，α=0.9，总体29.70%）")
    ax2.bar(x + w / 2, [100 * pd_pd["pd2_pp_pred_sn"][p] for p in pats20], w, color=C_GREEN, label="划分2 预测Sn（固定0.5，类平衡α，总体83.67%）")
    ax2.set_ylabel("预测 Sn (%)")
    ax2.set_ylim(0, 108)
    ax2.set_title("(b) 预测支逐病人 Sn（固定阈值 0.5 对比）", fontweight="bold", pad=32)
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, frameon=False, fontsize=9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(pats20, rotation=45, ha="right", fontsize=9)
    ax2.grid(axis="y", alpha=0.25)
    fig.suptitle("图2  PDNet 两种窗口划分逐病人检测结果与预测结果对照（两套完整协议对比）", fontweight="bold")
    manifest["fig02"] = save_fig(
        fig, "fig02_pd_per_patient_compare.png", "图 2 PDNet 两种窗口划分逐病人 Sn 对照",
        "图 2 PDNet 逐病人检测与预测 Sn 对比（20 人全列）。检测差异主要受事件判据（重叠豁免 vs 严格起点）影响；预测 Sn 提升同时伴随 FAR 升高与标签/α 设定差异，跨协议对比不作为单变量因果结论。",
        "pdnet_detection_far.json / patient JSON / 正式 per_patient_summary.csv",
    )

    # ---------------- Fig 3 (requires new overlap zip extracted CSV) ----------------
    ov_csv_candidates = list((HERE / "server_returns").rglob("overlap_vs_strict_fixed45.csv"))
    fig3_done = False
    if ov_csv_candidates:
        ov_rows = read_csv(ov_csv_candidates[0])
        assert len(ov_rows) == 45, len(ov_rows)
        b_rows = [r for r in ov_rows if str(r.get("is_baseline_ref_params", "0")) in ("1", "True", "true")]
        assert len(b_rows) == 1
        b_row = b_rows[0]
        fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.8), sharex=True, sharey=True, layout="constrained")
        col_map = {"argmax_ictal": C_BLUE, "max_ictal_prob": C_ORANGE, "sum_ictal_prob": C_GREEN}
        for ax, far_k, sn_k, ttl in ((axes[0], "strict_far_pooled", "strict_sn_micro", "(a) 严格起点判据（Path A 45 组）"),
                                     (axes[1], "far_pooled", "sn_fold_micro", "(b) 允许重叠豁免判据（本次重扫描 45 组）")):
            for dec, col in col_map.items():
                pts = [(float(r[far_k]), 100 * float(r[sn_k])) for r in ov_rows if r["decision"] == dec]
                if pts:
                    xs_, ys_ = zip(*pts)
                    ax.scatter(xs_, ys_, s=42, color=col, alpha=0.82, label=dec, edgecolors="white", linewidths=0.5)
            ax.scatter([float(b_row[far_k])], [100 * float(b_row[sn_k])],
                       marker="*", s=220, color=C_RED, zorder=6, label="基线参数点(ci=2)")
            ax.set_xlabel("FAR pooled (/h)")
            ax.set_title(ttl, fontweight="bold")
            ax.grid(alpha=0.25)
        axes[0].set_ylabel("Sn 微 (%)")
        axes[0].set_xlim(left=0)
        axes[0].set_ylim(0, 103)
        axes[1].legend(loc="lower right", fontsize=8.5, framealpha=0.95)
        fig.suptitle("图3  同一批 98 fold 检测概率在严格起点判据与允许重叠豁免判据下的 45 组工作点分布", fontweight="bold")
        manifest["fig03"] = save_fig(
            fig, "fig03_pd_overlap_vs_strict.png", "图 3 检测支严格起点与允许重叠豁免 45 组 Sn–FAR 分布对照",
            "图 3 同一批窗口划分2 检测概率在两种判据下的 45 组 Sn–FAR 工作点分布（左右子图同坐标尺度）。红星为正式基线参数（argmax_ictal/refr30s）。精确命中数、FA、延迟与 B=5000 双尺度随机 p 见本节全量 45 行对照表。",
            str(ov_csv_candidates[0]),
        )
        fig3_done = True
    else:
        if not allow_pending:
            raise SystemExit("缺少 overlap_vs_strict_fixed45.csv（新 zip 尚未下载解压），若仅画本地图请加 --allow-pending")
        print("[PENDING] fig03 skipped until new overlap zip CSV is present.")

    # ---------------- Fig 4: Rep five conventions obs vs random expected ----------------
    convs = ["C0", "C1", "C2", "S2A", "S2B"]
    tbl_c = VD["tables"]["t_rep_convs"]["rows"]
    fig = plt.figure(figsize=(13.2, 5.9), layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 3.1], wspace=0.10)
    axL = fig.add_subplot(gs[0])
    axR = fig.add_subplot(gs[1], sharey=axL)
    pd1 = VD["plot_data"]
    xL = np.arange(2)
    snL = [100 * pd1["rep_orig_th01"]["sn"], 100 * pd1["rep_strict_sn"]]
    assert abs(snL[0] - 89.24731182795699) < 1e-6 and abs(snL[1] - 89.24731182795699) < 1e-6
    axL.bar(xL, snL, width=0.52, color=[C_LGRAY, C_GRAY], hatch="//", edgecolor="#4a5568")
    for xi, v in zip(xL, snL):
        axL.text(xi, v + 1.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axL.set_xticks(xL)
    axL.set_xticklabels(["划分1 原协议\nmmcd th=0.1\n(83/93)", "划分1 strict_v2\nth=0.1\n(83/93)"], fontsize=8.8)
    axL.set_ylabel("Sn (%)")
    axL.set_ylim(0, 108)
    axL.set_title("(a) 窗口划分1 观测值\n（th=0.1，未重算随机检验）", fontsize=9.8, fontweight="bold")
    axL.grid(axis="y", alpha=0.25)

    pos = 0.0
    tick_pos, tick_lab = [], []
    for ci, conv in enumerate(convs):
        r_f = tbl_c[ci * 2]
        r_o = tbl_c[ci * 2 + 1]
        sn_f = float(r_f[3].rstrip("%"))
        sn_o = float(r_o[3].rstrip("%"))
        ne_f = float(r_f[8].split("/")[0])
        ne_o = float(r_o[8].split("/")[0])
        axR.bar(pos - 0.19, sn_f, width=0.34, color=C_BLUE, label="固定阈值0.5 Sn" if ci == 0 else None)
        axR.bar(pos + 0.19, sn_o, width=0.34, color=C_LBLUE, label="OOF 阈值 Sn" if ci == 0 else None)
        axR.scatter([pos - 0.19, pos + 0.19], [ne_f, ne_o], marker="D", s=38, color=C_RED, zorder=6, label="随机平移期望 Sn（fold尺度）" if ci == 0 else None)
        axR.text(pos - 0.19, sn_f + 1.2, f"{sn_f:.0f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
        axR.text(pos + 0.19, sn_o + 1.2, f"{sn_o:.0f}", ha="center", va="bottom", fontsize=8.8, color=C_BLUE)
        tick_pos.append(pos)
        tick_lab.append(f"{conv}")
        pos += 1.0
    axR.set_xticks(tick_pos)
    axR.set_xticklabels(tick_lab, fontsize=10.5, fontweight="bold")
    axR.set_xlim(-0.65, pos - 0.35)
    axR.set_title("(b) 窗口划分2 五种事件口径：观测 Sn 与循环平移随机期望 Sn", fontsize=10.2, fontweight="bold")
    axR.grid(axis="y", alpha=0.25)
    axR.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=3, frameon=False, fontsize=9)
    fig.suptitle("图4  RepNet 两种窗口划分与五种事件口径的 Sn 及随机期望对照", fontweight="bold")
    manifest["fig04"] = save_fig(
        fig, "fig04_rep_conventions_random.png", "图 4 RepNet 两种窗口划分与五种事件口径 Sn 及随机期望对照",
        "图 4 RepNet 观测 Sn 与循环平移随机期望 Sn 对照。左栏为窗口划分1（93 fold，th=0.1）观测值（原协议与 strict_v2 Sn 均为 83/93=89.25%，但 FPR 分别为 0.0353/h 与 1.1543/h）；右栏为窗口划分2（100 fold）五口径固定0.5与OOF结果，红色菱形为该口径自身的随机平移期望 Sn（右栏各口径随机 p≤0.0002；C0 OOF 使用 v4OOF 阈值）。两侧分母与阈值不同，不作同分母直接比较。",
        "repnet_final_threshold01.json / strict threshold json / rescore_conventions_summary.json",
    )

    # ---------------- Fig 5: Rep 4 emitters C1 (obs vs random & FA/h) ----------------
    ppc = read_csv(next(SR.glob("postproc_old_vs_new_v2_20261230/extracted/point_postproc_compare.csv")))
    em_order = ["OLD_REEMIT", "SEG_ISO_REEMIT", "SEG_START_REFR", "SEG_START_NOREFR"]
    em_short = ["1旧滑窗\n重发", "2段隔离\n重发", "3段首+\n30min抑制", "4段首\n无抑制"]
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 7.8), sharex="col", layout="constrained")
    for col_i, th in enumerate(("0.5", "0.1")):
        sel = {r["emitter"]: r for r in ppc if r["conv"] == "C1" and r["mname"] == "mmcd_causal_mc" and r["thr"] == th}
        assert len(sel) == 4
        x = np.arange(4)
        ax_t = axes[0][col_i]
        ax_b = axes[1][col_i]
        sn_obs = [float(sel[e]["sn_micro"]) for e in em_order]  # check sn_micro is ratio or percent!
        # verify magnitude: earlier CSV printed sn_micro e.g. 0.74? normalize safely:
        sn_obs = [v * 100.0 if v <= 1.5 else v for v in sn_obs]
        null_sn = []
        for e in em_order:
            nv = float(sel[e]["null_hits_fold"])  # expected hit count out of 100 folds -> percent = nv
            null_sn.append(nv)
        fa_obs = [float(sel[e]["far_per_h"]) for e in em_order]
        w = 0.36
        ax_t.bar(x - w / 2, sn_obs, w, color=C_BLUE, label="观测 Sn微")
        ax_t.bar(x + w / 2, null_sn, w, color=C_ORANGE, label="随机平移期望 Sn微")
        for xi, v in zip(x, sn_obs):
            ax_t.text(xi - w / 2, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5)
        for xi, v in zip(x, null_sn):
            ax_t.text(xi + w / 2, v + 1, f"{v:.1f}", ha="center", va="bottom", fontsize=8, color="#9c4221")
        ax_t.set_ylim(0, 100)
        ax_t.set_ylabel("C1 Sn微 (%)")
        ax_t.set_title(f"(th={th}) C1 观测命中 vs 随机期望（随机 p 全≤0.0002）", fontweight="bold")
        ax_t.grid(axis="y", alpha=0.25)
        ax_b.bar(x, fa_obs, width=0.5, color=C_GREEN, alpha=0.85)
        for xi, v in zip(x, fa_obs):
            ax_b.text(xi, v + 0.008, f"{v:.4f}", ha="center", va="bottom", fontsize=8.5)
        ax_b.set_ylim(0, max(fa_obs) * 1.22)
        ax_b.set_ylabel("干净间期 FA/h")
        ax_b.set_xticks(x)
        ax_b.set_xticklabels(em_short, fontsize=9)
        ax_b.grid(axis="y", alpha=0.25)
    axes[0][0].legend(loc="upper left", fontsize=8.5)
    fig.suptitle("图5  RepNet 窗口划分2 基线模型在 C1 口径下 4 种第一级发射器对打", fontweight="bold")
    manifest["fig05"] = save_fig(
        fig, "fig05_rep_4emitters.png", "图 5 RepNet 窗口划分2 在 C1 口径下 4 发射器观测、随机期望与误报对照",
        "图 5 C1 口径下 4 发射器在阈值 0.5（预注册）与 0.1（事后对照）下的表现：上排为观测 Sn 微与随机期望 Sn 微，下排为干净间期 FA/h（分母 352.09 h）。重发与发射间隔规则对表观 Sn 的影响远大于阈值微调；跨段拼接（1号对2号）命中净增 0 折而干净 FA/h 从 0.1562 升至 0.2556/h。",
        "point_postproc_compare.csv",
    )

    # ---------------- Fig 6: Width ablation ----------------
    wt = read_csv(next(SR.glob("width_ablation_v2_20261230/extracted/width_training_summary.csv")))
    w_order = ["narrow_8_16_32", "baseline_16_32_64", "wide_32_64_128"]
    wt_map = {r["width_label"]: r for r in wt}
    labels_w = ["窄 8,16,32", "基线 16,32,64", "宽 32,64,128"]
    fused_p = [float(wt_map[k]["params_fused"]) / 1000.0 for k in w_order]
    auc_c = [float(wt_map[k]["auc_causal_mc"]) for k in w_order]
    auc_b = [float(wt_map[k]["auc_base_eval"]) for k in w_order]
    c2_hits = []
    for k in w_order:
        c2j = read_csv(next(SR.glob("width_ablation_v2_20261230/extracted/width_4emit_c2_ref.csv")))
        rr = next(r for r in c2j if r["width_label"] == k and r["conv"] == "C2" and r["thr"] == "0.5")
        c2_hits.append(float(rr["hits"]))
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 5.0), layout="constrained")
    x = np.arange(3)
    axes[0].bar(x, fused_p, width=0.5, color=[C_GREEN, C_BLUE, C_ORANGE], alpha=0.88)
    for xi, v in zip(x, fused_p):
        axes[0].text(xi, v + 10, f"{v:.2f}K" if v < 100 else f"{v:.1f}K", ha="center", fontsize=9.5, fontweight="bold")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels_w, fontsize=9)
    axes[0].set_ylabel("融合后参数量（千个）")
    axes[0].set_ylim(0, max(fused_p) * 1.2)
    axes[0].set_title("(a) 融合后参数量规模", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)

    w_ = 0.34
    axes[1].bar(x - w_ / 2, auc_c, w_, color=C_BLUE, label="AUC 因果MMCD")
    axes[1].bar(x + w_ / 2, auc_b, w_, color=C_LBLUE, label="AUC base(未平滑)")
    for xi, v1, v2 in zip(x, auc_c, auc_b):
        axes[1].text(xi - w_ / 2, v1 + 0.012, f"{v1:.4f}", ha="center", fontsize=8, fontweight="bold")
        axes[1].text(xi + w_ / 2, v2 + 0.012, f"{v2:.4f}", ha="center", fontsize=8)
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels_w, fontsize=9)
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("窗口 AUC")
    axes[1].set_title("(b) 划分2 窗口 AUC（三者高度接近）", fontweight="bold")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=8.5)
    axes[1].grid(axis="y", alpha=0.25)

    # C2@0.5 & C1 SEG_START_REFR@0.5 hits
    wpt = read_csv(next(SR.glob("width_ablation_v2_20261230/extracted/width_4emit_point_all.csv")))
    c1_sr = [float(next(r for r in wpt if r["width_label"] == k and r["conv"] == "C1" and r["thr"] == "0.5" and r["emitter"] == "SEG_START_REFR")["hits"]) for k in w_order]
    axes[2].bar(x - w_ / 2, c2_hits, w_, color=C_GREEN, label="C2@0.5 覆盖命中(/100)")
    axes[2].bar(x + w_ / 2, c1_sr, w_, color=C_PURPLE, label="C1 段首抑制@0.5 命中(/100)")
    for xi, v in zip(x, c2_hits):
        axes[2].text(xi - w_ / 2, v + 1, f"{int(v)}", ha="center", fontsize=9, fontweight="bold")
    for xi, v in zip(x, c1_sr):
        axes[2].text(xi + w_ / 2, v + 1, f"{int(v)}", ha="center", fontsize=9, color=C_PURPLE)
    axes[2].set_xticks(x); axes[2].set_xticklabels(labels_w, fontsize=9)
    axes[2].set_ylim(0, 95)
    axes[2].set_ylabel("命中折数（/100）")
    axes[2].set_title("(c) 覆盖命中一致；配对 McNemar 不显著", fontweight="bold")
    axes[2].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=1, frameon=False, fontsize=8.5)
    axes[2].grid(axis="y", alpha=0.25)
    fig.suptitle("图6  网络宽度单变量消融：参数量、窗口 AUC 与事件命中对照（窗口划分2，100 fold）", fontweight="bold")
    manifest["fig06"] = save_fig(
        fig, "fig06_width_ablation.png", "图 6 RepNet 网络宽度单变量消融结果图",
        "图 6 宽度消融对照：窄 8,16,32 融合参数仅为基线约四分之一（44,490 对 174,226），窗口 AUC 与 C2 覆盖命中与基线相当（C2 三组均 79/100），配对 McNemar 检验均未达 0.05 显著；加宽到 32,64,128 参数增约 4 倍但无收益。",
        "width_training_summary.csv / width_4emit_point_all.csv / width_4emit_c2_ref.csv",
    )

    # ---------------- Fig 7: Hetero threshold sweep Sn_pre vs random expected ----------------
    pts_s = read_csv(next(SR.glob("hetero_stage1_thr_scan_20261230/extracted/point_strategy_sweep.csv")))
    ths = [0.5, 0.4, 0.3, 0.2, 0.1]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.1), layout="constrained")
    g_cols = {15.0: C_GREEN, 30.0: C_BLUE, 60.0: C_ORANGE}
    for ax, rmode, ttl in ((axes[0], "mmcd_causal_mc", "(a) 因果 MMCD：Sn_pre 观测（实线）vs 随机期望（虚线）"),
                           (axes[1], "base_eval", "(b) 未聚合 base_eval：Sn_pre 观测（实线）vs 随机期望（虚线）")):
        for g, col in g_cols.items():
            xs, ys_o, ys_r = [], [], []
            sig_x, sig_y = [], []
            for th in ths:
                r = next(r for r in pts_s if r["method"] == "Strategy_B" and r["rmode"] == rmode
                         and abs(float(r["thr_r"]) - th) < 1e-9 and abs(float(r["gate_min"]) - g) < 1e-6)
                sn_v = float(r["sn_pre_micro"])
                sn_p = sn_v * 100.0 if sn_v <= 1.5 else sn_v
                nrv = float(r["null_pre_sn"])
                nr_p = nrv * 100.0 if nrv <= 1.5 else nrv
                xs.append(th); ys_o.append(sn_p); ys_r.append(nr_p)
                dsig = str(r.get("pre_double_sig", "")).strip().lower() in ("1", "true", "yes")
                if dsig:
                    sig_x.append(th); sig_y.append(sn_p)
            ax.plot(xs, ys_o, "-o", color=col, linewidth=2, markersize=5, label=f"G={int(g)}min 观测")
            ax.plot(xs, ys_r, "--^", color=col, linewidth=1.4, markersize=4, alpha=0.75, label=f"G={int(g)}min 随机期望")
            if sig_x:
                ax.scatter(sig_x, sig_y, s=140, facecolors="none", edgecolors="#1a202c", linewidths=1.6, zorder=8)
        ax.set_xlabel("第一级阈值 th1（从左到右递减）")
        ax.set_xticks(ths)
        ax.invert_xaxis()
        ax.set_ylabel("Sn_pre (%)")
        ax.set_ylim(20, 75)
        ax.set_title(ttl, fontsize=10, fontweight="bold")
        ax.grid(alpha=0.25)
    axes[0].legend(loc="lower left", fontsize=7.6, ncol=2, framealpha=0.98)
    axes[1].legend(loc="lower left", fontsize=7.6, ncol=2, framealpha=0.98)

    ax3 = axes[2]
    for g, col in g_cols.items():
        xs = ths
        ys = []
        for th in ths:
            r = next(r for r in pts_s if r["method"] == "Strategy_B" and r["rmode"] == "mmcd_causal_mc"
                     and abs(float(r["thr_r"]) - th) < 1e-9 and abs(float(r["gate_min"]) - g) < 1e-6)
            ys.append(float(r["gate_duty_pct"]))
        ax3.plot(xs, ys, "-s", color=col, linewidth=2, label=f"G={int(g)}min（因果MMCD）")
    ax3.set_xticks(ths)
    ax3.invert_xaxis()
    ax3.set_xlabel("第一级阈值 th1")
    ax3.set_ylabel("门控占空比 (%)")
    ax3.set_title("(c) 门控开启占空比随 th1 与 G 的变化", fontsize=10, fontweight="bold")
    ax3.grid(alpha=0.25)
    ax3.set_ylim(20, 65)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, frameon=False, fontsize=8.5)
    fig.suptitle("图7  异构策略 B（PD 确认后通知）第一级阈值与门控时长扫描（事件点口径，75 对零泄漏目标）", fontweight="bold")
    manifest["fig07"] = save_fig(
        fig, "fig07_hetero_thr_sweep.png", "图 7 异构策略 B 第一级阈值扫描中观测 Sn_pre 与随机期望对照",
        "图 7 降低第一级阈值会同时抬高观测 Sn_pre 与随机平移期望 Sn_pre。图中黑圈空心圆标出 pre_double_sig=True（pair 与 patient 两尺度循环平移随机 p 均 <0.05）的格点：因果 MMCD 在 G=15/30 min 的 th1=0.1–0.3 处双显著集中，而宽门控 G=60 min 或 base_eval 部分点因随机期望同步抬升失去双显著。th1=0.5 为预注册固定阈值，其余为事后扫描点（全部 75 对分母，误报域 224.02 h）。",
        "point_strategy_sweep.csv (Strategy_B 全 30 行读取)",
    )

    # ---------------- Fig 8: System-level two-stage comparison (clean 2x2 grid, no twin axes) ----------------
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.2), layout="constrained")
    pn2 = VD["tables"]["t_pd_native_div2"]["rows"]
    f4 = [r for r in pn2 if r[0] == "固定阈值0.5"]
    labels_s = ["纯预测", "纯检测常开", "Fig5门控\n(允许ictal触发)", "仅pre-onset\n门控"]
    x = np.arange(4)
    sn_macro_v = [float(r[3].rstrip("%")) for r in f4]
    far_macro_v = [float(r[5]) for r in f4]
    psum = json.loads((HERE / "extracted_batch2_pdnet" / "summary.json").read_text(encoding="utf-8"))["systems"]["fixed"]
    act_v = [
        0.0, 100.0,
        100.0 * float(psum["two_stage_paper_fig5_ictal_tolerant"]["detector_active_fraction_patient_macro"]),
        100.0 * float(psum["two_stage_preictal_only"]["detector_active_fraction_patient_macro"]),
    ]
    for ax, vals, col, ttl, ylab, ylim in (
        (axes[0][0], sn_macro_v, C_BLUE, "(a) 划分2 PD 原生各系统 Sn 病人宏", "Sn 病人宏 (%)", 100),
        (axes[0][1], far_macro_v, C_ORANGE, "(b) 划分2 PD 原生各系统 FAR 病人宏", "FAR 病人宏 (/h)", 14.0),
        (axes[1][0], act_v, C_GREEN, "(c) 划分2 PD 原生各系统检测开启比例", "检测开启比例 (%)", 115),
    ):
        ax.bar(x, vals, width=0.5, color=col, alpha=0.88)
        for xi, v in zip(x, vals):
            txt = f"{v:.2f}%" if ylab.endswith("(%)") else f"{v:.2f}"
            ax.text(xi, v + ylim * 0.02, txt, ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(x); ax.set_xticklabels(labels_s, fontsize=9)
        ax.set_ylim(0, ylim)
        ax.set_ylabel(ylab)
        ax.set_title(ttl, fontweight="bold")
        ax.grid(axis="y", alpha=0.25)

    cc = sorted(VD["plot_data"]["conf_strict_curve"], key=lambda z: z[0])
    cx = [z[0] for z in cc]
    cs = [100 * z[1] for z in cc]
    cd = [100 * z[2] for z in cc]
    ax2 = axes[1][1]
    ax2.plot(cx, cs, "-o", color=C_BLUE, linewidth=2.2, markersize=7, label="Two-stage Sn (%)")
    for idx_p, (xi, s_v, d_v) in enumerate(zip(cx, cs, cd)):
        if idx_p == 0:
            off, ha = (10, 10), "left"
        elif idx_p == len(cx) - 1:
            off, ha = (-10, 10), "right"
        else:
            off, ha = (0, 12), "center"
        ax2.annotate(f"Sn {s_v:.2f}%\n开启 {d_v:.2f}%", (xi, s_v), xytext=off, textcoords="offset points",
                     ha=ha, fontsize=8.5, fontweight="bold", color="#1a365d")
    ax2.set_xlabel("置信度门控阈值 c（划分1 strict_v2，84 fold）")
    ax2.set_ylabel("Two-stage Sn (%)")
    ax2.set_ylim(62, 94)
    ax2.set_xticks(cx)
    ax2.grid(alpha=0.25)
    ax2.set_title("(d) 划分1 置信度 c 扫描（点旁同时标注检测开启占比）", fontweight="bold")

    fig.suptitle("图8  “预测+检测”系统门控权衡：窗口划分2 PD 原生门控与窗口划分1 置信度门控对照", fontweight="bold")
    manifest["fig08"] = save_fig(
        fig, "fig08_twostage_systems.png", "图 8 两种窗口划分下“预测+检测”门控权衡图",
        "图 8 (a)(b) 窗口划分2 PD 原生门控在固定阈值 0.5 下的 Sn 宏、FAR 宏与检测开启比例：仅 pre-onset 门控把开启比例压到约 5.84%、FAR 大幅压低，但 Sn 同步下降。(c) 窗口划分1 严格异构置信度门控 c 从 0.15 升至 0.40 时 detector_fraction 与 two-stage Sn 单调权衡（早期 84 fold 观测值）。",
        "PD 正式 summary.json + two_stage_confidence_strict_c*.json",
    )

    # ---------------- Fig 9: Training history curves from early JSON ----------------
    # Pick two representative folds from strict_v2: one smallest best_epoch, one largest best_epoch among chb03/chb10 (exclude degenerate if needed, just label truthfully)
    cand = []
    for pj in sorted((E1 / "repnet_patient_runs_strict_v2").glob("patient_chb*.json")):
        dj = json.loads(pj.read_text(encoding="utf-8"))
        for f in dj["folds"]:
            h = f.get("history") or []
            if len(h) >= 5:
                cand.append((int(f.get("best_epoch", len(h))), dj["patient"], int(f["heldout"]), h, bool(f.get("strict_interictal")), bool(f.get("causal_mmcd"))))
    cand.sort(key=lambda z: z[0])
    picks = [cand[len(cand) // 10], cand[len(cand) // 2]] if len(cand) >= 10 else [cand[0], cand[-1]]
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), layout="constrained")
    for ax, (be, pat, kf, hist, strict_f, causal_f) in zip(axes, picks):
        ep = [int(h["epoch"]) for h in hist]
        tl = [float(h["train_loss"]) for h in hist]
        vl = [float(h["val_loss"]) for h in hist]
        ax.plot(ep, tl, "-", color=C_BLUE, linewidth=1.8, label="train_loss")
        ax.plot(ep, vl, "-", color=C_ORANGE, linewidth=1.8, label="val_loss")
        ax.axvline(be, color=C_GRAY, linestyle="--", linewidth=1.2, label=f"best_epoch={be}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(f"{pat} held-out fold {kf}（strict_interictal={strict_f}, causal={causal_f}）", fontsize=9.5, fontweight="bold")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", fontsize=8.5)
    fig.suptitle("图9  窗口划分1（strict_v2）代表折训练损失曲线（训练收敛过程展示，非测试指标选模依据）", fontweight="bold")
    manifest["fig09"] = save_fig(
        fig, "fig09_train_curves.png", "图 9 早期 strict_v2 代表折训练与验证损失收敛曲线",
        "图 9 窗口划分1（strict_v2）两个代表折的 40 epoch 训练/验证损失曲线（虚线为记录的最佳 epoch）。该图仅用于展示优化收敛过程，测试集指标以正文全量 LOSO 表为准。",
        "repnet_patient_runs_strict_v2/patient_chb*.json history",
    )

    mp = OUT_DIR / "_v2_figures_manifest.json"
    mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"FIGURES GENERATED: {len(manifest)} figures -> {OUT_DIR}")
    for k, v in manifest.items():
        print(f"  {k}: {v['file']} ({Path(v['path']).stat().st_size} bytes)")
    if not fig3_done and not allow_pending:
        raise SystemExit("fig03 missing")


if __name__ == "__main__":
    main()
