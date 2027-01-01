import csv
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
SRC = HERE / "server_returns" / "det_overlap_4emit_v2_20261231" / "extracted"
OUT_DIR = HERE / "fig3_2_redraw_20261231"
assert not OUT_DIR.exists(), f"{OUT_DIR} already exists, refusing overwrite"
OUT_DIR.mkdir(parents=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 10.5
plt.rcParams["axes.titlesize"] = 11.5
plt.rcParams["axes.labelsize"] = 11

C_BLUE = "#2b6cb0"
C_ORANGE = "#dd6b20"
C_GREEN = "#2f855a"
C_RED = "#c53030"
C_PURPLE = "#6b46c1"


def read_csv(name):
    with open(SRC / name, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


r45 = read_csv("overlap_vs_strict_fixed45.csv")
assert len(r45) == 45
b_rows = [r for r in r45 if r.get("is_baseline_ref_params") in ("1", "True", "true")]
assert len(b_rows) == 1 and int(b_rows[0]["ci"]) == 2
b = b_rows[0]
assert abs(100 * float(b["strict_sn_micro"]) - 56.12244898) < 1e-5
assert abs(float(b["strict_far_pooled"]) - 8.73318616) < 1e-6
assert abs(100 * float(b["sn_fold_micro"]) - 98.97959184) < 1e-5
assert abs(float(b["far_pooled"]) - 8.64610610) < 1e-6

oof = read_csv("overlap_oof_summary.csv")
assert len(oof) == 4 and [float(r["target_far"]) for r in oof] == [0.5, 1.0, 2.0, 4.0]
oof_pts = [(float(r["far_pooled"]), 100 * float(r["sn_fold_micro"]), float(r["target_far"])) for r in oof]
expected_oof = [(1.6283, 70.41), (1.8706, 81.63), (2.0752, 86.73), (2.1749, 88.78)]
for (fx, sy, _), (ex, ey) in zip(oof_pts, expected_oof):
    assert abs(fx - ex) < 5e-5 and abs(sy - ey) < 5e-3, ((fx, sy), (ex, ey))

col_map = [
    ("argmax_ictal", C_BLUE, "argmax_ictal（argmax 落在 4–6 类，3 组不应期）"),
    ("max_ictal_prob", C_ORANGE, "max_ictal_prob（最大 ictal 概率 ≥ θ，21 组）"),
    ("sum_ictal_prob", C_GREEN, "sum_ictal_prob（ictal 概率和 ≥ θ，21 组）"),
]

fig, axes = plt.subplots(2, 2, figsize=(14.2, 11.4), sharex="col", sharey=True, layout="constrained")

configs = [
    (axes[0][0], "strict_far_pooled", "strict_sn_micro", "(a) 严格起点判据：45 组固定参数全览", (0, 136)),
    (axes[0][1], "far_pooled", "sn_fold_micro", "(b) 允许重叠豁免判据：同一批 45 组参数全览", (0, 136)),
    (axes[1][0], "strict_far_pooled", "strict_sn_micro", "(c) 严格起点判据：FAR ≤ 15 /h 局部放大", (0, 15)),
    (axes[1][1], "far_pooled", "sn_fold_micro", "(d) 允许重叠豁免判据：FAR ≤ 15 /h 放大与 OOF", (0, 15)),
]

zoom_n = {}
for idx, (ax, fk, sk, title, xlim) in enumerate(configs):
    is_zoom = idx >= 2
    if not is_zoom:
        ax.axvspan(0, 15, color="#edf2f7", alpha=0.9, zorder=0)
        ax.axvline(15, color="#a0aec0", linestyle="--", linewidth=1.2, zorder=1)
        ax.text(16.5, 12, "下排放大区域\n（FAR ≤ 15 /h）", fontsize=9.5, color="#4a5568", va="bottom")

    n_here = 0
    for dec, col, _lab in col_map:
        pts = [(float(r[fk]), 100.0 * float(r[sk])) for r in r45 if r["decision"] == dec]
        if is_zoom:
            pts_all = pts
            pts = [p for p in pts if p[0] <= 15.0]
        n_here += len(pts)
        if pts:
            xs, ys = zip(*pts)
            ax.scatter(xs, ys, s=52 if is_zoom else 38, color=col, alpha=0.85,
                       edgecolors="white", linewidths=0.6, zorder=4)

    bx = float(b[fk])
    by = 100.0 * float(b[sk])
    assert 0 < bx <= 15
    ax.scatter([bx], [by], marker="*", s=300 if is_zoom else 240, color=C_RED,
               edgecolors="white", linewidths=0.7, zorder=8)
    zoom_n[(fk, sk)] = n_here

    ax.set_title(title, fontweight="bold", pad=9)
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(alpha=0.25, zorder=0)

axes[0][0].set_ylabel("检出灵敏度 Sn 微（%）")
axes[1][0].set_ylabel("检出灵敏度 Sn 微（%）")
axes[1][0].set_xlabel("每小时假报警事件数 FAR pooled（/h）")
axes[1][1].set_xlabel("每小时假报警事件数 FAR pooled（/h）")

assert zoom_n[("strict_far_pooled", "strict_sn_micro")] == 21
assert zoom_n[("far_pooled", "sn_fold_micro")] == 21

# Star annotations on zoom panels (empty bands verified from coordinates)
axes[1][0].annotate("固定基线\n(8.73 /h, 56.12%)", xy=(8.7332, 56.1224), xytext=(6.6, 40.0),
                    fontsize=9.5, color=C_RED, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2), zorder=10)
axes[1][1].annotate("固定基线\n(8.65 /h, 98.98%)", xy=(8.6461, 98.9796), xytext=(10.6, 90.0),
                    fontsize=9.5, color=C_RED, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2), zorder=10)
# Note: (10.6, 90.0) region check: OV zoom has (10.02,94.9) above and (10.68 strict not in OV) -> (10.6, 87) safe below 94.9? Put at y=84 below points at 81.63?
# Use safer spot in empty y 35..48 band:
axes[1][1].texts[-1].set_visible(False)
axes[1][1].annotate("固定基线\n(8.65 /h, 98.98%)", xy=(8.6461, 98.9796), xytext=(9.8, 38.0),
                    fontsize=9.5, color=C_RED, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2,
                                    connectionstyle="arc3,rad=0.18"), zorder=10)

# 4 OOF budget points on panel (d) with leader labels into empty y 12..48 band
axes[1][1].scatter([p[0] for p in oof_pts], [p[1] for p in oof_pts], marker="D", s=95,
                   color=C_PURPLE, edgecolors="black", linewidths=1.0, zorder=11)
oof_text_pos = [(0.9, 47.0), (4.3, 46.0), (4.3, 24.0), (0.9, 23.0)]
# Custom clean non-crossing placement: sort labels left->right according to x positions
# Points x: 1.628 (y70.4), 1.871 (y81.6), 2.075 (y86.7), 2.175 (y88.8)
# Place texts at x = 3.6, 5.8, 8.2, 10.6 all at staggered y in [18..44]? Arrows from x~2 to x~10 cross star arrow?
# Keep all 4 labels compact on LEFT/BELOW without crossing: place at x = 2.6, 4.6, 6.6, 8.6 with y = 30, 20, 30, 20 (staggered)
axes[1][1].texts[-1].set_visible(False)
# Hide star annotation in (d) temporarily and put OOF labels first; instead place OOF labels cleanly at x=[3.0,5.2,7.4,9.6], y=[36,24,36,24], star arrow short on right at y=89? Star has neighbors (7.94,100),(9.4,100),(10.59,100) above, (8.15,81.63) below-left.
# Simplest clean placement: 4 OOF labels in two columns at left-bottom (x=1.2 and x=5.2, y=42 and y=26), star label at bottom-right (x=11.8, y=40)
axes[1][1].annotations.clear() if hasattr(axes[1][1], "annotations") else None

ax_d = axes[1][1]
# Remove all annotations added so far on ax_d cleanly via fresh redraw of panel (d)
ax_d.clear()
ax_d.axvspan(0, 15, color="#ffffff", alpha=0.0, zorder=0)
n_d = 0
for dec, col, _lab in col_map:
    pts = [(float(r["far_pooled"]), 100.0 * float(r["sn_fold_micro"])) for r in r45 if r["decision"] == dec and float(r["far_pooled"]) <= 15.0]
    xs, ys = zip(*pts)
    ax_d.scatter(xs, ys, s=52, color=col, alpha=0.85, edgecolors="white", linewidths=0.6, zorder=4)
ax_d.scatter([float(b["far_pooled"])], [100.0 * float(b["sn_fold_micro"])], marker="*", s=300,
             color=C_RED, edgecolors="white", linewidths=0.7, zorder=8)
ax_d.scatter([p[0] for p in oof_pts], [p[1] for p in oof_pts], marker="D", s=95,
             color=C_PURPLE, edgecolors="black", linewidths=1.0, zorder=11)

# OOF leader labels into clean band y in [16, 44] (all data points in (d) have y >= 56.12)
oof_label_pos = [(3.4, 45.0), (7.0, 45.0), (3.4, 29.0), (7.0, 29.0)]
for (fx, sy, bud), (tx, ty) in zip(oof_pts, oof_label_pos):
    ax_d.annotate(f"预算 {bud:g} /h\n({sy:.2f}%, {fx:.2f} /h)", xy=(fx, sy), xytext=(tx, ty),
                  fontsize=9.0, color=C_PURPLE, fontweight="bold", ha="left", va="center",
                  arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.2, shrinkA=2, shrinkB=4),
                  zorder=12)
# Star label at far right-bottom clean area (x ~ 11.4, y ~ 36), pointing to (8.65, 98.98) with curved arrow? Long arrow crosses OOF arrows!
# Instead put star label right above star in gap between 81.63 and 94.9? Star y=98.98 near top (max y 105); annotate to the right at (11.3, 89.0)? Neighbors (10.59,100),(13.12,100) far from (11.3,89) -> empty!
ax_d.annotate("固定基线\n(8.65 /h, 98.98%)", xy=(8.6461, 98.9796), xytext=(10.6, 84.5),
              fontsize=9.5, color=C_RED, fontweight="bold", ha="left",
              arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.2, connectionstyle="arc3,rad=-0.2"),
              zorder=12)
ax_d.set_title("(d) 允许重叠豁免判据：FAR ≤ 15 /h 放大与 OOF", fontweight="bold", pad=9)
ax_d.set_xlim(0, 15)
ax_d.set_ylim(0, 105)
ax_d.set_yticks([0, 20, 40, 60, 80, 100])
ax_d.grid(alpha=0.25, zorder=0)
ax_d.set_xlabel("每小时假报警事件数 FAR pooled（/h）")

legend_handles = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, markersize=8.5, label="argmax_ictal（argmax 属 4–6 类；3 组不应期）"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ORANGE, markersize=8.5, label="max_ictal_prob（最大 ictal 概率 ≥ θ；21 组）"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GREEN, markersize=8.5, label="sum_ictal_prob（ictal 概率和 ≥ θ；21 组）"),
    Line2D([0], [0], marker="*", color="w", markerfacecolor=C_RED, markersize=14, label="固定基线参数（argmax_ictal，refr = 30 s，ci=2）"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor=C_PURPLE, markeredgecolor="black", markersize=8, label="无偏 OOF 四档 FAR 预算工作点（仅画于 d）"),
]
fig.legend(handles=legend_handles, loc="outside lower center", ncol=3, frameon=False, fontsize=9.8)

out_png = OUT_DIR / "fig3_2_new.png"
fig.savefig(out_png, bbox_inches="tight", facecolor="white", dpi=200)
plt.close(fig)
assert out_png.is_file() and out_png.stat().st_size > 50000
print("SAVED", out_png, out_png.stat().st_size, "sha256=", hashlib.sha256(out_png.read_bytes()).hexdigest())
