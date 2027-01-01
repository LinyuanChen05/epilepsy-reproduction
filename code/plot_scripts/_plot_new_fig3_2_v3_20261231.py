import csv
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
SRC = HERE / "server_returns" / "det_overlap_4emit_v2_20261231" / "extracted"
OUT_DIR = HERE / "fig3_2_redraw_v3_20261231"
assert not OUT_DIR.exists(), f"{OUT_DIR} already exists"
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
b = [r for r in r45 if r.get("is_baseline_ref_params") in ("1", "True", "true")][0]
assert int(b["ci"]) == 2

oof = read_csv("overlap_oof_summary.csv")
assert len(oof) == 4 and [float(r["target_far"]) for r in oof] == [0.5, 1.0, 2.0, 4.0]
oof_pts = [(float(r["far_pooled"]), 100.0 * float(r["sn_fold_micro"]), float(r["target_far"])) for r in oof]
for (fx, sy, _), (ex, ey) in zip(oof_pts, [(1.6283, 70.41), (1.8706, 81.63), (2.0752, 86.73), (2.1749, 88.78)]):
    assert abs(fx - ex) < 5e-5 and abs(sy - ey) < 5e-3

col_map = [
    ("argmax_ictal", C_BLUE),
    ("max_ictal_prob", C_ORANGE),
    ("sum_ictal_prob", C_GREEN),
]

# Use independent x axes (NO sharex) so zoom panels never shrink overview panels
fig, axes = plt.subplots(2, 2, figsize=(14.4, 11.8))
fig.subplots_adjust(left=0.065, right=0.985, top=0.96, bottom=0.125, hspace=0.25, wspace=0.14)

panel_specs = [
    (axes[0][0], "strict_far_pooled", "strict_sn_micro", "(a) 严格起点判据：45 组固定参数全览", (0.0, 136.0)),
    (axes[0][1], "far_pooled", "sn_fold_micro", "(b) 允许重叠豁免判据：同一批 45 组参数全览", (0.0, 136.0)),
    (axes[1][0], "strict_far_pooled", "strict_sn_micro", "(c) 严格起点判据：FAR ≤ 15 /h 局部放大", (0.0, 15.0)),
    (axes[1][1], "far_pooled", "sn_fold_micro", "(d) 允许重叠豁免判据：FAR ≤ 15 /h 放大与 OOF", (0.0, 15.0)),
]

for idx, (ax, fk, sk, title, xlim) in enumerate(panel_specs):
    is_zoom = idx >= 2
    if not is_zoom:
        ax.axvspan(0, 15, color="#edf2f7", alpha=0.95, zorder=0)
        ax.axvline(15, color="#a0aec0", linestyle="--", linewidth=1.2, zorder=1)
        if fk == "strict_far_pooled":
            ax.text(7.5, 98.5, "下排放大区域\nFAR ≤ 15 /h", fontsize=9.5, color="#4a5568", ha="center", va="top")
        else:
            ax.text(7.5, 16.0, "下排放大区域\nFAR ≤ 15 /h", fontsize=9.5, color="#4a5568", ha="center", va="bottom")

    n_drawn = 0
    for dec, col in col_map:
        pts = [(float(r[fk]), 100.0 * float(r[sk])) for r in r45 if r["decision"] == dec]
        if is_zoom:
            pts = [p for p in pts if p[0] <= 15.0]
        n_drawn += len(pts)
        xs, ys = zip(*pts)
        ax.scatter(xs, ys, s=52 if is_zoom else 36, color=col, alpha=0.85,
                   edgecolors="white", linewidths=0.6, zorder=4)

    ax.scatter([float(b[fk])], [100.0 * float(b[sk])], marker="*", s=300 if is_zoom else 250,
               color=C_RED, edgecolors="white", linewidths=0.7, zorder=8)
    if is_zoom:
        assert n_drawn == 21

    ax.set_title(title, fontweight="bold", pad=9)
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 105)
    ax.set_xticks([0, 20, 40, 60, 80, 100, 120] if not is_zoom else [0, 2.5, 5, 7.5, 10, 12.5, 15])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(alpha=0.25, zorder=0)

axes[0][0].set_ylabel("检出灵敏度 Sn 微（%）")
axes[1][0].set_ylabel("检出灵敏度 Sn 微（%）")
for ax in (axes[1][0], axes[1][1]):
    ax.set_xlabel("每小时假报警事件数 FAR pooled（/h）")

# Geometry helpers in axes-fraction coordinates (x range=15, y range=105 for zoom panels)
XR, YR = 15.0, 105.0


def seg_dist(p, a, b):
    # p, a, b in axes-fraction units
    ax_, ay_ = a
    bx_, by_ = b
    px_, py_ = p
    dx, dy = bx_ - ax_, by_ - ay_
    L2 = dx * dx + dy * dy
    if L2 < 1e-12:
        return ((px_ - ax_) ** 2 + (py_ - ay_) ** 2) ** 0.5
    t = max(0.0, min(1.0, ((px_ - ax_) * dx + (py_ - ay_) * dy) / L2))
    return ((px_ - (ax_ + t * dx)) ** 2 + (py_ - (ay_ + t * dy)) ** 2) ** 0.5


def seg_cross(a, b, c, d):
    def ccw(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return ccw(a, b, c) * ccw(a, b, d) < 0 and ccw(c, d, a) * ccw(c, d, b) < 0


def label_clear_of_dots(tx, ty, w_u, h_u, dots_u):
    # label box with left-bottom corner at (tx, ty) in data units
    for (dx, dy) in dots_u:
        if (tx - 0.35) <= dx <= (tx + w_u + 0.35) and (ty - 1.2) <= dy <= (ty + h_u + 1.2):
            return False
    return True


placed_segments = []  # in fraction units, for avoiding arrow-arrow crossing


def add_verified_label(ax, target, label_text, candidate_pos, w_u, h_u, dots_u, color, min_clear=0.022):
    ax_u = [(x / XR, y / YR) for (x, y) in dots_u]
    tx_target_u = (target[0] / XR, target[1] / YR)
    for (tx, ty) in candidate_pos:
        # arrow endpoint from text center-ish towards target
        sx, sy = tx + w_u * 0.5, ty + h_u * 0.5
        # shorten segment slightly from text box edge
        mx = (tx + 0.5 * w_u) / XR
        my = (ty + 0.5 * h_u) / YR
        p_txt = (mx, my)
        p_tgt = tx_target_u
        # check label box does not overlap other dots
        if not label_clear_of_dots(tx, ty, w_u, h_u, dots_u):
            continue
        # check segment does not pass near any dot except target (and not too near target circle)
        ok = True
        p_start = (p_txt[0] + 0.22 * (p_tgt[0] - p_txt[0]), p_txt[1] + 0.22 * (p_tgt[1] - p_txt[1]))
        for dp, orig in zip(ax_u, dots_u):
            if ((orig[0] - target[0]) / XR) ** 2 + ((orig[1] - target[1]) / YR) ** 2 < 1e-5:
                continue
            if seg_dist(dp, p_start, p_tgt) < min_clear:
                ok = False
                break
        if not ok:
            continue
        # also check segment does not cross text box (label should point from edge, not through box center over text — approximate fine)
        for prev in placed_segments:
            if seg_cross(p_start, p_tgt, prev[0], prev[1]):
                ok = False
                break
            # avoid running almost parallel/overlapping on same origin: ensure min separation between midpoints
        if not ok:
            continue
        placed_segments.append((p_txt, p_tgt))
        ax.annotate(label_text, xy=target, xytext=(tx, ty), fontsize=9.0, color=color,
                    fontweight="bold", ha="left", va="bottom",
                    arrowprops=dict(arrowstyle="->", color=color, lw=1.2, shrinkA=3, shrinkB=5),
                    zorder=12)
        return (tx, ty)
    raise RuntimeError(f"no non-crossing position found for label {label_text!r}")


# Panel (c) star label (panel index axes[1][0])
ax_c = axes[1][0]
dots_c = [(float(r["strict_far_pooled"]), 100.0 * float(r["strict_sn_micro"])) for r in r45 if float(r["strict_far_pooled"]) <= 15.0]
add_verified_label(ax_c, (float(b["strict_far_pooled"]), 100.0 * float(b["strict_sn_micro"])), "固定基线\n(8.73 /h, 56.12%)",
                   [(6.2, 40.0), (4.5, 42.0), (8.8, 42.0), (10.5, 38.0), (3.0, 39.0), (6.0, 32.0)],
                   w_u=4.0, h_u=11.0, dots_u=dots_c, color=C_RED)

# Panel (d): draw OOF diamonds then place 4 OOF labels (ordered to fan cleanly) + star label
ax_d = axes[1][1]
ax_d.scatter([p[0] for p in oof_pts], [p[1] for p in oof_pts], marker="D", s=85,
             color=C_PURPLE, edgecolors="black", linewidths=0.9, zorder=11)
dots_d_base = [(float(r["far_pooled"]), 100.0 * float(r["sn_fold_micro"])) for r in r45 if float(r["far_pooled"]) <= 15.0]
oof_all_dots = dots_d_base + [(p[0], p[1]) for p in oof_pts]

# Order OOF labels bottom-to-top point to prevent crossing: 0.5 (70.41), 1.0 (81.63), 2.0 (86.73), 4.0 (88.78)
# Candidate positions arranged fan-wise (bottom-left -> bottom -> bottom-right -> far-right) so non-crossing solution exists
cands_per_oof = [
    [(0.4, 36.0), (0.3, 30.0), (1.2, 38.0), (0.4, 24.0)],   # 0.5
    [(3.6, 20.0), (4.2, 22.0), (3.4, 26.0), (5.0, 18.0)],   # 1.0
    [(6.8, 26.0), (7.4, 30.0), (6.4, 20.0), (7.6, 18.0)],   # 2.0
    [(9.6, 38.0), (10.2, 42.0), (9.8, 32.0), (10.4, 46.0)], # 4.0
]
oof_label_positions = []
for idx_o in (0, 1, 2, 3):  # place 0.5, 1.0, 2.0, 4.0 sequentially (fan order)
    fx, sy, bud = oof_pts[idx_o]
    tx, ty = add_verified_label(ax_d, (fx, sy), f"预算 {bud:g} /h\n({sy:.2f}%, {fx:.2f} /h)",
                                cands_per_oof[idx_o], w_u=4.6, h_u=11.0, dots_u=oof_all_dots, color=C_PURPLE, min_clear=0.020)
    oof_label_positions.append((tx, ty))

# Star label on (d): place last in clear area avoiding previous arrows
star_cands_d = [(10.6, 86.5), (11.0, 89.0), (10.4, 78.0), (11.2, 90.0), (9.6, 88.0)]
add_verified_label(ax_d, (float(b["far_pooled"]), 100.0 * float(b["sn_fold_micro"])), "固定基线\n(8.65 /h, 98.98%)",
                   star_cands_d, w_u=4.2, h_u=11.0, dots_u=oof_all_dots, color=C_RED, min_clear=0.018)

legend_handles = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, markersize=8.5, label="argmax_ictal（argmax 属 4–6 类；3 组不应期）"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ORANGE, markersize=8.5, label="max_ictal_prob（最大 ictal 概率 ≥ θ；21 组）"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GREEN, markersize=8.5, label="sum_ictal_prob（ictal 概率和 ≥ θ；21 组）"),
    Line2D([0], [0], marker="*", color="w", markerfacecolor=C_RED, markersize=14, label="固定基线参数（argmax_ictal，refr = 30 s，ci=2）"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor=C_PURPLE, markeredgecolor="black", markersize=8, label="无偏 OOF 四档 FAR 预算工作点（画于 d）"),
]
fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=3, frameon=False, fontsize=9.8)

out_png = OUT_DIR / "fig3_2_new.png"
fig.savefig(out_png, bbox_inches="tight", facecolor="white", dpi=200)
plt.close(fig)
assert out_png.is_file() and out_png.stat().st_size > 50000
print("OOF label positions chosen:", oof_label_positions)
print("SAVED", out_png, out_png.stat().st_size, "sha256=", hashlib.sha256(out_png.read_bytes()).hexdigest())
