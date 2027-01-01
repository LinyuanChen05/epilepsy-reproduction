import csv
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
SRC = HERE / "server_returns" / "det_overlap_4emit_v2_20261231" / "extracted"
OUT_DIR = HERE / "fig3_2_redraw_measured_v3_20261231"
assert not OUT_DIR.exists(), f"{OUT_DIR} exists"
OUT_DIR.mkdir(parents=True)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 9.5
plt.rcParams["axes.titlesize"] = 10.5
plt.rcParams["axes.labelsize"] = 9.8
plt.rcParams["xtick.labelsize"] = 8.8
plt.rcParams["ytick.labelsize"] = 8.8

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
oof = read_csv("overlap_oof_summary.csv")
oof_pts = [(float(r["far_pooled"]), 100.0 * float(r["sn_fold_micro"]), float(r["target_far"])) for r in oof]

col_map = [("argmax_ictal", C_BLUE), ("max_ictal_prob", C_ORANGE), ("sum_ictal_prob", C_GREEN)]

# Width 9.4 in -> scaled to 439.5 pt (6.10 in) gives factor 0.649 -> 9.5pt text ~ 6.2 pt on paper
fig, axes = plt.subplots(2, 2, figsize=(9.4, 8.8), layout="constrained")

panel_specs = [
    (axes[0][0], "strict_far_pooled", "strict_sn_micro", "(a) 严格起点：45 组参数全览", (0.0, 136.0)),
    (axes[0][1], "far_pooled", "sn_fold_micro", "(b) 允许重叠豁免：45 组参数全览", (0.0, 136.0)),
    (axes[1][0], "strict_far_pooled", "strict_sn_micro", "(c) 严格起点：FAR ≤ 15 /h 放大", (0.0, 15.0)),
    (axes[1][1], "far_pooled", "sn_fold_micro", "(d) 允许重叠豁免：FAR ≤ 15 /h 与 OOF", (0.0, 15.0)),
]

for idx, (ax, fk, sk, title, xlim) in enumerate(panel_specs):
    is_zoom = idx >= 2
    if not is_zoom:
        ax.axvspan(0, 15, color="#edf2f7", alpha=0.95, zorder=0)
        ax.axvline(15, color="#a0aec0", linestyle="--", linewidth=1.0, zorder=1)
        ax.text(7.5, 109.5, "下排放大区\nFAR ≤ 15 /h", fontsize=8.0, color="#4a5568", ha="center", va="center")

    for dec, col in col_map:
        pts = [(float(r[fk]), 100.0 * float(r[sk])) for r in r45 if r["decision"] == dec]
        if is_zoom:
            pts = [p for p in pts if p[0] <= 15.0]
        xs, ys = zip(*pts)
        ax.scatter(xs, ys, s=36 if is_zoom else 24, color=col, alpha=0.85,
                   edgecolors="white", linewidths=0.5, zorder=4)

    ax.scatter([float(b[fk])], [100.0 * float(b[sk])], marker="*", s=200 if is_zoom else 170,
               color=C_RED, edgecolors="white", linewidths=0.6, zorder=8)

    ax.set_title(title, fontweight="bold", pad=7)
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 119)
    ax.set_xticks([0, 30, 60, 90, 120] if not is_zoom else [0, 3, 6, 9, 12, 15])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(alpha=0.25, zorder=0)

axes[0][0].set_ylabel("Sn 微（%）")
axes[1][0].set_ylabel("Sn 微（%）")
axes[1][0].set_xlabel("FAR pooled（/h）")
axes[1][1].set_xlabel("FAR pooled（/h）")

legend_handles = [
    Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, markersize=7, label="argmax_ictal（3 组不应期）"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=C_ORANGE, markersize=7, label="max_ictal_prob（21 组 θ×不应期）"),
    Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GREEN, markersize=7, label="sum_ictal_prob（21 组 θ×不应期）"),
    Line2D([0], [0], marker="*", color="w", markerfacecolor=C_RED, markersize=11, label="固定基线（argmax_ictal, r=30 s, ci=2）"),
    Line2D([0], [0], marker="D", color="w", markerfacecolor=C_PURPLE, markeredgecolor="black", markersize=6.5, label="无偏 OOF 四档预算（画于 d）"),
]
fig.legend(handles=legend_handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8.4)

# Draw canvas once so text extent measurement is exact
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

XR, YR = 15.0, 119.0


def text_size_in_data(ax, text, fontsize):
    t = ax.text(0, 0, text, fontsize=fontsize, fontweight="bold", ha="left", va="bottom", alpha=0.0, zorder=-100)
    fig.canvas.draw()
    bb = t.get_window_extent(renderer)
    inv = ax.transData.inverted()
    (x0, y0) = inv.transform((bb.x0, bb.y0))
    (x1, y1) = inv.transform((bb.x1, bb.y1))
    t.remove()
    return (x1 - x0), (y1 - y0)


def ray_box_exit(tx, ty, w, h, target):
    cx, cy = tx + w / 2.0, ty + h / 2.0
    dx, dy = target[0] - cx, target[1] - cy
    ts = []
    if abs(dx) > 1e-9:
        for bx in (tx, tx + w):
            tt = (bx - cx) / dx
            if tt > 0 and ty - 1e-6 <= cy + tt * dy <= ty + h + 1e-6:
                ts.append(tt)
    if abs(dy) > 1e-9:
        for by in (ty, ty + h):
            tt = (by - cy) / dy
            if tt > 0 and tx - 1e-6 <= cx + tt * dx <= tx + w + 1e-6:
                ts.append(tt)
    tm = min(ts)
    return (cx + tm * dx, cy + tm * dy)


def seg_dist(p, a, b):
    dx, dy = b[0] - a[0], b[1] - a[1]
    L2 = dx * dx + dy * dy
    if L2 < 1e-12:
        return ((p[0] - a[0]) ** 2 + (p[1] - a[1]) ** 2) ** 0.5
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / L2))
    return ((p[0] - (a[0] + t * dx)) ** 2 + (p[1] - (a[1] + t * dy)) ** 2) ** 0.5


def seg_cross(a, b, c, d):
    def ccw(p, q, r):
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return ccw(a, b, c) * ccw(a, b, d) < 0 and ccw(c, d, a) * ccw(c, d, b) < 0


def boxes_overlap(t1, t2, w, h, m=0.4):
    return not (t1[0] + w + m <= t2[0] or t2[0] + w + m <= t1[0] or t1[1] + h + 0.8 <= t2[1] or t2[1] + h + 0.8 <= t1[1])


def cand_ok(pos, target, w, h, dots, mc=0.019):
    tx, ty = pos
    for (dx, dy) in dots:
        if (tx - 0.35) <= dx <= (tx + w + 0.35) and (ty - 1.4) <= dy <= (ty + h + 1.4):
            return None
    ex, ey = ray_box_exit(tx, ty, w, h, target)
    a_u = (ex / XR, ey / YR)
    b_u = (target[0] / XR, target[1] / YR)
    for (dx, dy) in dots:
        if ((dx - target[0]) / XR) ** 2 + ((dy - target[1]) / YR) ** 2 < 0.0025 ** 2:
            continue
        if seg_dist((dx / XR, dy / YR), a_u, b_u) < mc:
            return None
    return (a_u, b_u)


FS_ANN = 8.2

# Panel (c) star: measure exact text box and find non-overlapping spot
ax_c = axes[1][0]
dots_c = [(float(r["strict_far_pooled"]), 100.0 * float(r["strict_sn_micro"])) for r in r45 if float(r["strict_far_pooled"]) <= 15.0]
txt_c = "固定基线\n(8.73 /h, 56.12%)"
w_c, h_c = text_size_in_data(ax_c, txt_c, FS_ANN)
target_c = (float(b["strict_far_pooled"]), 100.0 * float(b["strict_sn_micro"]))
best_c = None
best_cost_c = 1e18
for i in range(45):
    for j in range(25):
        tx, ty = round(0.4 + 0.3 * i, 3), round(15.0 + 1.6 * j, 3)
        if tx + w_c > 13.8 or ty + h_c > 52:
            continue
        v = cand_ok((tx, ty), target_c, w_c, h_c, dots_c)
        if v is None:
            continue
        cost = (tx - 5.4) ** 2 + (ty - 36.0) ** 2
        if cost < best_cost_c:
            best_cost_c = cost
            best_c = (tx, ty)
assert best_c is not None
ax_c.annotate(txt_c, xy=target_c, xytext=best_c, fontsize=FS_ANN, color=C_RED, fontweight="bold",
              ha="left", va="bottom", arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1, shrinkA=3, shrinkB=4), zorder=12)

# Panel (d): joint backtracking for 4 OOF labels with exact measured boxes
ax_d = axes[1][1]
ax_d.scatter([p[0] for p in oof_pts], [p[1] for p in oof_pts], marker="D", s=52,
             color=C_PURPLE, edgecolors="black", linewidths=0.8, zorder=11)
dots_d = [(float(r["far_pooled"]), 100.0 * float(r["sn_fold_micro"])) for r in r45 if float(r["far_pooled"]) <= 15.0]
all_dots_d = dots_d + [(p[0], p[1]) for p in oof_pts]

oof_strs = [f"预算 {bud:g} /h\n({sy:.2f}%, {fx:.2f} /h)" for (fx, sy, bud) in oof_pts]
oof_sizes = [text_size_in_data(ax_d, s, FS_ANN) for s in oof_strs]
star_d_str = "固定基线\n(8.65 /h, 98.98%)"
star_d_sz = text_size_in_data(ax_d, star_d_str, FS_ANN)

grid_low = [(round(0.25 + 0.3 * i, 3), round(13.0 + 2.0 * j, 3)) for i in range(46) for j in range(17)]

# Precompute valid candidates per OOF item (also avoid boxes overlapping other OOF points' positions via dots check)
cands_oof = []
for idx_o in range(4):
    w, h = oof_sizes[idx_o]
    target = oof_pts[idx_o][:2]
    opts = []
    for pos in grid_low:
        if pos[0] + w > 13.4 or pos[1] + h > 50.0:
            continue
        v = cand_ok(pos, target, w, h, all_dots_d, mc=0.018)
        if v is not None:
            opts.append((pos, v))
    assert opts, f"no candidate for OOF {idx_o}"
    cands_oof.append(opts)

ideals = [(0.5, 38.0), (4.4, 22.0), (7.8, 25.0), (9.8, 40.0)]
opts_sorted = [sorted(cands_oof[i], key=lambda o: (o[0][0] - ideals[i][0]) ** 2 + (o[0][1] - ideals[i][1]) ** 2) for i in range(4)]

best_sol = None
best_cost = 1e18


def bt(i, chosen, segs):
    global best_sol, best_cost
    if i == 4:
        cost = sum(c[2] for c in chosen)
        if cost < best_cost:
            best_cost = cost
            best_sol = list(chosen)
        return
    w, h = oof_sizes[i]
    for (pos, (a_u, b_u)) in opts_sorted[i]:
        if pos[0] + w > 13.4:
            continue
        if any(seg_cross(a_u, b_u, p0, p1) for (p0, p1) in segs):
            continue
        if any(boxes_overlap(pos, (c[0][0], c[0][1]), w, h) for c in chosen):
            continue
        cost_add = (pos[0] - ideals[i][0]) ** 2 + (pos[1] - ideals[i][1]) ** 2
        if sum(c[2] for c in chosen) + cost_add >= best_cost:
            continue
        chosen.append((pos, (a_u, b_u), cost_add))
        segs.append((a_u, b_u))
        bt(i + 1, chosen, segs)
        segs.pop()
        chosen.pop()


bt(0, [], [])
assert best_sol is not None, "OOF backtracking found no solution"

# Place star (d) label directly above star in top headroom y >= 103 (guaranteed no dots above y=100!)
sx_d = (star_d_sz[0], star_d_sz[1])
star_pos = None
best_star_c = 1e18
target_s = (float(b["far_pooled"]), 100.0 * float(b["sn_fold_micro"]))
for i in range(30):
    for j in range(10):
        tx, ty = round(3.0 + 0.25 * i, 3), round(103.0 + 1.4 * j, 3)
        if tx + star_d_sz[0] > 13.6 or ty + star_d_sz[1] > 118.2:
            continue
        # avoid overlap with existing top band text? (d) has no band text (only overview panels had band text) -> clean!
        v = cand_ok((tx, ty), target_s, star_d_sz[0], star_d_sz[1], all_dots_d, mc=0.018)
        if v is None:
            continue
        a_u, b_u = v
        # avoid crossing OOF arrows and OOF label boxes
        bad = False
        for (pos_o, (a2, b2), _) in best_sol:
            if seg_cross(a_u, b_u, a2, b2):
                bad = True
                break
            for s_ in range(1, 25):
                t_ = s_ / 25.0
                px_ = (a_u[0] + t_ * (b_u[0] - a_u[0])) * XR
                py_ = (a_u[1] + t_ * (b_u[1] - a_u[1])) * YR
                if (pos_o[0] - 0.2) <= px_ <= (pos_o[0] + oof_sizes[0][0] + 0.2) and (pos_o[1] - 0.5) <= py_ <= (pos_o[1] + oof_sizes[0][1] + 0.5):
                    bad = True
                    break
            if bad:
                break
        if bad:
            continue
        cost = (tx - 6.4) ** 2 + (ty - 104.0) ** 2
        if cost < best_star_c:
            best_star_c = cost
            star_pos = (tx, ty)
assert star_pos is not None, "no star top position found"

for i in range(4):
    pos = best_sol[i][0]
    ax_d.annotate(oof_strs[i], xy=oof_pts[i][:2], xytext=pos, fontsize=FS_ANN, color=C_PURPLE,
                  fontweight="bold", ha="left", va="bottom",
                  arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=1.05, shrinkA=3, shrinkB=4), zorder=12)
ax_d.annotate(star_d_str, xy=target_s, xytext=star_pos, fontsize=FS_ANN, color=C_RED,
              fontweight="bold", ha="left", va="bottom",
              arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1, shrinkA=3, shrinkB=4), zorder=12)

out_png = OUT_DIR / "fig3_2_new.png"
fig.savefig(out_png, bbox_inches="tight", facecolor="white", dpi=220)
plt.close(fig)

# Record measured figure dimensions for width/height insert
from PIL import Image
with Image.open(out_png) as im:
    pw, ph = im.size
print("PNG pixels:", pw, ph, "aspect h/w=", round(ph / pw, 4))
print("height at 439.5pt width ->", round(439.5 * ph / pw, 1), "pt")
print("SAVED", out_png, out_png.stat().st_size, "sha256=", hashlib.sha256(out_png.read_bytes()).hexdigest())
