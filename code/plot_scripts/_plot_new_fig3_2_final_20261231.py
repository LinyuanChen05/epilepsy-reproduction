import csv
import hashlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
SRC = HERE / "server_returns" / "det_overlap_4emit_v2_20261231" / "extracted"
OUT_DIR = HERE / "fig3_2_redraw_final_20261231"
OUT_DIR.mkdir(parents=True, exist_ok=True)
assert not any(OUT_DIR.iterdir()), f"{OUT_DIR} non-empty"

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

col_map = [("argmax_ictal", C_BLUE), ("max_ictal_prob", C_ORANGE), ("sum_ictal_prob", C_GREEN)]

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
            ax.text(7.5, 110.0, "下排放大区\n(FAR ≤ 15 /h)", fontsize=9.0, color="#4a5568", ha="center", va="center")
        else:
            ax.text(7.5, 110.0, "下排放大区\n(FAR ≤ 15 /h)", fontsize=9.0, color="#4a5568", ha="center", va="center")

    n_drawn = 0
    for dec, col in col_map:
        pts = [(float(r[fk]), 100.0 * float(r[sk])) for r in r45 if r["decision"] == dec]
        if is_zoom:
            pts = [p for p in pts if p[0] <= 15.0]
        n_drawn += len(pts)
        xs, ys = zip(*pts)
        ax.scatter(xs, ys, s=50 if is_zoom else 34, color=col, alpha=0.85,
                   edgecolors="white", linewidths=0.6, zorder=4)

    ax.scatter([float(b[fk])], [100.0 * float(b[sk])], marker="*", s=290 if is_zoom else 250,
               color=C_RED, edgecolors="white", linewidths=0.7, zorder=8)
    if is_zoom:
        assert n_drawn == 21

    ax.set_title(title, fontweight="bold", pad=9)
    ax.set_xlim(*xlim)
    ax.set_ylim(0, 118)
    ax.set_xticks([0, 20, 40, 60, 80, 100, 120] if not is_zoom else [0, 2.5, 5, 7.5, 10, 12.5, 15])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(alpha=0.25, zorder=0)

axes[0][0].set_ylabel("检出灵敏度 Sn 微（%）")
axes[1][0].set_ylabel("检出灵敏度 Sn 微（%）")
for ax in (axes[1][0], axes[1][1]):
    ax.set_xlabel("每小时假报警事件数 FAR pooled（/h）")

XR, YR = 15.0, 115.0


def ray_box_exit(tx, ty, w, h, target):
    # Box in data units [tx, tx+w] x [ty, ty+h]; ray from box center to target; return exit point on box border (data units)
    cx, cy = tx + w / 2.0, ty + h / 2.0
    dx, dy = target[0] - cx, target[1] - cy
    ts = []
    if abs(dx) > 1e-9:
        for bx in (tx, tx + w):
            t = (bx - cx) / dx
            if t > 0:
                yy = cy + t * dy
                if ty - 1e-6 <= yy <= ty + h + 1e-6:
                    ts.append(t)
    if abs(dy) > 1e-9:
        for by in (ty, ty + h):
            t = (by - cy) / dy
            if t > 0:
                xx = cx + t * dx
                if tx - 1e-6 <= xx <= tx + w + 1e-6:
                    ts.append(t)
    t_min = min(ts)
    return (cx + t_min * dx, cy + t_min * dy)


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


def boxes_overlap(t1, t2, w, h, m=0.6):
    return not (t1[0] + w + m <= t2[0] or t2[0] + w + m <= t1[0] or t1[1] + h + m * 2 <= t2[1] or t2[1] + h + m * 2 <= t1[1])


def valid_candidate(pos, target, w, h, obstacle_dots):
    tx, ty = pos
    for (dx, dy) in obstacle_dots:
        if (tx - 0.4) <= dx <= (tx + w + 0.4) and (ty - 1.5) <= dy <= (ty + h + 1.5):
            return None
    ex, ey = ray_box_exit(tx, ty, w, h, target)
    a_u = (ex / XR, ey / YR)
    b_u = (target[0] / XR, target[1] / YR)
    min_clear = 0.016
    for (dx, dy) in obstacle_dots:
        dist_target = ((dx - target[0]) / XR) ** 2 + ((dy - target[1]) / YR) ** 2
        if dist_target < 0.004 ** 2 * 4:
            continue
        if seg_dist((dx / XR, dy / YR), a_u, b_u) < min_clear:
            return None
    return (a_u, b_u)


def solve_labels(items, cand_grid):
    # items: list of (target_xy, text, w, h, color, min_clear_override)
    # Precompute valid candidates per item against static obstacles
    per_item_cands = []
    for (target, text, w, h, color, mc) in items:
        static_dots = []
        for (t2, _, _, _, _, _) in items:
            pass
        opts = []
        for pos in cand_grid:
            v = valid_candidate(pos, target, w, h, ALL_DOTS_CUR)
            if v is not None:
                # rank by distance from a preferred anchor (provided with item via text order)
                opts.append((pos, v))
        per_item_cands.append(opts)

    n = len(items)
    order = sorted(range(n), key=lambda i: len(per_item_cands[i]))

    best = None
    best_cost = float("inf")

    def rec(k, chosen, segs):
        nonlocal best, best_cost
        if k == n:
            cost = sum(chosen[i]["cost"] for i in range(n))
            if cost < best_cost:
                best_cost = cost
                best = list(chosen)
            return
        idx = order[k]
        target, text, w, h, color, mc = items[idx]
        opts = per_item_cands[idx]
        # sort options by distance to preferred ideal anchor so good solutions come first
        for (tx, ty) in [(o[0]) for o in sorted(opts, key=lambda o: (o[0][0] - IDEAL_POS[idx][0]) ** 2 + (o[0][1] - IDEAL_POS[idx][1]) ** 2)]:
            # find v matching (tx, ty)
            pos_pair = next(v for (p, v) in opts if p == (tx, ty))
            a_u, b_u = pos_pair
            ok = True
            for (p0, p1) in segs:
                if seg_cross(a_u, b_u, p0, p1):
                    ok = False
                    break
            if not ok:
                continue
            for prev in chosen:
                if boxes_overlap((tx, ty), (prev["tx"], prev["ty"]), w, h):
                    ok = False
                    break
            if not ok:
                continue
            cost_here = (tx - IDEAL_POS[idx][0]) ** 2 + (ty - IDEAL_POS[idx][1]) ** 2
            if sum(c["cost"] for c in chosen) + cost_here >= best_cost:
                continue
            chosen.append({"idx": idx, "tx": tx, "ty": ty, "cost": cost_here, "target": target, "text": text, "color": color})
            segs.append((a_u, b_u))
            rec(k + 1, chosen, segs)
            segs.pop()
            chosen.pop()

    # Shuffle order stable and use branch-and-bound with node cap
    rec(0, [], [])
    assert best is not None, "no joint non-crossing label placement found"
    best.sort(key=lambda c: c["idx"])
    return best


# ---- Panel (c): 1 label (star) in empty mid band ----
ax_c = axes[1][1 - 1]
dots_c = [(float(r["strict_far_pooled"]), 100.0 * float(r["strict_sn_micro"])) for r in r45 if float(r["strict_far_pooled"]) <= 15.0]
ALL_DOTS_CUR = dots_c
grid_c = [(round(0.4 + 0.4 * i, 3), round(22.0 + 2.0 * j, 3)) for i in range(30) for j in range(15)]
IDEAL_POS = [(5.6, 38.0)]
items_c = [((float(b["strict_far_pooled"]), 100.0 * float(b["strict_sn_micro"])), "固定基线\n(8.73 /h, 56.12%)", 4.1, 11.0, C_RED, 0.02)]
sol_c = solve_labels(items_c, grid_c)
for c in sol_c:
    ax_c.annotate(c["text"], xy=c["target"], xytext=(c["tx"], c["ty"]), fontsize=9.2, color=c["color"],
                  fontweight="bold", ha="left", va="bottom",
                  arrowprops=dict(arrowstyle="->", color=c["color"], lw=1.2, shrinkA=3, shrinkB=5), zorder=12)

# ---- Panel (d): 4 OOF labels + 1 star label jointly solved ----
ax_d = axes[1][1]
ax_d.scatter([p[0] for p in oof_pts], [p[1] for p in oof_pts], marker="D", s=80,
             color=C_PURPLE, edgecolors="black", linewidths=0.9, zorder=11)
dots_d = [(float(r["far_pooled"]), 100.0 * float(r["sn_fold_micro"])) for r in r45 if float(r["far_pooled"]) <= 15.0]
ALL_DOTS_CUR = dots_d + [(p[0], p[1]) for p in oof_pts]

# Order items: OOF 0,1,2,3 then star; give non-crossing fan IDEAL_POS to guide branch-and-bound
items_d = [
    (oof_pts[0][:2], f"预算 0.5 /h\n(70.41%, 1.63 /h)", 4.6, 11.0, C_PURPLE, 0.02),
    (oof_pts[1][:2], f"预算 1.0 /h\n(81.63%, 1.87 /h)", 4.6, 11.0, C_PURPLE, 0.02),
    (oof_pts[2][:2], f"预算 2.0 /h\n(86.73%, 2.08 /h)", 4.6, 11.0, C_PURPLE, 0.02),
    (oof_pts[3][:2], f"预算 4.0 /h\n(88.78%, 2.17 /h)", 4.6, 11.0, C_PURPLE, 0.02),
    ((float(b["far_pooled"]), 100.0 * float(b["sn_fold_micro"])), "固定基线\n(8.65 /h, 98.98%)", 4.3, 11.0, C_RED, 0.02),
]
IDEAL_POS = [(0.4, 38.0), (4.6, 24.0), (8.2, 26.0), (10.4, 42.0), (7.6, 105.0)]
# Allow star candidate positions also high on right (y 80..92) where empty
grid_d_low = [(round(0.3 + 0.5 * i, 3), round(14.0 + 2.5 * j, 3)) for i in range(23) for j in range(13)]
grid_d_star_extra = [(round(4.8 + 0.4 * i, 3), round(104.8 + 1.5 * j, 3)) for i in range(12) for j in range(3)]

# Solve OOF 4 labels on low grid
sol_oof = solve_labels(items_d[:4], grid_d_low)
# Then place star label on remaining space (excluding chosen OOF boxes/segments)
chosen_oof = sol_oof
for (target, text, w, h, color, _) in [items_d[4]]:
    cands = grid_d_low + grid_d_star_extra
    best_c = None
    best_c_cost = 1e18
    for pos in cands:
        tx, ty = pos
        # overlap check vs OOF labels (OOF boxes w=4.6, h=11)
        if any(boxes_overlap(pos, (c["tx"], c["ty"]), w, h) for c in chosen_oof):
            continue
        v = valid_candidate(pos, target, w, h, ALL_DOTS_CUR)
        if v is None:
            continue
        # also avoid passing near other OOF diamonds (already in ALL_DOTS_CUR) and OOF label boxes along segment
        a_u, b_u = v
        bad = False
        for c in chosen_oof:
            if seg_cross(a_u, b_u, (0, 0), (0, 0)):
                pass
            # check segment intersects OOF label box
            ex_, ey_ = tx, ty
            # simple sample 25 points along segment vs OOF box
            for s_ in range(1, 25):
                t_ = s_ / 25.0
                px_ = (a_u[0] + t_ * (b_u[0] - a_u[0])) * XR
                py_ = (a_u[1] + t_ * (b_u[1] - a_u[1])) * YR
                if (c["tx"] - 0.3) <= px_ <= (c["tx"] + 4.6 + 0.3) and (c["ty"] - 0.5) <= py_ <= (c["ty"] + 11.0 + 0.5):
                    bad = True
                    break
            if bad:
                break
        if bad:
            continue
        # also check segment crosses existing OOF arrows (recompute exit points of OOF labels)
        for c in chosen_oof:
            o_ex, o_ey = ray_box_exit(c["tx"], c["ty"], 4.6, 11.0, c["target"])
            oa = (o_ex / XR, o_ey / YR)
            ob = (c["target"][0] / XR, c["target"][1] / YR)
            if seg_cross(a_u, b_u, oa, ob):
                bad = True
                break
        if bad:
            continue
        cost = (tx - IDEAL_POS[4][0]) ** 2 + (ty - IDEAL_POS[4][1]) ** 2
        if cost < best_c_cost:
            best_c_cost = cost
            best_c = pos
    assert best_c is not None, "no star position after OOF labels"
    sol_oof.append({"idx": 4, "tx": best_c[0], "ty": best_c[1], "target": items_d[4][0], "text": items_d[4][1], "color": C_RED})

for c in sol_oof:
    ax_d.annotate(c["text"], xy=c["target"], xytext=(c["tx"], c["ty"]), fontsize=9.0, color=c["color"],
                  fontweight="bold", ha="left", va="bottom",
                  arrowprops=dict(arrowstyle="->", color=c["color"], lw=1.2, shrinkA=3, shrinkB=5), zorder=12)
    print(f"label {c['text'].splitlines()[0]} -> ({c['tx']:.2f}, {c['ty']:.2f})")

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
print("SAVED", out_png, out_png.stat().st_size, "sha256=", hashlib.sha256(out_png.read_bytes()).hexdigest())
