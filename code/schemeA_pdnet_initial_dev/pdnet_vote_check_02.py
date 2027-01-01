"""Read-only diagnostic for PDNet_Server_01. CPU + NumPy. No threshold fitting.

The event-wise union is deliberately optimistic: it can use a different
vote count for each seizure, with no false-alarm constraint. Never report it
as a deployable sensitivity. Actual rows use a single fixed rule throughout.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def trailing(x, length):
    """Causal full-window sum; callers exclude the warm-up prefix."""
    s = np.r_[0., np.cumsum(x, dtype=np.float64)]
    result = np.zeros(len(x))
    result[length-1:] = s[length:] - s[:-length]
    return result


def rising(active):
    return active & ~np.r_[False, active[:-1]]


def check(ok, msg):
    if not ok:
        raise ValueError(str(msg))


def analyse(root):
    cfg, summary = read(root / "config.json"), read(root / "summary.json")
    check(summary["complete"], "Expected a complete PDNet run")
    protocol = cfg["protocol"]
    k, n = protocol["k"], protocol["n"]
    ks = list(dict.fromkeys([k] + [x for x in (7, 5, 1) if x < k]))
    names = [f"{j}/{n}" for j in ks] + ["mean30s", "mean60s"]
    counts = {name: Counter() for name in names}
    reasons, histogram, union = Counter(), Counter(), Counter()
    folds = normal_total = 0
    for patient in cfg["patients"]:
        seen = set()
        for fp in sorted((root / patient).glob("fold_*/metrics.json")):
            rec = read(fp)
            check(rec["patient"] == patient and rec["protocol"] == protocol, fp)
            test = rec["test"]
            original = {a["file"]: a["seconds"] for a in test["alarms"]}
            th = rec["threshold"]
            with np.load(fp.with_name("scores.npz"), allow_pickle=False) as z:
                files = z["files"].tolist()
                ids, times, pred, labels = [z[q] for q in ("file_index", "local_sec", "pred", "labels")]
            check(files == rec["files"]["test"] and not seen.intersection(files), fp)
            check(np.isfinite(pred).all() and set(np.unique(ids)) == set(range(len(files))), fp)
            seen.update(files)
            folds += 1
            fold_fa = fold_hits = fold_events = 0
            for ix, file in enumerate(files):
                mask = ids == ix
                p, t, normal = pred[mask].astype(float), times[mask], labels[mask] == 0
                check(np.array_equal(t, 2 * np.arange(1, len(t)+1)), fp)
                normal_total += int(normal.sum())
                high = p >= th
                votes = trailing(high, n)
                active = {f"{j}/{n}": votes >= j for j in ks}
                for width in (15, 30):
                    active[f"mean{2*width}s"] = (t >= 2*width) & (trailing(p, width) >= width*th)
                edges = {name: rising(a) for name, a in active.items()}
                baseline = edges[names[0]]
                check(t[baseline].tolist() == original[file], f"Baseline mismatch: {fp}, {file}")
                fold_fa += int(np.sum(baseline & normal))
                for name, c in counts.items():
                    c["fa"] += int(np.sum(edges[name] & normal))
                    c["active"] += int(np.sum(active[name] & normal))
                # Some j in [1,k] can trigger exactly when the count rises
                # from below k. Zeros before the first full window are intentional.
                prev = np.r_[0, votes[:-1]]
                possible_relaxed = (votes > prev) & (prev < k)
                possible_any = votes > prev
                events = sorted((e for e in test["details"] if e["file"] == file),
                                key=lambda e: e["onset_sec"])
                previous_stop = -np.inf
                for e in events:
                    stop = e["onset_sec"] - protocol["sph_sec"]
                    start = stop - protocol["sop_sec"]
                    check(start >= previous_stop, "Overlapping event intervals, refusing double counting")
                    previous_stop = stop
                    valid = (t >= start) & (t < stop)
                    hit = bool(np.any(baseline & valid))
                    check(hit == e["hit"], fp)
                    fold_events += 1
                    fold_hits += hit
                    if hit:
                        kind = "hit"
                    elif not valid[n-1:].any():
                        kind = "short"
                    elif th > 1:
                        kind = "off"
                    elif np.any(valid & active[names[0]]):
                        kind = "early"
                    elif np.any(valid & high):
                        kind = "votes"
                        histogram[int(votes[valid].max())] += 1
                    else:
                        kind = "low"
                    reasons[kind] += 1
                    union["relaxed"] += int(np.any(possible_relaxed & valid))
                    union["any"] += int(np.any(possible_any & valid))
                    for name, c in counts.items():
                        new = bool(np.any(edges[name] & valid))
                        c["hits"] += new
                        c["lost"] += hit and not new
                        c["gain"] += new and not hit
                        c["votes_gain"] += new and kind == "votes"
            check((fold_fa, fold_hits, fold_events) ==
                  (test["false_alarms"], test["hits"], test["events"]), fp)
    total = sum(reasons.values())
    hours = normal_total / 1800
    check(total and hours and summary["events"] == total and summary["folds"] == folds
          and summary["false_alarms"] == counts[names[0]]["fa"] and summary["hits"] == reasons["hit"]
          and abs(summary["inter_hours"] - hours) < 1e-6, "Global replay mismatch")
    return names, counts, reasons, histogram, union, hours, protocol


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=Path.home() /
                    "simulation/epilepsy_repro_full/pdnet_prediction_01/full")
    args = ap.parse_args()
    names, counts, reasons, hist, union, hours, protocol = analyse(args.root)
    total = sum(reasons.values())
    print(f"原报警复核通过，事件 {total}，间期 {hours:.2f} h。各折沿用其原阈值。")
    print("基线分类", dict(reasons))
    print("votes 漏报中，最高票数 -> 事件数", dict(sorted(hist.items())))
    print("规则        命中       Sn    新增  丢失  原votes挽回    FA    FAR/h  间期激活")
    for name in names:
        c = counts[name]
        print(f"{name:8} {c['hits']:3d}/{total:<3d} {c['hits']/total:7.2%} "
              f"{c['gain']:5d} {c['lost']:5d} {c['votes_gain']:8d} {c['fa']:7d} "
              f"{c['fa']/hours:8.4f} {c['active']/(hours*1800):8.2%}")
    need = total*9//10 + 1
    budget = int(hours * protocol["target_far"])
    print(f"严格超过 90% 需命中 {need} 次，按目标 FAR 每小时 {protocol['target_far']} 次，最多容许 {budget} 次间期误报。")
    print("以下是逐事件事后上界，不限制误报，不能作为模型成绩。")
    for key, limit in [("relaxed", protocol["k"]), ("any", protocol["n"])]:
        print(f"固定原阈值与 n={protocol['n']}，每次事件任选 k=1..{limit}："
              f"{union[key]}/{total} ({union[key]/total:.2%})")
    print("mean30s/mean60s 为过去 30/60 秒概率均值。所有对照仅供探索。")


if __name__ == "__main__":
    main()
