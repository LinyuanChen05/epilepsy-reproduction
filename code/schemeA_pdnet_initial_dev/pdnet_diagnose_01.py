"""Read-only replay for PDNet_Server_01. No fitting, threshold search or patient selection."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np

REASONS = {
    "hit": "命中",
    "short": "预测区间内无完整投票窗口",
    "off": "阈值大于 1，整折停报",
    "low": "区间内没有单窗达到阈值",
    "votes": "单窗达标，但连续窗口投票不足",
    "early": "进入区间时已激活，区间内未再次触发",
    "used": "区间内的报警已分配给其他发作",
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def replay(folder, record, threshold, verify):
    cfg = record["protocol"]
    k, n = cfg["k"], cfg["n"]
    test = record["test"]
    with np.load(folder / "scores.npz", allow_pickle=False) as z:
        names = z["files"].tolist()
        ids, time, pred, labels = (z[key] for key in ("file_index", "local_sec", "pred", "labels"))
    if (names != record["files"]["test"] or not np.isfinite(pred).all()
            or len(set(names)) != len(names) or list(np.unique(ids)) != list(range(len(names)))):
        raise ValueError(f"{folder}: inconsistent score files")
    saved = {a["file"]: a["seconds"] for a in test["alarms"]}
    details, fa, negatives, active_neg = [], 0, 0, 0
    for i, name in enumerate(names):
        ix = ids == i
        t, p, normal = time[ix], pred[ix].astype(float), labels[ix] == 0
        if not np.array_equal(t, 2 * np.arange(1, len(p) + 1)):
            raise ValueError(f"{folder}: unexpected sampling times for {name}")
        passed = p >= threshold
        counts = np.zeros(len(p), dtype=int)
        if len(p) >= n:
            counts[n-1:] = np.convolve(passed.astype(int), np.ones(n, dtype=int), "valid")
        active = counts >= k
        edges = active & ~np.r_[False, active[:-1]]
        if verify and t[edges].tolist() != saved[name]:
            raise ValueError(f"{folder}: alarm onset mismatch for {name}")
        fa += int((edges & normal).sum())
        negatives += int(normal.sum())
        active_neg += int((active & normal).sum())
        unused = edges.copy()
        for event in test["details"]:
            if event["file"] != name:
                continue
            onset = event["onset_sec"]
            stop = onset - cfg["sph_sec"]
            start = stop - cfg["sop_sec"]
            eligible = (t >= start) & (t < stop)
            candidates = np.flatnonzero(eligible & unused)
            lead = None
            if len(candidates):
                first = candidates[0]
                unused[first] = False
                reason, lead = "hit", float(onset - t[first])
            elif not eligible[n-1:].any():
                reason = "short"
            elif threshold > 1:
                reason = "off"
            elif np.any(eligible & edges):
                reason = "used"
            elif np.any(eligible & active):
                reason = "early"
            elif np.any(eligible & passed):
                reason = "votes"
            else:
                reason = "low"
            if verify and (event["hit"] != (reason == "hit") or event["lead_sec"] != lead):
                raise ValueError(f"{folder}: event mismatch for {name} at {onset}")
            details.append(dict(patient=record["patient"], fold=record["fold"], file=name,
                                onset_sec=onset, threshold=threshold, reason=reason, lead_sec=lead,
                                full_history=event["full_history"], max_votes=int(counts[eligible].max(initial=0)),
                                peak_p=float(p[eligible].max()) if eligible.any() else None,
                                val_hits=record["validation"]["hits"], fold_auc=test["auc"]))
    hits = sum(d["reason"] == "hit" for d in details)
    if verify and (hits != test["hits"] or len(details) != test["events"] or
                   fa != test["false_alarms"] or abs(negatives / 1800 - test["inter_hours"]) > 1e-6):
        raise ValueError(f"{folder}: metric totals disagree")
    return details, Counter(hits=hits, events=len(details), fa=fa, neg=negatives, active=active_neg)


def display(name, c):
    rate = f"{1800*c['fa']/c['neg']:.4f}/h" if c["neg"] else "--"
    active = f"{c['active']/c['neg']:.2%}" if c["neg"] else "--"
    print(f"{name}  {c['hits']}/{c['events']}  Sn={c['hits']/c['events']:.2%}  "
          f"FA={c['fa']}  FAR={rate}  间期激活占比={active}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() /
                        "simulation/epilepsy_repro_full/pdnet_prediction_01/full")
    parser.add_argument("--csv", type=Path, help="Optional new per-event CSV. Existing files are never replaced.")
    args = parser.parse_args()
    root = args.root
    cfg, totals = read(root / "config.json"), read(root / "summary.json")
    if not totals["complete"]:
        raise SystemExit("Run incomplete. Review audit.json first.")
    protocol = cfg["protocol"]
    target = protocol["target_far"]
    original, fixed = Counter(), Counter()
    rows, thresholds, hours, val_auc, test_auc = [], [], [], [], []
    zero_val = disabled = exceeded = 0
    for name in cfg["patients"]:
        current = Counter()
        for fp in sorted((root / name).glob("fold_*/metrics.json")):
            rec = read(fp)
            if rec["protocol"] != protocol or rec["patient"] != name:
                raise ValueError(f"{fp}: protocol mismatch")
            th = rec["threshold"]
            events, metrics = replay(fp.parent, rec, th, True)
            _, baseline = replay(fp.parent, rec, 0.5, False)
            rows.extend(events)
            original.update(metrics)
            fixed.update(baseline)
            current.update(metrics)
            thresholds.append(th)
            disabled += int(th > 1)
            v, test = rec["validation"], rec["test"]
            zero_val += int(v["hits"] == 0)
            hours.append(v["inter_hours"])
            exceeded += int(test["far_h"] is not None and test["far_h"] > target)
            va = rec["curve"][rec["best_epoch"] - 1]["val_auc"]
            if va is not None and test["auc"] is not None:
                val_auc.append(va)
                test_auc.append(test["auc"])
        display(name, current)
    if (len(thresholds) != totals["folds"] or original["events"] != totals["events"]
            or original["hits"] != totals["hits"] or original["fa"] != totals["false_alarms"]
            or abs(original["neg"]/1800 - totals["inter_hours"]) > 1e-6):
        raise ValueError("Summary totals disagree with replay")
    print("\n逐文件报警、逐事件命中和总数核对通过。")
    print(f"预测窗口 {protocol['sop_sec']} 秒，最小提前间隔 {protocol['sph_sec']} 秒，"
          f"投票 {protocol['k']}/{protocol['n']}。")
    display("原验证阈值", original)
    display("固定 0.50（仅诊断）", fixed)
    print(f"总折数={len(hours)}，验证零命中={zero_val}，停报折={disabled}，"
          f"测试 FAR 超过 {target}/h 的折数={exceeded}")
    print(f"验证间期中位数={np.median(hours):.2f}h，"
          f"出现 1 次误报即超标的验证折={sum(h*target < 1 for h in hours)}")
    print("阈值 10% / 50% / 90% 分位数:", np.round(np.percentile(thresholds, [10, 50, 90]), 4))
    if val_auc:
        print(f"同折平均窗口 AUC (n={len(val_auc)})：验证={np.mean(val_auc):.4f}，测试={np.mean(test_auc):.4f}")
    reasons = Counter(d["reason"] for d in rows)
    for key, label in REASONS.items():
        print(f"{key:6s} {reasons[key]:3d}  {label}")
    print("历史不足完整预测区间的事件数（与以上分类重叠）:", sum(not d["full_history"] for d in rows))
    if args.csv:
        with args.csv.open("x", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("Saved", args.csv)


if __name__ == "__main__":
    main()
