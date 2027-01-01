"""Read-only comparison of PDNet_Server_01 and its V3 context pilot. NumPy only.

Uses the saved thresholds and original alarm times. Adjacent pre-onset
intervals are timing controls, not interictal negatives or replacement hits.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import median
import numpy as np


ARMS = ("V2", "current", "history")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(ok, why):
    if not ok:
        raise ValueError(why)


def trace(scores, k, n):
    vote = np.full(len(scores), -np.inf)
    if len(scores) >= n:
        win = np.lib.stride_tricks.sliding_window_view(scores, n)
        vote[n-1:] = np.partition(win, n-k, axis=1)[:, n-k]
    return vote


def segment(t, alarm, active, vote, lo, hi):
    # Time stamps are ends of completed windows. Match the V2 [lo, hi) rule.
    mask = (t >= lo) & (t < hi)
    found = t[mask & alarm]
    good = mask & np.isfinite(vote)
    return dict(hits=len(found), first=float(found[0]) if len(found) else None,
                occupancy=float(active[mask].mean()) if mask.any() else None,
                peak=float(vote[good].max()) if good.any() else None)


def audit(run, v2=None):
    run = Path(run)
    config = read(run / "v3_config.json")
    v2 = Path(v2 or config["v2"])
    protocol = config["protocol"]
    k, n = protocol["k"], protocol["n"]
    length, gap = protocol["sop_sec"], protocol["sph_sec"]
    expected = read(v2 / "summary.json")["by_patient"]
    rows = {arm: {} for arm in ARMS}
    totals = {arm: Counter() for arm in ARMS}
    for patient in config["patients"]:
        folds = sorted((run / patient).glob("fold_*/paired.json"))
        require(len(folds) == expected[patient]["folds"], f"{patient}: incomplete V3 folders")
        seen = set()
        for path in folds:
            old = v2 / patient / path.parent.name
            base = read(old / "metrics.json")
            require(base["protocol"] == protocol and base["patient"] == patient, str(old))
            result = read(path)
            threshold = {"V2": base["threshold"]}
            for arm in ARMS[1:]:
                threshold[arm] = read(path.parent / (arm + ".json"))["threshold"]
            with np.load(old / "scores.npz", allow_pickle=False) as a, np.load(
                    path.parent / "scores.npz", allow_pickle=False) as b:
                for field in ("files", "local_sec", "labels"):
                    require(np.array_equal(a[field], b[field]), f"{path}: mismatch in {field}")
                files = a["files"].tolist()
                ids, times, labels = a["file_index"], a["local_sec"], a["labels"]
                scores = dict(V2=a["pred"], current=b["current"], history=b["history"])
            require(not seen.intersection(files), f"{path}: repeated EDF")
            seen.update(files)
            for arm in ARMS:
                m = result[arm]
                saved = {entry["file"]: entry["seconds"] for entry in m["alarms"]}
                fa = hits = events = neg = 0
                for j, name in enumerate(files):
                    ix = ids == j
                    t, p = times[ix], scores[arm][ix]
                    require(np.array_equal(t, 2*np.arange(1, len(t)+1)) and
                            np.isfinite(p).all(), f"{path}: invalid scores/times")
                    vote = trace(p, k, n)
                    active = vote >= threshold[arm]
                    onset_alarm = active & ~np.r_[False, active[:-1]]
                    require(t[onset_alarm].tolist() == saved[name], f"{path}: {arm} alarms")
                    normal = labels[ix] == 0
                    fa += int((onset_alarm & normal).sum())
                    neg += int(normal.sum())
                    totals[arm]["active"] += int((active & normal).sum())
                    for event in m["details"]:
                        if event["file"] != name:
                            continue
                        onset = event["onset_sec"]
                        key = (patient, path.parent.name, name, onset)
                        require(key not in rows[arm], "Duplicate event")
                        end = onset - gap
                        spans = [segment(t, onset_alarm, active, vote,
                                         end - (i+1)*length, end - i*length) for i in range(3)]
                        target = spans[0]
                        hit = bool(target["hits"])
                        lead = onset - target["first"] if hit else None
                        require(hit == event["hit"] and lead == event["lead_sec"],
                                f"{path}: {arm} event mismatch")
                        # Use a common subset with full history for all three bins.
                        # V3 history takes 31 windows, then n windows for voting.
                        matched = end - 3*length >= (31+n-1)*2
                        rows[arm][key] = dict(hit=hit, lead=lead, spans=spans, matched=matched,
                                              offset=target["first"]-(end-length) if hit else None)
                        hits += hit
                        events += 1
                require((hits, events, fa) == (m["hits"], m["events"], m["false_alarms"])
                        and abs(neg/1800 - m["inter_hours"]) < 1e-6, str(path))
                totals[arm].update(hits=hits, events=events, fa=fa, neg=neg)
        for arm in ARMS:
            require(sum(key[0] == patient for key in rows[arm]) == expected[patient]["events"],
                    f"{patient}: event total mismatch")
    require(rows["V2"] and rows["current"].keys() == rows["history"].keys() == rows["V2"].keys(),
            "Paired event keys disagree")
    return rows, totals, length, gap


def display(rows, totals, length, gap):
    keys = list(rows["V2"])
    subset = [key for key in keys if rows["V2"][key]["matched"]]
    print(f"原始报警和逐事件核对通过，发作数={len(keys)}，三个时段历史完整={len(subset)}")
    print("各组沿用原阈值。offset 表示从评分区间起点到首次报警的秒数。")
    for arm in ARMS:
        c = totals[arm]
        a = rows[arm]
        offsets = sorted(d["offset"] for d in a.values() if d["hit"])
        far = f"{1800*c['fa']/c['neg']:.4f}/h" if c["neg"] else "--"
        print(f"{arm} {c['hits']}/{c['events']} FA={c['fa']} FAR={far} offset={offsets}")
        print("  命中区间重复触发次数（首次以外）=",
              sum(max(0, d["spans"][0]["hits"]-1) for d in a.values()))
        if not subset:
            continue
        for i in (2, 1, 0):
            spans = [a[key]["spans"][i] for key in subset]
            print(f"  发作前 {gap+(i+1)*length} 到 {gap+i*length} 秒："
                  f"有新报警 {sum(bool(s['hits']) for s in spans)}/{len(spans)}，"
                  f"报警起点共 {sum(s['hits'] for s in spans)}，"
                  f"激活占比均值 {np.mean([s['occupancy'] for s in spans]):.2%}")
        delta = [a[key]["spans"][0]["peak"] - a[key]["spans"][1]["peak"] for key in subset]
        print(f"  目标区间投票分数峰值高于前一区间 {sum(d>0 for d in delta)}/{len(delta)}，"
              f"配对差中位数={median(delta):.4f}")
    for other in ("V2", "current"):
        both = sum(rows[other][k]["hit"] and rows["history"][k]["hit"] for k in keys)
        gained = totals["history"]["hits"] - both
        lost = totals[other]["hits"] - both
        print(f"history 对 {other}：共同命中={both} 新增={gained} 丢失={lost} "
              f"共同漏报={len(keys)-both-gained-lost}")
    print("前两个区间是时间对照，可能已有发作先兆，不计作间期误报。未调阈值。")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, default=Path.home() /
                    "simulation/epilepsy_repro_full/pdnet_context_v3_01")
    ap.add_argument("--v2", type=Path)
    args = ap.parse_args()
    display(*audit(args.run, args.v2))
