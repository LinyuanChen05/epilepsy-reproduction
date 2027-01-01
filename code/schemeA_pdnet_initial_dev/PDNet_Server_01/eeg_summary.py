"""Read saved results without editing any experiment. Optionally export a new JSON."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def avg(xs):
    valid = [x for x in xs if x is not None and math.isfinite(x)]
    return mean(valid) if valid else None


def ratio(a, b):
    return a / b if b else None


def row(name, hits, n, fa, hours, rate, auc):
    return dict(patient=name, predicted=hits, events=n, sensitivity=ratio(hits, n),
                false_alarms=fa, inter_hours=hours, rate_h=rate, auc=auc)


def pdnet(root):
    cfg = read(root / "config.json")
    if cfg["audit"]:
        raise SystemExit("This is an audit directory, not a training run.")
    rows = []
    for patient in cfg["patients"]:
        ms, seen = [], set()
        for fp in sorted((root / patient).glob("fold_*/metrics.json")):
            r = read(fp)
            if (r["patient"] != patient or r["protocol"] != cfg["protocol"]
                    or r["fold"] != int(fp.parent.name[5:]) or seen.intersection(r["files"]["test"])):
                raise ValueError(f"Inconsistent fold: {fp}")
            seen.update(r["files"]["test"])
            ms.append(r["test"])
        hits = sum(m["hits"] for m in ms)
        n = sum(m["events"] for m in ms)
        fa = sum(m["false_alarms"] for m in ms)
        hours = sum(m["inter_hours"] for m in ms)
        rows.append(row(patient, hits, n, fa, hours, ratio(fa, hours), avg(m.get("auc") for m in ms)))
    final = root / "summary.json"
    status = "PARTIAL - only completed folds, missing patients shown as --"
    if final.is_file():
        s = read(final)
        if s["complete"] and all(
                s["by_patient"][r["patient"]]["events"] == r["events"] and
                s["by_patient"][r["patient"]]["hits"] == r["predicted"] for r in rows):
            status = "COMPLETE for requested patients"
        if s.get("problems"):
            status += f" | {len(s['problems'])} issue(s), see audit.json"
    return rows, status


def replay(root, patient, fold, threshold):
    # Match the supplied sweep_repnet.py: 8/10, 30 min refractory, [-35,-5) min.
    import numpy as np
    fp = root / f"patient_{patient}_sz{fold['heldout']:02d}_probs.npz"
    with np.load(fp, allow_pickle=False) as z:
        t, y, p = z["times"], z["labels"], z["mmcd"]
    if not (len(t) == len(y) == len(p)) or not np.isfinite(p).all():
        raise ValueError(f"Invalid scores: {fp}")
    onset, last = fold["seizure_start"], -math.inf
    hit, fa = False, 0
    if len(t) >= 10:
        v = np.convolve((p >= threshold).astype(int), np.ones(10, dtype=int), mode="valid")
        for i in np.flatnonzero(v >= 8) + 9:
            if t[i] - last < 1800:
                continue
            last = t[i]
            if onset - 2100 <= last < onset - 300:
                hit = True
            elif y[i] == 0:
                fa += 1
    return hit, fa, ratio(fa, int((y == 0).sum()) * 15 / 3600)


def existing(root, mode, threshold):
    rows = []
    for fp in sorted(root.glob("patient_chb*.json")):
        d = read(fp)
        name, folds = d["patient"], d["folds"]
        if not folds:
            raise ValueError(f"No folds in {fp}")
        if mode == "legacy":
            results = [(f["predicted"], f["false_alarms"], f["far"]) for f in folds]
            auc = avg(f["auc"] for f in folds)
        else:
            ms = [f["modes"]["mmcd"] for f in folds]
            auc = avg(m["auc"] for m in ms)
            if threshold is None:
                results = [(m["success"], m["false_alarms"],
                            ratio(m["false_alarms"], m["interictal_hours"])) for m in ms]
            else:
                results = [replay(root, name, f, threshold) for f in folds]
        hits, fa, rates = zip(*results)
        rows.append(row(name, sum(hits), len(folds), sum(fa), d["interictal_hours"], avg(rates), auc))
    label = "saved decisions" if threshold is None else f"MMCD replay threshold={threshold}"
    return rows, f"{label} | available patients only, inter_hours counted once per patient"


def show(r):
    def fmt(x, spec):
        return "--" if x is None else format(x, spec)
    print(f"{r['patient']:7s} Sn={fmt(r['sensitivity'], '.2%'):>7s}  "
          f"{r['predicted']:3d}/{r['events']:<3d} AUC={fmt(r['auc'], '.4f'):>6s}  "
          f"FA={r['false_alarms']:5d}  rate={fmt(r['rate_h'], '.4f'):>8s}/h  "
          f"inter={r['inter_hours']:.2f}h")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["pdnet", "repnet", "legacy"])
    p.add_argument("--root", type=Path)
    p.add_argument("--threshold", type=float, help="RepNet MMCD replay from NPZ files only")
    p.add_argument("--save", type=Path, help="new JSON file, refuses overwrite")
    a = p.parse_args()
    if a.threshold is not None and (a.mode != "repnet" or not 0 <= a.threshold <= 1):
        p.error("--threshold in [0,1] requires repnet")
    base = Path.home() / "simulation/epilepsy_repro_full"
    root = a.root or base / dict(pdnet="pdnet_prediction_01/full",
                                 repnet="repnet_patient_runs", legacy="pdnet_runs")[a.mode]
    if not root.is_dir():
        raise SystemExit(f"No run found at {root}")
    rows, status = pdnet(root) if a.mode == "pdnet" else existing(root, a.mode, a.threshold)
    if not rows:
        raise SystemExit(f"No patient JSON files at {root}")
    hits = sum(r["predicted"] for r in rows)
    n = sum(r["events"] for r in rows)
    hours = sum(r["inter_hours"] for r in rows)
    fa = sum(r["false_alarms"] for r in rows)
    rate = ratio(fa, hours) if a.mode == "pdnet" else avg(r["rate_h"] for r in rows)
    total = row("TOTAL", hits, n, fa, hours, rate, avg(r["auc"] for r in rows))
    total["patient_mean_sensitivity"] = avg(r["sensitivity"] for r in rows)
    note = "pooled event FAR" if a.mode == "pdnet" else "mean of patient mean fold rates"
    print(a.mode, status, root)
    print("Sn=event sensitivity; AUC=mean of valid fold AUCs per patient; rate=" + note)
    for r in rows + [total]:
        show(r)
    if n:
        print(f"Mean patient Sn={total['patient_mean_sensitivity']:.2%}")
    if a.save:
        with a.save.open("x", encoding="utf8") as f:
            json.dump(dict(mode=a.mode, status=status, rate_definition=note, root=str(root),
                           overall=total, patients=rows), f, indent=2, allow_nan=False)
        print("Saved", a.save)


if __name__ == "__main__":
    main()
