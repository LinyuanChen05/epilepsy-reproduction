"""Read-only, matched A3 vs V2 comparison. No EEG, training or threshold search."""
import argparse
import csv
import json
from pathlib import Path
from collections import Counter
from statistics import median
import numpy as np

BASE = Path.home() / "simulation/epilepsy_repro_full"


def load(f):
    return json.loads(f.read_text(encoding="utf-8-sig"))


def require(ok, why):
    if not ok:
        raise ValueError(str(why))


def records(f):
    with f.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return row["patient"], int(row["fold"])


def event_key(row):
    return (*key(row), row["file"], float(row["onset_sec"]))


def describe(arm, folds, events):
    n = len(events)
    hits = {event_key(e) for e in events if e["adaptive"] not in ("", None)}
    total = lambda name: sum(float(r[name]) for r in folds)
    require(len({event_key(e) for e in events}) == n == total("events")
            and len(hits) == total("adaptive"), arm)
    hours = total("inter_hours")
    far = f"{total('fa')/hours:.4f}/h" if hours else "--"
    print(f"{arm:8} 5min={total('fixed'):.0f}/{n} adaptive={len(hits)}/{n} "
          f"Sn={len(hits)/n:.2%} FA={total('fa'):.0f} FAR={far} "
          f"warning={total('warning_adaptive')/total('seconds'):.2%} inter={hours:.2f}h")
    return hits


def segments(times, mask):
    edges = np.diff(np.r_[0,mask.astype(int),0])
    a, b = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return times[a], b-a


def audit(folder, result):
    with np.load(folder / "scores.npz",allow_pickle=False) as z:
        files = z["files"].tolist()
        t,ids,y,p,d = [z[k] for k in ("local_sec","file_index","labels","pred","det_class")]
    require(files == result["files"]["test"] and np.isfinite(p).all(),folder)
    negatives = y == 0
    counts = Counter(neg=int(negatives.sum()), high=int((negatives & (p >= .5)).sum()),
                     pos=int((y==1).sum()), pos_high=int(((y==1) & (p>=.5)).sum()))
    for j,name in enumerate(files):
        ix = ids == j
        times = t[ix]
        require(np.array_equal(times,2*np.arange(1,len(times)+1)),folder)
        detected = (d[ix]>=4)&(d[ix]<=6)
        starts, lengths = segments(times,detected)
        matched = np.zeros(len(starts),bool)
        seizure = np.zeros(len(times),bool)
        for a,b in result["_events"][name]:
            matched |= (starts >= a)&(starts < b)
            seizure |= (times >= a)&(times < b)
        counts["fa"] += int((~matched).sum())
        counts["one"] += int((lengths[~matched]==1).sum())
        counts["nonictal"] += int((~seizure).sum())
        counts["active"] += int((detected & ~seizure).sum())
        for arm in ("fixed050","validation"):
            r = result[arm]
            vote = np.zeros(len(times),bool)
            if len(times)>=15:
                mask = p[ix].astype(float)>=r["info"]["threshold"]
                vote[14:] = np.convolve(mask.astype(int),np.ones(15,dtype=int),"valid")>=9
            pred_starts,_ = segments(times,vote)
            require(pred_starts.tolist()==r["alarms"][name],f"{folder}: {arm} alarms disagree")
    require(counts["fa"] == result["detection"]["fa"], f"{folder}: detection FA mismatch")
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs",type=Path,default=BASE/"pdnet_route_a_joint_01")
    ap.add_argument("--sop",type=Path,default=BASE/"pdnet_route_a_sop/v2_20261214_025635_484917")
    args=ap.parse_args()
    configs, data = {}, {}
    for arm in ("paper","inverse"):
        run = args.runs/arm
        cfg = load(run/"experiment.json")
        configs[arm] = cfg
        require(cfg["alpha"] == arm,arm)
        done = {}
        for path in cfg["folds"]:
            folder = run/path
            if (folder/"result.json").is_file():
                r = load(folder/"result.json")
                require(path == f"{r['patient']}/fold_{r['fold']:02d}",path)
                done[key(r)] = (folder,r)
        print(f"{arm}: {len(done)}/{len(cfg['folds'])} complete")
        if len(done)<len(cfg["folds"]):
            print("Pending:",[f for f in cfg["folds"] if not (run/f/"result.json").is_file()])
        data[arm] = done
    for name in ("root","v2","protocol","scope","epochs","batch_size","patience"):
        require(configs["paper"][name]==configs["inverse"][name],name+" differs")
    common = sorted(set(data["paper"]) & set(data["inverse"]))
    require(common,"No completed pairs")
    summary = load(args.sop/"summary.json")
    require(summary["protocol"]==cfg["protocol"] and
            Path(summary["source"]).resolve()==Path(cfg["v2"]).resolve(),"Wrong V2 report")
    folds, events = [records(args.sop/f) for f in ("folds.csv","events.csv")]
    print(f"Common folds: {len(common)}. Only these folds enter all comparisons.")
    meta = {}
    for pat,fold in common:
        if pat not in meta:
            meta[pat]={Path(f["file"]).stem+".npy":f["seizures"]
                       for f in load(Path(cfg["root"])/pat/"meta.json")["files"]}
        r2 = load(Path(cfg["v2"])/pat/f"fold_{fold:02d}"/"metrics.json")
        for arm in data:
            _,r=data[arm][pat,fold]
            require(r["files"]==r2["files"],"V2 split mismatch")
            r["_events"]={}
            for name in r["files"]["test"]:
                merged=[]
                for a,b in sorted(meta[pat][name]):
                    if merged and a-merged[-1][1] < 1800:
                        merged[-1][1]=max(merged[-1][1],b)
                    else:
                        merged.append([a,b])
                r["_events"][name]=merged
    for label,v2label in (("fixed050","fixed050"),("validation","saved")):
        print("\n"+label)
        fs = [r for r in folds if r["arm"]==v2label and key(r) in common]
        es = [r for r in events if r["arm"]==v2label and key(r) in common]
        require(len(fs)==len(common) and {key(f) for f in fs}==set(common),"Missing V2 rows")
        original = describe("V2",fs,es)
        for arm in data:
            rows = [data[arm][k][1][label] for k in common]
            ae = [e for r in rows for e in r["events"]]
            require({event_key(e) for e in es}=={event_key(e) for e in ae},"Event mismatch")
            hits = describe(arm,[r["info"] for r in rows],ae)
            print(f"         vs V2: gained {len(hits-original)} lost {len(original-hits)}")
    print("\nDetector diagnostic, unchanged decision rule:")
    for arm in data:
        c=Counter()
        epochs=[]
        for k in common:
            folder,r = data[arm][k]
            c.update(audit(folder,r))
            epochs.append(r["fit"]["best_epoch"])
        ratio=lambda a,b: f"{c[a]/c[b]:.2%}" if c[b] else "--"
        print(f"{arm}: median selected epoch={median(epochs)}, epoch 1={epochs.count(1)}/{len(epochs)}")
        print(f"  P>=0.5: preictal={ratio('pos_high','pos')} interictal={ratio('high','neg')}")
        print(f"  single-window false detections={c['one']}/{c['fa']} ({ratio('one','fa')})"
              f" nonictal detector-positive time={ratio('active','nonictal')}")


if __name__=="__main__":
    main()
