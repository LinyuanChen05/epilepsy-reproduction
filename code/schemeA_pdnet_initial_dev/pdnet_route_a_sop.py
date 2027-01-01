"""Route A, phase 1: matched fixed/adaptive SOP evaluation. No fitting.
Place beside PDNet_Server_01/pdnet_prediction.py. Legacy mode reads NumPy only.
"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import mean, median
from types import SimpleNamespace

import numpy as np


BASE = Path.home() / "simulation/epilepsy_repro_full"
LIMIT = 3600.
FIXED = 300.


def check(ok, message):
    if not ok:
        raise ValueError(str(message))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def csv_out(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def match(times, onsets, sop):
    """First unused alarm in [onset-SOP, onset), chronological one-to-one matching."""
    times = np.asarray(times, dtype=float)
    available = np.ones(len(times), dtype=bool)
    results = []
    for onset in onsets:
        candidates = np.flatnonzero(available & (times >= onset-sop) & (times < onset))
        lead = None
        if candidates.size:
            ix = candidates[0]
            available[ix] = False
            lead = float(onset-times[ix])
        results.append(lead)
    return results


def exposure(times, duration, sop):
    """Operational warning coverage: union of all [alarm,alarm+SOP) within an EDF."""
    covered = end = 0.
    for t in times:
        right = min(duration, t+sop)
        covered += max(0., right-max(end, t))
        end = max(end, right)
    return float(covered)


def alarm_sets(v2, records, scores, threshold):
    check(sum(len(r.y) for r in records) == len(scores) and np.isfinite(scores).all(),
          "Invalid prediction array")
    offset = 0
    result = {}
    for r in records:
        end = offset + len(r.y)
        v = v2.votes(scores[offset:end], 9, 15)
        idx, _ = v2.alarm_indices(v, threshold)
        result[r.path.name] = r.times[idx].tolist()
        offset = end
    return result


def calibrate_sop(train, alarms):
    # Reference convention: search up to one hour before each training event.
    # If there is no matching alarm, keep that event in coverage statistics.
    examples = []
    for r in train:
        starts = [a for a, _ in r.events]
        leads = match(alarms[r.path.name], starts, LIMIT)
        examples.extend(dict(file=r.path.name, onset=a, lead=lead)
                        for a, lead in zip(starts, leads))
    leads = [e["lead"] for e in examples if e["lead"] is not None]
    return (min(LIMIT, mean(leads)) if leads else None), examples


def compare(patient, fold, arm, threshold, apt, test, alarms, ntrain, nhit):
    # Undefined APT: retain baseline rather than awarding a 60 min tolerance.
    # Also show the old 60 min fallback and the unconditional 60 min reference.
    sop = FIXED if apt is None else apt
    info = dict(patient=patient, fold=fold, arm=arm, threshold=threshold,
                training_events=ntrain, training_hits=nhit, apt_sec=apt,
                sop_sec=sop, fallback=apt is None, inter_hours=0., fa=0,
                seconds=0., warning_fixed=0., warning_adaptive=0., warning_60=0.)
    events = []
    for r in test:
        name = r.path.name
        times = alarms[name]
        onsets = [a for a, _ in r.events]
        seconds = len(r.y)*2
        info["seconds"] += seconds
        info["inter_hours"] += r.negative / 1800
        info["fa"] += sum(int(r.y[int(t/2)-1] == 0) for t in times)
        leads = {}
        for tag, width in (("fixed", FIXED), ("adaptive", sop), ("60", LIMIT)):
            leads[tag] = match(times, onsets, width)
            info["warning_"+tag] += exposure(times, seconds, width)
        for j, onset in enumerate(onsets):
            events.append(dict(patient=patient, fold=fold, arm=arm, file=name, onset_sec=onset,
                               threshold=threshold, apt_sec=apt, sop_sec=sop,
                               full_context=onset-sop >= 30, fallback=apt is None,
                               fixed=leads["fixed"][j], adaptive=leads["adaptive"][j],
                               max60=leads["60"][j],
                               old_fallback=leads["60" if apt is None else "adaptive"][j]))
    info["events"] = len(events)
    for mode in ("fixed", "adaptive", "max60", "old_fallback"):
        info[mode] = sum(x[mode] is not None for x in events)
    return info, events


def run_v2(args, dest):
    import torch
    import pdnet_prediction as v2
    root = args.v2
    meta, baseline = read(root / "config.json"), read(root / "summary.json")
    cfg = SimpleNamespace(**meta["protocol"])
    check(baseline["complete"] and not meta["audit"], "Need completed V2 run")
    check((cfg.k, cfg.n, cfg.sop_sec, cfg.sph_sec) == (9, 15, 300, 0),
          "Expected V2 with 9/15, 300 s SOP and 0 s SPH")
    cache = args.cache or Path(meta["root"])
    device = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"V2 inference only | {device} | cache={cache} | output={dest}", flush=True)
    folds, events, training = [], [], []
    names = meta["patients"] if args.patients == "all" else list(dict.fromkeys(args.patients.split(",")))
    check(names and set(names) <= set(meta["patients"]), "Unknown V2 patient")
    for patient in names:
        rec, scale = v2.load_records(cache / patient, cfg)
        files = {r.path.name: r for r in rec}
        paths = sorted((root / patient).glob("fold_*/metrics.json"))
        ref = baseline["by_patient"][patient]
        check(len(paths) == ref["folds"] > 0, f"Missing folds for {patient}")
        seen = set()
        for path in paths:
            saved = read(path)
            split = saved["files"]
            group = [split[g] for g in ("train", "validation", "test")]
            flat = sum(group, [])
            check(len(flat) == len(set(flat)) and set(flat) == set(files),
                  f"EDF overlap or changed cache in {path}")
            check(not seen.intersection(split["test"]), f"Repeated test EDF: {path}")
            seen.update(split["test"])
            fold = int(path.parent.name[5:])
            ck = torch.load(path.parent / "model.pt", map_location="cpu", weights_only=True)
            check(saved["protocol"] == ck["protocol"] == meta["protocol"] and
                  saved["patient"] == ck["patient"] == patient and saved["fold"] == ck["fold"] == fold
                  and ck["threshold"] == saved["threshold"] and ck["scale"] == scale
                  and ck["channels"] == v2.CHANNELS and ck["fs"] == v2.FS, path)
            # Only seizure-containing TRAINING EDFs are needed. Each EDF resets voting.
            tr = [files[f] for f in split["train"] if files[f].events]
            check(tr, f"No training seizures: {path}")
            net = v2.PDNetPrediction()
            net.load_state_dict(ck["state"])
            net.to(device).eval()
            batches = SimpleNamespace(batch_size=args.batch, workers=0)
            trp = v2.predict(net, v2.loader(v2.Windows(tr, scale), batches, device), device)
            locked = {}
            for arm, th in (("saved", ck["threshold"]), ("fixed050", .5)):
                apt, examples = calibrate_sop(tr, alarm_sets(v2, tr, trp, th))
                locked[arm] = th, apt, examples
                training.extend(dict(patient=patient, fold=fold, arm=arm, **e) for e in examples)
            # Only after both SOPs are determined, open the held-out test probabilities.
            test = [files[f] for f in split["test"]]
            with np.load(path.parent / "scores.npz", allow_pickle=False) as z:
                tp = z["pred"]
                check(z["files"].tolist() == split["test"] and
                      np.array_equal(z["labels"], np.concatenate([r.y for r in test])) and
                      np.array_equal(z["local_sec"], np.concatenate([r.times for r in test])) and
                      np.array_equal(z["file_index"], np.repeat(np.arange(len(test)), [len(r.y) for r in test])),
                      f"Score/cache mismatch: {path}")
            for arm, (th, apt, examples) in locked.items():
                alarms = alarm_sets(v2, test, tp, th)
                info, details = compare(patient, fold, arm, th, apt, test, alarms,
                                        len(examples), sum(e["lead"] is not None for e in examples))
                if arm == "saved":
                    old = saved["test"]
                    check(alarms == {r["file"]: r["seconds"] for r in old["alarms"]} and
                          [(r["file"], r["onset_sec"], r["fixed"]) for r in details] ==
                          [(r["file"], r["onset_sec"], r["lead_sec"]) for r in old["details"]] and
                          info["fa"] == old["false_alarms"] and abs(info["inter_hours"]-old["inter_hours"]) < 1e-6,
                          f"V2 baseline not reproduced: {path}")
                folds.append(info)
                events.extend(details)
        check(seen == set(files), f"Test coverage mismatch: {patient}")
        used = [f for f in folds if f["patient"] == patient and f["arm"] == "saved"]
        check(sum(f["events"] for f in used) == ref["events"] and
              sum(f["fixed"] for f in used) == ref["hits"] and
              sum(f["fa"] for f in used) == ref["false_alarms"], patient)
        print(f"{patient}: {len(paths)} folds, baseline verified", flush=True)
    csv_out(dest / "training_leads.csv", training)
    csv_out(dest / "folds.csv", folds)
    csv_out(dest / "events.csv", events)
    results = {}
    for arm in ("saved", "fixed050"):
        af = [f for f in folds if f["arm"] == arm]
        ae = [e for e in events if e["arm"] == arm]
        print(f"\n=== {arm} | patient: 5min -> APT (events) | no-APT folds ===")
        for patient in names:
            pf = [f for f in af if f["patient"] == patient]
            print(f"{patient}: {sum(f['fixed'] for f in pf)} -> {sum(f['adaptive'] for f in pf)}"
                  f" / {sum(f['events'] for f in pf)} | {sum(f['fallback'] for f in pf)}/{len(pf)}")
        results[arm] = summarize(af, ae)
    dump(dest / "summary.json", dict(protocol=meta["protocol"], patients=names, source=str(root),
                                     results=results, fallback_sec=FIXED, cap_sec=LIMIT))


def summarize(folds, events):
    count = len(events)
    valid = [f for f in folds if not f["fallback"]]
    patients = sorted({f["patient"] for f in folds})
    stats = {}
    for tag, warning in (("fixed", "fixed"), ("adaptive", "adaptive"), ("max60", "60")):
        hits = [e for e in events if e[tag] is not None]
        leads = [e[tag] for e in hits]
        macro = mean(mean(e[tag] is not None for e in events if e["patient"] == p) for p in patients)
        total_time = sum(f["seconds"] for f in folds)
        coverage = sum(f["warning_"+warning] for f in folds)/total_time
        stats[tag] = dict(hits=len(hits), events=count, sensitivity=len(hits)/count, macro_sn=macro,
                          median_lead_sec=median(leads) if leads else None,
                          matched_lead_fraction=sum(leads)/total_time,
                          all_warning_fraction=coverage)
        print(f"{tag:9s} {len(hits)}/{count} Sn={len(hits)/count:.2%} patientMean={macro:.2%}"
              f" medianLeadSec={stats[tag]['median_lead_sec']} allWarning={coverage:.2%}"
              f" matchedLead={sum(leads)/total_time:.2%}")
    hours = sum(f["inter_hours"] for f in folds)
    fa = sum(f["fa"] for f in folds)
    gains = sum(e["adaptive"] is not None and e["fixed"] is None for e in events)
    losses = sum(e["adaptive"] is None and e["fixed"] is not None for e in events)
    apt_med = median(f["apt_sec"] for f in valid) if valid else None
    stats.update(folds=len(folds), gained=gains, lost=losses, inter_hours=hours,
                 false_alarms=fa, far_h=fa/hours if hours else None, median_apt_sec=apt_med,
                 no_apt_folds=len(folds)-len(valid), fallback_events=sum(e["fallback"] for e in events),
                 incomplete_context=sum(not e["full_context"] for e in events),
                 old_fallback_hits=sum(e["old_fallback"] is not None for e in events))
    print(f"+{gains} -{losses} | medianAPTsec={apt_med} | noAPT={stats['no_apt_folds']}/{len(folds)}"
          f" ({stats['fallback_events']} events) | incompleteHistory={stats['incomplete_context']}/{count}")
    print(f"Same interictal FA={fa} hours={hours:.2f} FAR/h={stats['far_h']}"
          f" | if no APT falls back to 60min: {stats['old_fallback_hits']}/{count}")
    return stats


def legacy(args, dest):
    """Historical audit only. Legacy inference uses a whole-patient timeline and
    overlapping positive voting windows. Do not pool its FAR with independent V2."""
    results = []
    for path in sorted(args.legacy.glob("patient_chb*.json")):
        raw = read(path)
        name = raw["patient"]
        folds = raw["folds"]
        for f in folds:
            ix, onset = f["heldout"], f["onset"]
            file = args.legacy / f"pdnet_{name}_sz{ix:02d}_probs.npz"
            with np.load(file, allow_pickle=False) as z:
                t, p = z["times"], z["pred"]
            check(len(t) == len(p) and np.isfinite(p).all() and len(t) >= 15, file)
            voted = np.convolve((p >= .5).astype(int), np.ones(15, dtype=int), "valid") >= 9
            alarms = t[14:][voted]
            leads = []
            for g in folds:
                if g["heldout"] == ix:
                    continue
                a = g["onset"]
                z = alarms[(alarms >= a-LIMIT) & (alarms < a)]
                if z.size:
                    leads.append(float(a-z[0]))
            apt = mean(leads) if leads else LIMIT
            fixed = match(alarms, [onset], FIXED)[0]
            adaptive = match(alarms, [onset], apt)[0]
            check(abs(apt-f["sop"]) < 1e-5 and (adaptive is not None) == f["predicted"],
                  f"Legacy replay mismatch, expected original 0.5 main run: {file}")
            results.append(dict(patient=name, fold=ix, apt_sec=apt, fallback=not leads,
                                fixed_sec=fixed, adaptive_sec=adaptive))
    check(results, f"No original PDNet runs at {args.legacy}")
    csv_out(dest / "legacy.csv", results)
    print("LEGACY ONLY | saved joint-model replay, original overlapping window rule and 60-min fallback")
    print("Not an independent-FAR benchmark. Old timeline may cross EDF boundaries.")
    for tag in ("fixed_sec", "adaptive_sec"):
        n = sum(r[tag] is not None for r in results)
        print(f"{tag} {n}/{len(results)} Sn={n/len(results):.2%}")
    print("Legacy 60min fallback folds:", sum(r["fallback"] for r in results))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v2", type=Path, default=BASE / "pdnet_prediction_01/full")
    ap.add_argument("--cache", type=Path)
    ap.add_argument("--reports", type=Path, default=BASE / "pdnet_route_a_sop")
    ap.add_argument("--patients", default="all")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--legacy-only", action="store_true")
    ap.add_argument("--legacy", type=Path, default=BASE / "pdnet_runs")
    args = ap.parse_args()
    check(args.batch > 0, "Batch size must be positive")
    if args.legacy_only and args.patients != "all":
        ap.error("--patients applies to V2 only")
    prefix = "legacy" if args.legacy_only else "v2"
    dest = args.reports / (prefix + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
    dest.mkdir(parents=True, exist_ok=False)
    if args.legacy_only:
        legacy(args, dest)
    else:
        run_v2(args, dest)
    print("Saved:", dest)


if __name__ == "__main__":
    main()
