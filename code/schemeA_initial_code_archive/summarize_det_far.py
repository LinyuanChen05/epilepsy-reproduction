#!/usr/bin/env python
"""Event-level detection FAR from saved PDNet detection probabilities.

Groups consecutive ictal-class (4/5/6) windows into detection events,
optionally merges events separated by a short refractory gap, and counts
false events on non-ictal hours.  The old window-level FAR is retained as
a reference; it is not the paper's event-level FAR.
"""
import argparse
import glob
import json
import math
from pathlib import Path

import numpy as np


def group_events(times, pos, event_gap, refractory):
    raw = []
    cur = []
    for t, p in zip(times.tolist(), pos.tolist()):
        if not p:
            continue
        if cur and float(t) - cur[-1] <= event_gap:
            cur.append(float(t))
        else:
            if cur:
                raw.append((cur[0], cur[-1]))
            cur = [float(t)]
    if cur:
        raw.append((cur[0], cur[-1]))
    merged = []
    for start, end in raw:
        if merged and start - merged[-1][1] < refractory:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def evaluate_fold(root, name, fold, args):
    k = int(fold["heldout"])
    z = np.load(root / f"pdnet_{name}_sz{k:02d}_probs.npz")
    times = np.asarray(z["times"], dtype=float)
    det = np.asarray(z["det"], dtype=float)
    ictal = np.asarray(z["is_ictal"], dtype=bool)
    cls = det.argmax(axis=1)
    pos = (cls >= 4) & (cls <= 6)
    events = group_events(times, pos, args.event_gap, args.refractory)

    nonictal_hours = float(np.sum(~ictal)) * 2.0 / 3600.0
    false_events = 0
    true_events = 0
    event_success = False
    event_latency = float("nan")
    onset = float(fold["onset"])
    end = float(fold["end"])
    for start, finish in events:
        in_event = (times >= start) & (times <= finish)
        is_true = bool(np.any(ictal & in_event))
        if is_true:
            true_events += 1
        else:
            false_events += 1
        if not event_success and start <= end and finish >= onset:
            event_success = True
            event_latency = max(0.0, start - onset)

    window_false = int(np.sum(pos & ~ictal))
    window_far = (window_false / nonictal_hours
                  if nonictal_hours > 0 else float("nan"))
    event_far = (false_events / nonictal_hours
                 if nonictal_hours > 0 else float("nan"))
    return {
        "heldout": k,
        "event_count": len(events),
        "true_events": true_events,
        "false_events": false_events,
        "nonictal_hours": nonictal_hours,
        "event_far": event_far,
        "window_false": window_false,
        "window_far": window_far,
        "event_success": bool(event_success),
        "event_latency": event_latency,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet_runs")
    ap.add_argument("--out", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet_detection_far.json")
    ap.add_argument("--event-gap", type=float, default=2.0,
                    help="merge consecutive detection windows within this gap")
    ap.add_argument("--refractory", type=float, default=30.0,
                    help="merge detection events separated by less than this")
    args = ap.parse_args()

    patients = []
    all_folds = []
    for pf in sorted(glob.glob(str(args.root / "patient_chb*.json"))):
        meta = json.loads(Path(pf).read_text())
        name = meta["patient"]
        rows = [evaluate_fold(args.root, name, f, args)
                for f in meta["folds"]]
        all_folds.extend(rows)
        false = sum(r["false_events"] for r in rows)
        hours = sum(r["nonictal_hours"] for r in rows)
        wfalse = sum(r["window_false"] for r in rows)
        rec = {
            "patient": name,
            "folds": len(rows),
            "event_false": false,
            "nonictal_hours": hours,
            "event_far": false / hours if hours > 0 else float("nan"),
            "window_false": wfalse,
            "window_far": wfalse / hours if hours > 0 else float("nan"),
            "event_sn": sum(r["event_success"] for r in rows) / len(rows),
            "event_latency": float(np.nanmean(
                [r["event_latency"] for r in rows
                 if not math.isnan(r["event_latency"])]))
            if any(not math.isnan(r["event_latency"]) for r in rows)
            else float("nan"),
            "folds_detail": rows,
        }
        patients.append(rec)
        print(f"{name}: folds={len(rows)} "
              f"eventFA={false} eventFAR={rec['event_far']:.4f}/h "
              f"windowFAR={rec['window_far']:.4f}/h", flush=True)

    false = sum(r["false_events"] for r in all_folds)
    hours = sum(r["nonictal_hours"] for r in all_folds)
    wfalse = sum(r["window_false"] for r in all_folds)
    n = len(all_folds)
    out = {
        "patients": patients,
        "overall": {
            "folds": n,
            "event_false": false,
            "nonictal_hours": hours,
            "event_far": false / hours if hours > 0 else float("nan"),
            "window_false": wfalse,
            "window_far": wfalse / hours if hours > 0 else float("nan"),
            "event_sn": sum(r["event_success"] for r in all_folds) / n
            if n else float("nan"),
            "event_latency": float(np.nanmean(
                [r["event_latency"] for r in all_folds
                 if not math.isnan(r["event_latency"])]))
            if any(not math.isnan(r["event_latency"]) for r in all_folds)
            else float("nan"),
        },
    }
    Path(args.out).write_text(json.dumps(out, indent=2))
    print("\n============ DETECTION FAR ============")
    print(f"folds={n} eventFAR={out['overall']['event_far']:.4f}/h "
          f"windowFAR={out['overall']['window_far']:.4f}/h "
          f"eventSn={out['overall']['event_sn']*100:.2f}% "
          f"lat={out['overall']['event_latency']:.2f}s")
    print("saved:", args.out)


if __name__ == "__main__":
    main()
