#!/usr/bin/env python
"""Two-stage (prediction + detection) evaluation on a continuous holdout.

Stage 1: 30 s pre-ictal probability (existing model).
Stage 2: 5 s ictal detector (leave-one-patient-out trained).
A seizure counts as two-stage detected if stage 1 warns inside its
pre-ictal window AND stage 2 detects inside the seizure.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from eval_event import alarm_episodes, load_model, predict_batch, time_in_warning
from train import SimpleCNN, FS

STAGE1_WIN_SEC = 30
STAGE2_WIN_SEC = 5
STEP_SEC = 5


def load_detector(path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model = SimpleCNN(n_ch=18).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, float(checkpoint.get("window_sec", STAGE2_WIN_SEC))


@torch.no_grad()
def stream_two(meta, data_dir, pred_model, mean, std, window_norm,
               det_model, det_win_sec, start, end, device, batch_size=128):
    times, p1s, p2s = [], [], []
    win1 = STAGE1_WIN_SEC * FS
    win2 = int(det_win_sec * FS)
    step = STEP_SEC * FS
    mean_t = torch.as_tensor(mean, dtype=torch.float32,
                             device=device).view(1, -1, 1)
    std_t = torch.as_tensor(std, dtype=torch.float32,
                            device=device).view(1, -1, 1)
    covered = 0.0

    def flush(batch1, batch2, batch_t):
        if not batch1:
            return
        x1 = torch.from_numpy(np.stack(batch1)).to(device)
        x2 = torch.from_numpy(np.stack(batch2)).to(device)
        if window_norm:
            x1 = (x1 - x1.mean(dim=-1, keepdim=True)) / \
                x1.std(dim=-1, keepdim=True).clamp_min(1e-6)
        else:
            x1 = (x1 - mean_t) / std_t
        x1 = torch.clamp(x1, -10.0, 10.0)
        x2 = (x2 - x2.mean(dim=-1, keepdim=True)) / \
            x2.std(dim=-1, keepdim=True).clamp_min(1e-6)
        x2 = torch.clamp(x2, -10.0, 10.0)
        q1, _ = predict_batch(pred_model, x1, 1)
        q2, _ = predict_batch(det_model, x2, 1)
        times.extend(batch_t)
        p1s.extend(q1.tolist())
        p2s.extend(q2.tolist())

    for f in meta["files"]:
        file_start = f["offset"]
        file_end = file_start + f["duration"]
        lo, hi = max(file_start, start), min(file_end, end)
        if hi - lo < STAGE1_WIN_SEC:
            continue
        covered += hi - lo
        arr = np.load(data_dir / f"{Path(f['file']).stem}.npy", mmap_mode="r")
        first = max(win1, int(np.ceil((lo - file_start) * FS / step)) * step)
        last = min(arr.shape[1], int(np.floor((hi - file_start) * FS)))
        batch1, batch2, batch_t = [], [], []
        for idx in range(first, last + 1, step):
            u = file_start + idx / FS
            if u < lo or u > hi:
                continue
            batch1.append(np.asarray(arr[:, idx - win1:idx], dtype=np.float32))
            batch2.append(np.asarray(arr[:, idx - win2:idx], dtype=np.float32))
            batch_t.append(u)
            if len(batch1) >= batch_size:
                flush(batch1, batch2, batch_t)
                batch1, batch2, batch_t = [], [], []
        flush(batch1, batch2, batch_t)

    return (np.asarray(times), np.asarray(p1s), np.asarray(p2s), covered)


def seizure_detections(times, p2, seizures, tau2):
    results = []
    for onset, offset in seizures:
        mask = (times >= onset) & (times <= offset) & (p2 >= tau2)
        if mask.any():
            first = float(times[mask].min())
            results.append({"onset": float(onset), "detected": True,
                            "delay_sec": float(first - onset)})
        else:
            results.append({"onset": float(onset), "detected": False,
                            "delay_sec": None})
    return results


def evaluate_pair(times, p1, p2, seizures, tau1, tau2, sop, sph, hours,
                  merge_gap):
    mask1 = p1 >= tau1
    episodes = alarm_episodes(times, mask1, merge_gap)
    detections = seizure_detections(times, p2, seizures, tau2)

    per_seizure = []
    for (onset, offset), det in zip(seizures, detections):
        pre = (times >= onset - sop) & (times < onset - sph)
        warned = bool(np.any(mask1 & pre))
        per_seizure.append({
            "onset_sec": float(onset),
            "warned": warned,
            "detected": det["detected"],
            "two_stage": bool(warned and det["detected"]),
            "delay_sec": det["delay_sec"],
        })

    true_episode = [False] * len(episodes)
    for (onset, _), det in zip(seizures, detections):
        if not det["detected"]:
            continue
        pre = (times >= onset - sop) & (times < onset - sph)
        for k, (a, b) in enumerate(episodes):
            overlap = pre & mask1 & (times >= a) & (times <= b)
            if np.any(overlap):
                true_episode[k] = True

    false_episodes = sum(1 for flag in true_episode if not flag)
    sensitivity = sum(x["two_stage"] for x in per_seizure) / len(per_seizure)
    detection_rate = sum(x["detected"] for x in per_seizure) / len(per_seizure)
    delays = [x["delay_sec"] for x in per_seizure if x["delay_sec"] is not None]
    twi = time_in_warning(times, mask1, STAGE1_WIN_SEC) / (hours * 3600)
    return {
        "tau1": float(tau1),
        "tau2": float(tau2),
        "two_stage_sensitivity": float(sensitivity),
        "detection_rate": float(detection_rate),
        "far_per_hour": float(false_episodes / hours if hours > 0 else 0.0),
        "false_warning_episodes": int(false_episodes),
        "warning_episodes": int(len(episodes)),
        "twi": float(twi),
        "median_delay_sec": float(np.median(delays)) if delays else None,
        "per_seizure": per_seizure,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient", default="chb01")
    parser.add_argument("--data", default=None)
    parser.add_argument("--run", required=True,
                        help="stage-1 prediction run directory")
    parser.add_argument("--checkpoint", default="last.pt")
    parser.add_argument("--detector", default=None,
                        help="stage-2 detector checkpoint; defaults to detectors/detector_<patient>_best.pt")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--merge-gap", type=float, default=60.0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = (Path(args.data).expanduser() if args.data
                else Path.home() / "simulation" / "epilepsy" / args.patient)
    run_dir = Path(args.run).expanduser()
    detector_path = (Path(args.detector).expanduser() if args.detector
                     else Path.home() / "simulation" / "epilepsy" / "detectors"
                     / f"detector_{args.patient}_best.pt")
    if not detector_path.exists():
        raise SystemExit(f"detector not found: {detector_path}")

    meta = json.loads((data_dir / "meta.json").read_text())
    start = meta.get("holdout_start")
    if start is None:
        raise SystemExit("meta.json has no holdout_start")
    end = meta["total_duration"]
    sop = float(meta["sop_sec"])
    sph = float(meta["sph_sec"])

    seizures = sorted(
        (f["offset"] + s, f["offset"] + e)
        for f in meta["files"] for s, e in f["seizures"])
    split_ids = meta.get("seizure_splits")
    if split_ids is None:
        raise SystemExit("no seizure splits in meta.json")
    test_seizures = [se for se, sid in zip(seizures, split_ids) if sid == 2]
    test_seizures = [se for se in test_seizures if start - 1 <= se[0] <= end]
    if not test_seizures:
        raise SystemExit("no test seizures inside the holdout")

    pred_model, mean, std, model_type, window_norm = load_model(
        run_dir, args.checkpoint, device)
    det_model, det_win = load_detector(detector_path, device)
    print(f"patient: {args.patient} | stage1: {model_type} | "
          f"window_norm: {window_norm} | detector: {detector_path.name} "
          f"({det_win:.0f} s) | device: {device}")

    times, p1, p2, covered = stream_two(
        meta, data_dir, pred_model, mean, std, window_norm,
        det_model, det_win, start, end, device, args.batch_size)
    hours = covered / 3600
    print(f"holdout: {start / 3600:.2f} h -> {end / 3600:.2f} h | "
          f"test seizures: {len(test_seizures)} | streamed {len(times)} points "
          f"| covered {hours:.2f} h")

    thresholds = np.round(np.arange(0.05, 1.0, 0.05), 2)

    print("\n===== stage-2 detection only =====")
    print(f"{'tau2':>5} {'detected':>9} {'median_delay':>13}")
    for tau2 in thresholds:
        dets = seizure_detections(times, p2, test_seizures, tau2)
        delays = [d["delay_sec"] for d in dets if d["detected"]]
        median = f"{np.median(delays):.1f}s" if delays else "-"
        print(f"{tau2:5.2f} {sum(d['detected'] for d in dets):>5}/{len(dets):<3} "
              f"{median:>13}")

    results = []
    for tau1 in thresholds:
        for tau2 in thresholds:
            results.append(evaluate_pair(
                times, p1, p2, test_seizures, tau1, tau2, sop, sph, hours,
                args.merge_gap))

    results.sort(key=lambda r: (-r["two_stage_sensitivity"],
                                r["far_per_hour"], r["twi"]))
    print("\n===== top two-stage operating points =====")
    print(f"{'tau1':>5} {'tau2':>5} {'sens':>5} {'det':>5} {'FAR/h':>7} "
          f"{'TWI':>6} {'delay':>8}")
    for r in results[:12]:
        delay = "-" if r["median_delay_sec"] is None else f"{r['median_delay_sec']:.0f}s"
        print(f"{r['tau1']:5.2f} {r['tau2']:5.2f} "
              f"{r['two_stage_sensitivity']:5.2f} "
              f"{r['detection_rate']:5.2f} {r['far_per_hour']:7.2f} "
              f"{r['twi'] * 100:5.1f}% {delay:>8}")

    best = results[0]
    print("\n===== best two-stage point =====")
    print(f"tau1={best['tau1']:.2f} tau2={best['tau2']:.2f} | "
          f"sens={best['two_stage_sensitivity']:.2f} "
          f"FAR/h={best['far_per_hour']:.2f} TWI={best['twi'] * 100:.1f}%")
    for d in best["per_seizure"]:
        delay = "-" if d["delay_sec"] is None else f"{d['delay_sec']:.0f}s"
        print(f"  seizure @ {d['onset_sec'] / 3600:.2f} h: "
              f"warned={d['warned']} detected={d['detected']} delay={delay}")

    output = {
        "patient": args.patient,
        "run_dir": str(run_dir),
        "detector": str(detector_path),
        "holdout_start_sec": float(start),
        "holdout_end_sec": float(end),
        "covered_hours": float(hours),
        "sop_sec": sop,
        "sph_sec": sph,
        "stage1_window_sec": STAGE1_WIN_SEC,
        "stage2_window_sec": det_win,
        "best": best,
        "top": results[:50],
    }
    out_path = run_dir / "twostage_metrics.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"\nsaved: {out_path}")


if __name__ == "__main__":
    main()
