#!/usr/bin/env python
"""Event-level evaluation over a continuous pseudo-prospective holdout.

Streams every 30 s / 5 s window in the holdout period, turns window
probabilities into alarm episodes, and reports alarm-based sensitivity,
false alarms per hour, and warning lead time.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from train import MCDropoutCNN, SimpleCNN, WindowDataset

FS = 128
WIN_SEC = 30
STEP_SEC = 5


def load_model(run_dir, checkpoint_name, device):
    checkpoint = torch.load(run_dir / checkpoint_name, map_location=device,
                            weights_only=False)
    model_type = checkpoint.get("model_type", "simplecnn")
    model_class = MCDropoutCNN if model_type == "mc" else SimpleCNN
    model = model_class(n_ch=len(checkpoint["mean"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    mean = np.asarray(checkpoint["mean"], dtype=np.float32)
    std = np.asarray(checkpoint["std"], dtype=np.float32)
    window_norm = bool(checkpoint.get("window_norm", False))
    return model, mean, std, model_type, window_norm


def predict_batch(model, x, mc_samples):
    if mc_samples <= 1:
        with torch.no_grad():
            p = torch.sigmoid(model(x))
        return p.cpu().numpy().ravel(), np.zeros(x.shape[0], dtype=np.float32)

    model.eval()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.train()

    mean = torch.zeros(x.shape[0], device=x.device)
    m2 = torch.zeros_like(mean)
    with torch.no_grad():
        for i in range(mc_samples):
            p = torch.sigmoid(model(x))
            delta = p - mean
            mean = mean + delta / (i + 1)
            m2 = m2 + delta * (p - mean)
    uncertainty = torch.sqrt(torch.clamp(m2 / mc_samples, min=0.0))
    return mean.cpu().numpy(), uncertainty.cpu().numpy()


@torch.no_grad()
def predict_windows(model, data_dir, meta, windows, indices, mean, std,
                    device, mc_samples, batch_size, window_norm=False):
    file_names = [f["file"] for f in meta["files"]]
    dataset = WindowDataset(data_dir, file_names, windows, indices, mean, std,
                            window_norm=window_norm)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=0)
    probs, uncertainties = [], []
    for x, _ in loader:
        x = x.to(device)
        p, u = predict_batch(model, x, mc_samples)
        probs.extend(p.tolist())
        uncertainties.extend(u.tolist())
    return np.asarray(probs), np.asarray(uncertainties)


@torch.no_grad()
def stream_probs(meta, data_dir, model, mean, std, start, end, device,
                 batch_size=256, mc_samples=1, window_norm=False):
    times, probs, uncertainties = [], [], []
    covered = 0.0
    win = WIN_SEC * FS
    step = STEP_SEC * FS
    mean_t = torch.as_tensor(mean, dtype=torch.float32,
                             device=device).view(1, -1, 1)
    std_t = torch.as_tensor(std, dtype=torch.float32,
                            device=device).view(1, -1, 1)

    def flush(batch_x, batch_t):
        if not batch_x:
            return
        x = torch.from_numpy(np.stack(batch_x)).to(device)
        if window_norm:
            x = (x - x.mean(dim=-1, keepdim=True)) / \
                x.std(dim=-1, keepdim=True).clamp_min(1e-6)
        else:
            x = (x - mean_t) / std_t
        x = torch.clamp(x, -10.0, 10.0)
        p, u = predict_batch(model, x, mc_samples)
        times.extend(batch_t)
        probs.extend(p.tolist())
        uncertainties.extend(u.tolist())

    for f in meta["files"]:
        file_start = f["offset"]
        file_end = file_start + f["duration"]
        lo, hi = max(file_start, start), min(file_end, end)
        if hi <= lo + WIN_SEC:
            continue
        covered += hi - lo
        arr = np.load(data_dir / f"{Path(f['file']).stem}.npy", mmap_mode="r")
        first = max(0, int(np.ceil((lo - file_start) * FS / step)) * step)
        batch_x, batch_t = [], []
        for sample in range(first, arr.shape[1] - win + 1, step):
            t = file_start + sample / FS
            if t < lo or t + WIN_SEC > hi:
                continue
            batch_x.append(np.asarray(arr[:, sample:sample + win],
                                      dtype=np.float32))
            batch_t.append(t)
            if len(batch_x) >= batch_size:
                flush(batch_x, batch_t)
                batch_x, batch_t = [], []
        flush(batch_x, batch_t)
    return (np.asarray(times), np.asarray(probs),
            np.asarray(uncertainties), covered)


def alarm_episodes(times, mask, merge_gap):
    indices = np.flatnonzero(mask)
    if len(indices) == 0:
        return []
    episodes = []
    start = last = float(times[indices[0]])
    for j in indices[1:]:
        t = float(times[j])
        if t - last > merge_gap:
            episodes.append((start, last))
            start = t
        last = t
    episodes.append((start, last))
    return episodes


def time_in_warning(times, mask, window_sec):
    intervals = [(float(t), float(t) + window_sec) for t in times[mask]]
    if not intervals:
        return 0.0
    intervals.sort()
    merged_start, merged_end = intervals[0]
    total = 0.0
    for start, end in intervals[1:]:
        if start <= merged_end:
            merged_end = max(merged_end, end)
        else:
            total += merged_end - merged_start
            merged_start, merged_end = start, end
    total += merged_end - merged_start
    return total


def evaluate_threshold(times, probs, threshold, seizures, sop, sph,
                       hours, merge_gap, uncertainties=None, max_std=None):
    mask = probs >= threshold
    if uncertainties is not None and max_std is not None:
        mask &= uncertainties <= max_std
    true_window = np.zeros(len(times), dtype=bool)
    per_seizure = []
    for onset, _ in seizures:
        lo, hi = onset - sop, onset - sph
        in_prediction = (times >= lo) & (times < hi)
        true_window |= in_prediction
        hit = in_prediction & mask
        if hit.any():
            first_alarm = float(times[hit].min())
            per_seizure.append({
                "onset_sec": float(onset),
                "detected": True,
                "lead_sec": float(onset - first_alarm),
            })
        else:
            per_seizure.append({
                "onset_sec": float(onset),
                "detected": False,
                "lead_sec": None,
            })

    episodes = alarm_episodes(times, mask, merge_gap)
    twi_seconds = time_in_warning(times, mask, WIN_SEC)
    twi = twi_seconds / (hours * 3600) if hours > 0 else float("nan")
    durations = [b - a + WIN_SEC for a, b in episodes]
    false_episodes = 0
    for a, b in episodes:
        in_episode = (times >= a - 1e-6) & (times <= b + 1e-6) & mask
        if not np.any(true_window & in_episode):
            false_episodes += 1

    sensitivity = (sum(d["detected"] for d in per_seizure) / len(per_seizure)
                   if per_seizure else float("nan"))
    far = false_episodes / hours if hours > 0 else float("nan")
    return {
        "threshold": float(threshold),
        "sensitivity": float(sensitivity),
        "far_per_hour": float(far),
        "false_episodes": int(false_episodes),
        "episodes": int(len(episodes)),
        "time_in_warning": float(twi),
        "mean_episode_sec": float(np.mean(durations)) if durations else 0.0,
        "max_episode_sec": float(np.max(durations)) if durations else 0.0,
        "per_seizure": per_seizure,
    }


def plot_trace(times, probs, uncertainties, seizures, sop, sph, threshold, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"plot skipped: {exc}")
        return
    fig, ax = plt.subplots(figsize=(14, 4))
    ax.plot(times / 3600, probs, linewidth=0.6, color="#1f77b4")
    if uncertainties is not None and np.any(uncertainties > 0):
        ax.fill_between(times / 3600,
                        np.clip(probs - uncertainties, 0.0, 1.0),
                        np.clip(probs + uncertainties, 0.0, 1.0),
                        color="#1f77b4", alpha=0.2)
    for onset, _ in seizures:
        ax.axvline(onset / 3600, color="red", linewidth=1.2)
        ax.axvspan((onset - sop) / 3600, (onset - sph) / 3600,
                   color="orange", alpha=0.2)
    ax.axhline(threshold, color="gray", linestyle="--", linewidth=0.8)
    ax.set_xlabel("hours from recording start")
    ax.set_ylabel("P(pre-ictal)")
    ax.set_title("Holdout probabilities (red = seizure onset, orange = pre-ictal window)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"saved: {path}")


def pick_balanced(results):
    max_sensitivity = max(r["sensitivity"] for r in results)
    candidates = [r for r in results if r["sensitivity"] == max_sensitivity]
    low_twi = [r for r in candidates if r["time_in_warning"] <= 0.20]
    return (min(low_twi, key=lambda r: r["far_per_hour"]) if low_twi
            else min(candidates, key=lambda r: r["time_in_warning"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient", default="chb01")
    parser.add_argument("--data", default=None)
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--mc-samples", type=int, default=1)
    parser.add_argument("--max-std", type=float, default=None,
                        help="suppress alarms when MC std exceeds this value")
    parser.add_argument("--calibrate", action="store_true",
                        help="pick threshold on validation inter-ictal windows")
    parser.add_argument("--calibrate-twi", type=float, default=0.05,
                        help="target fraction of validation negatives above threshold")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--merge-gap", type=float, default=60.0,
                        help="seconds between windows to merge into one alarm episode")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = (Path(args.data).expanduser() if args.data
                else Path.home() / "simulation" / "epilepsy" / args.patient)
    run_dir = Path(args.run).expanduser()

    meta = json.loads((data_dir / "meta.json").read_text())
    index = np.load(data_dir / "index.npz")["windows"]
    start = meta.get("holdout_start")
    if start is None:
        raise SystemExit("meta.json has no holdout_start; rerun the new data.py first")
    end = meta["total_duration"]

    seizures = sorted(
        (f["offset"] + s, f["offset"] + e)
        for f in meta["files"] for s, e in f["seizures"]
    )
    split_ids = meta.get("seizure_splits")
    if split_ids is None:
        raise SystemExit("no seizure splits in meta.json")
    test_seizures = [se for se, sid in zip(seizures, split_ids) if sid == 2]
    test_seizures = [se for se in test_seizures if start - 1 <= se[0] <= end]
    if not test_seizures:
        raise SystemExit("no test seizures inside the holdout")

    sop = float(meta["sop_sec"])
    sph = float(meta["sph_sec"])
    print(f"holdout: {start / 3600:.2f} h -> {end / 3600:.2f} h | "
          f"test seizures: {len(test_seizures)}")
    print(f"device: {device}")

    model, mean, std, model_type, window_norm = load_model(
        run_dir, args.checkpoint, device)
    print(f"checkpoint: {args.checkpoint} | model: {model_type} | "
          f"mc_samples: {args.mc_samples} | window_norm: {window_norm}")
    times, probs, uncertainties, covered = stream_probs(
        meta, data_dir, model, mean, std, start, end, device,
        args.batch_size, args.mc_samples, window_norm=window_norm)
    hours = covered / 3600
    print(f"streamed {len(times)} windows | covered {hours:.2f} h")
    if args.mc_samples > 1:
        print(f"MC uncertainty: mean={uncertainties.mean():.4f} "
              f"p90={np.percentile(uncertainties, 90):.4f} "
              f"p99={np.percentile(uncertainties, 99):.4f}")

    gate = "none" if args.max_std is None else f"{args.max_std:.2f}"
    results = []
    print(f"\nuncertainty gate: {gate}")
    print(f"{'thr':>5} {'sens':>5} {'FAR/h':>7} {'TWI':>7} {'false':>6} {'episodes':>9}")
    for threshold in np.round(np.arange(0.05, 1.0, 0.05), 2):
        result = evaluate_threshold(times, probs, threshold, test_seizures,
                                    sop, sph, hours, args.merge_gap,
                                    uncertainties=uncertainties,
                                    max_std=args.max_std)
        results.append(result)
        print(f"{threshold:5.2f} {result['sensitivity']:5.2f} "
              f"{result['far_per_hour']:7.2f} "
              f"{result['time_in_warning'] * 100:6.1f}% "
              f"{result['false_episodes']:6d} {result['episodes']:9d}")

    best = sorted(results, key=lambda r: (-r["sensitivity"], r["far_per_hour"]))[0]
    at_half = next(r for r in results if abs(r["threshold"] - 0.5) < 1e-9)
    balanced = pick_balanced(results)
    print("\n===== selected thresholds =====")
    for label, result in (("best-sensitivity", best),
                          ("balanced (TWI<=20%)", balanced),
                          ("0.50", at_half)):
        print(f"{label}: thr={result['threshold']:.2f} "
              f"sens={result['sensitivity']:.2f} "
              f"FAR/h={result['far_per_hour']:.2f} "
              f"TWI={result['time_in_warning'] * 100:.1f}% "
              f"false_episodes={result['false_episodes']}")
        for d in result["per_seizure"]:
            lead = "missed" if d["lead_sec"] is None else f"{d['lead_sec'] / 60:.1f} min"
            print(f"  seizure @ {d['onset_sec'] / 3600:.2f} h: "
                  f"detected={d['detected']} lead={lead}")

    uncertainty_sweep = []
    if args.mc_samples > 1:
        print("\n===== uncertainty sweep (balanced point per max_std) =====")
        print(f"{'max_std':>8} {'thr':>5} {'sens':>5} {'FAR/h':>7} {'TWI':>7}")
        for max_std in (None, 0.05, 0.10, 0.15, 0.20, 0.30):
            sweep_results = []
            for threshold in np.round(np.arange(0.05, 1.0, 0.05), 2):
                sweep_results.append(evaluate_threshold(
                    times, probs, threshold, test_seizures, sop, sph, hours,
                    args.merge_gap, uncertainties=uncertainties,
                    max_std=max_std))
            point = pick_balanced(sweep_results)
            uncertainty_sweep.append({"max_std": max_std, "balanced": point})
            label = "none" if max_std is None else f"{max_std:.2f}"
            print(f"{label:>8} {point['threshold']:5.2f} "
                  f"{point['sensitivity']:5.2f} {point['far_per_hour']:7.2f} "
                  f"{point['time_in_warning'] * 100:6.1f}%")

    calibrated = None
    calibrated_threshold = None
    if args.calibrate:
        val_neg = np.where((index[:, 4] == 1) & (index[:, 3] == 0))[0]
        if len(val_neg) == 0:
            print("\ncalibration skipped: no validation inter-ictal windows")
        else:
            val_probs, _ = predict_windows(
                model, data_dir, meta, index, val_neg, mean, std, device,
                args.mc_samples, args.batch_size, window_norm=window_norm)
            calibrated_threshold = float(
                np.quantile(val_probs, 1.0 - args.calibrate_twi))
            calibrated = evaluate_threshold(
                times, probs, calibrated_threshold, test_seizures, sop, sph,
                hours, args.merge_gap, uncertainties=uncertainties,
                max_std=args.max_std)
            print("\n===== validation-calibrated threshold =====")
            print(f"val negatives: {len(val_neg)} | target TWI "
                  f"{args.calibrate_twi * 100:.0f}% | threshold "
                  f"{calibrated_threshold:.4f}")
            print(f"sens={calibrated['sensitivity']:.2f} "
                  f"FAR/h={calibrated['far_per_hour']:.2f} "
                  f"TWI={calibrated['time_in_warning'] * 100:.1f}% "
                  f"false_episodes={calibrated['false_episodes']}")
            for d in calibrated["per_seizure"]:
                lead = ("missed" if d["lead_sec"] is None
                        else f"{d['lead_sec'] / 60:.1f} min")
                print(f"  seizure @ {d['onset_sec'] / 3600:.2f} h: "
                      f"detected={d['detected']} lead={lead}")

    plot_threshold = (calibrated["threshold"] if calibrated is not None
                      else balanced["threshold"])
    plot_trace(times, probs, uncertainties, test_seizures, sop, sph,
               plot_threshold, run_dir / "event_trace.png")

    output = {
        "patient": args.patient,
        "run_dir": str(run_dir),
        "checkpoint": args.checkpoint,
        "model_type": model_type,
        "window_norm": window_norm,
        "mc_samples": args.mc_samples,
        "max_std": args.max_std,
        "holdout_start_sec": float(start),
        "holdout_end_sec": float(end),
        "covered_hours": float(hours),
        "sop_sec": sop,
        "sph_sec": sph,
        "merge_gap_sec": args.merge_gap,
        "thresholds": results,
        "best": best,
        "balanced": balanced,
        "at_0.5": at_half,
        "uncertainty_sweep": uncertainty_sweep,
        "calibrate": args.calibrate,
        "calibrate_twi": args.calibrate_twi,
        "calibrated_threshold": calibrated_threshold,
        "calibrated": calibrated,
    }
    (run_dir / "event_metrics.json").write_text(json.dumps(output, indent=2))
    np.savez(run_dir / "event_probs.npz",
             times=times, probs=probs, std=uncertainties,
             holdout_start=float(start), covered_hours=float(hours))
    print(f"\nsaved: {run_dir / 'event_metrics.json'}")


if __name__ == "__main__":
    main()
