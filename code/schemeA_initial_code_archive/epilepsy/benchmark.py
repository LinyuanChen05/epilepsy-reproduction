#!/usr/bin/env python
"""Benchmark inference cost of a trained seizure-prediction model."""
import argparse
import json
import time
from pathlib import Path

import torch

from train import MCDropoutCNN, SimpleCNN

WIN_SEC = 30
FS = 128
STEP_SEC = 5


def load_model(run_dir, checkpoint_name, device):
    checkpoint = torch.load(run_dir / checkpoint_name, map_location=device,
                            weights_only=False)
    model_type = checkpoint.get("model_type", "simplecnn")
    model_class = MCDropoutCNN if model_type == "mc" else SimpleCNN
    model = model_class(n_ch=len(checkpoint["mean"])).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, model_type


def measure(model, device, batch_size, warmup=10, runs=50):
    x = torch.randn(batch_size, 18, WIN_SEC * FS, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            model(x)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    ms_per_batch = elapsed * 1000.0 / runs
    ms_per_window = ms_per_batch / batch_size
    return {
        "batch_size": batch_size,
        "runs": runs,
        "ms_per_batch": ms_per_batch,
        "ms_per_window": ms_per_window,
        "windows_per_second": batch_size * runs / elapsed,
        "real_time_factor": (STEP_SEC * 1000.0) / ms_per_window,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", default="last.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(args.run).expanduser()
    model, model_type = load_model(run_dir, args.checkpoint, device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device: {device} | model: {model_type} | params: {n_params:,}")

    results = []
    for batch_size in (1, 64, 256):
        result = measure(model, device, batch_size)
        results.append(result)
        print(f"batch {batch_size:>3}: {result['ms_per_batch']:.2f} ms/batch | "
              f"{result['ms_per_window']:.3f} ms/window | "
              f"{result['windows_per_second']:.0f} windows/s | "
              f"RTF {result['real_time_factor']:.0f}x")

    output = {
        "run_dir": str(run_dir),
        "checkpoint": args.checkpoint,
        "model_type": model_type,
        "params": int(n_params),
        "window_sec": WIN_SEC,
        "step_sec": STEP_SEC,
        "device": str(device),
        "results": results,
    }
    out_path = run_dir / f"benchmark_{args.checkpoint.replace('.pt', '')}.json"
    out_path.write_text(json.dumps(output, indent=2))
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
