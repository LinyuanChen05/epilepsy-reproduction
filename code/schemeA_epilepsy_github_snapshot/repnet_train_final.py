#!/usr/bin/env python
"""Train a final RepNet-MMCD checkpoint for one patient.

This is the deployment counterpart of repnet_full.py: it uses all of the
patient's available seizures (no held-out fold) and saves a non-fused
state_dict.  Use repnet_infer.py to load it and run a single EDF file.
"""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from repnet_full import (
    FS, WIN_SEC, build_pre_items_from_segments, build_windows,
    fit_model, load_patient, split_train_val, width_triplet,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patient", default="chb03")
    ap.add_argument("--root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "repnet")
    ap.add_argument("--out", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "repnet_final")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--fc-lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--widths", type=width_triplet, default=(16, 32, 64))
    ap.add_argument("--pred-threshold", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--mcd-t", type=int, default=5)
    ap.add_argument("--mmcd-d", type=int, default=2)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-batches", type=int, default=0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        device = torch.device(f"cuda:{args.gpu}")
        torch.cuda.set_device(device)
    else:
        device = torch.device("cpu")
    print(f"device={device} torch={torch.__version__}", flush=True)

    p = load_patient(args.patient, args.root, 30 * 60)
    build_windows(p)
    pre_seconds = p.pre_seconds
    inter_seconds = len(p.inter_items) * WIN_SEC
    step_sec = WIN_SEC * (pre_seconds / inter_seconds)
    step_samples = max(1, int(round(step_sec * FS)))
    pre = build_pre_items_from_segments(p.pre_segments, step_samples)
    items = p.inter_items + pre
    train_items, val_items = split_train_val(
        items, args.seed + sum(ord(c) for c in args.patient))
    print(f"{args.patient}: train={len(train_items)} val={len(val_items)} "
          f"test={len(p.test_items)}", flush=True)

    model, info = fit_model(
        args, train_items, val_items, p.test_items, device,
        f"{args.patient}_final", fuse=False)

    ckpt = {
        "state_dict": model.state_dict(),
        "patient": args.patient,
        "widths": list(args.widths),
        "pred_threshold": args.pred_threshold,
        "k": args.k,
        "n": args.n,
        "mcd_t": args.mcd_t,
        "mmcd_d": args.mmcd_d,
        "win_sec": WIN_SEC,
        "channels": 22,
        "best_epoch": info["best_epoch"],
    }
    path = args.out / f"repnet_{args.patient}_final.pt"
    torch.save(ckpt, path)
    (args.out / f"repnet_{args.patient}_final.json").write_text(
        json.dumps({k: v for k, v in ckpt.items() if k != "state_dict"},
                   indent=2, default=str))
    print("saved:", path)
    print("fusion deferred to inference: load state_dict, then call model.fuse()",
          flush=True)


if __name__ == "__main__":
    main()
