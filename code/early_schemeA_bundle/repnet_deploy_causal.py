#!/usr/bin/env python
"""Causal-MMCD deployment utility (new script; original repnet_deploy.py unchanged).

Examples
--------
Train a patient-specific final model (all seizures, no held-out):
  python repnet_deploy.py --train-patient chb01 --checkpoint repnet_chb01.pt

Predict one EDF:
  python repnet_deploy.py --checkpoint repnet_chb01.pt \
      --edf /path/to/file.edf --out-json result.json
"""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from repro_data import REPNET_CHANNELS, preprocess_edf
from repnet_full import (
    FS, K_OF_N, REFRACTORY, WIN, WIN_SEC, RepNet,
    build_pre_items_from_segments, build_windows, load_patient,
    make_loader, postprocess, run_epoch, split_train_val,
)


def train_final(args, device):
    p = load_patient(args.train_patient, args.root, 30 * 60)
    build_windows(p)
    pre_seconds = sum((b - a) / FS for _, a, b in p.pre_segments)
    inter_seconds = len(p.inter_items) * WIN_SEC
    if pre_seconds <= 0 or inter_seconds <= 0:
        raise SystemExit("no training data")
    step_sec = WIN_SEC * (pre_seconds / inter_seconds)
    step_samples = max(1, int(round(step_sec * FS)))
    pre = build_pre_items_from_segments(p.pre_segments, step_samples)
    items = p.inter_items + pre
    train_items, val_items = split_train_val(items, args.seed)
    train_loader = make_loader(
        train_items, args.batch_size, True, args.workers, 10.0)
    val_loader = make_loader(
        val_items, args.eval_batch, False, args.workers, 10.0)
    model = RepNet(args.widths).to(device)
    fc_ids = {id(q) for q in model.fc.parameters()}
    main_params = [q for q in model.parameters() if id(q) not in fc_ids]
    opt = torch.optim.AdamW(
        [{"params": main_params, "lr": args.lr},
         {"params": list(model.fc.parameters()), "lr": args.fc_lr}],
        betas=(0.9, 0.999), weight_decay=args.weight_decay)
    best, best_state, best_ep, bad = float("inf"), None, 0, 0
    for ep in range(1, args.epochs + 1):
        tr_loss, tr_auc = run_epoch(model, train_loader, device, opt)
        va_loss, va_auc = run_epoch(model, val_loader, device)
        print(f"epoch {ep:02d}/{args.epochs} "
              f"train {tr_loss:.4f}/{tr_auc:.4f} "
              f"val {va_loss:.4f}/{va_auc:.4f}", flush=True)
        if va_loss < best - 1e-5:
            best, best_ep = va_loss, ep
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    ckpt = {
        "state_dict": model.state_dict(),
        "widths": list(args.widths),
        "channels": REPNET_CHANNELS,
        "fs": FS,
        "win_sec": WIN_SEC,
        "threshold": args.pred_threshold,
        "k": args.k,
        "n": args.n,
        "patient": args.train_patient,
        "best_epoch": best_ep,
    }
    Path(args.checkpoint).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.checkpoint)
    print(f"saved checkpoint: {args.checkpoint}")
    print(f"best_epoch={best_ep} val_loss={best:.6f}")


def predict_edf(args, device):
    ckpt = torch.load(args.checkpoint, map_location=device)
    model = RepNet(tuple(ckpt.get("widths", (16, 32, 64)))).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    model.fuse()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    data = preprocess_edf(Path(args.edf), REPNET_CHANNELS, filter_eeg=False)
    data = data.astype(np.float32) / 10.0
    n = data.shape[1]
    starts = list(range(0, max(0, n - WIN + 1), WIN))
    probs = []
    with torch.no_grad():
        for i in range(0, len(starts), args.infer_batch):
            batch = starts[i:i + args.infer_batch]
            x = np.stack([data[:, s:s + WIN].T for s in batch], axis=0)
            x = torch.from_numpy(x).to(device)
            acc = 0.0
            for _ in range(args.mcd_t):
                acc = acc + torch.softmax(model(x), dim=1)[:, 1]
            p = (acc / args.mcd_t).detach().cpu().numpy()
            probs.extend(p.tolist())
    probs = np.asarray(probs, dtype=float)
    if not args.noncausal_mmcd:
        raw = probs.copy()
        for i in range(len(probs)):
            lo = max(0, i - args.mmcd_d + 1)
            probs[i] = raw[lo:i + 1].mean()
    elif len(probs) >= 2:
        for i in range(0, len(probs), args.mmcd_d):
            j = min(i + args.mmcd_d, len(probs))
            probs[i:j] = probs[i:j].mean()
    times = np.asarray([(s + WIN) / FS for s in starts], dtype=float)
    alarms = postprocess(
        times, probs, k=args.k, n=args.n,
        threshold=args.pred_threshold, refractory=args.refractory)
    out = {
        "edf": str(args.edf),
        "checkpoint": str(args.checkpoint),
        "patient": ckpt.get("patient"),
        "windows": len(starts),
        "causal_mmcd": not args.noncausal_mmcd,
        "probability_mean": float(np.mean(probs)) if len(probs) else float("nan"),
        "probability_max": float(np.max(probs)) if len(probs) else float("nan"),
        "alarms_sec": [float(x) for x in alarms],
        "postprocess": {
            "threshold": args.pred_threshold,
            "k": args.k,
            "n": args.n,
            "refractory": args.refractory,
        },
    }
    text = json.dumps(out, indent=2, ensure_ascii=False)
    print(text)
    if args.out_json:
        Path(args.out_json).write_text(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "repnet")
    ap.add_argument("--train-patient", default="")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--edf", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--infer-batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--fc-lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--widths", type=lambda s: tuple(int(x) for x in s.split(",")),
                    default=(16, 32, 64))
    ap.add_argument("--pred-threshold", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=K_OF_N[0])
    ap.add_argument("--n", type=int, default=K_OF_N[1])
    ap.add_argument("--refractory", type=float, default=REFRACTORY)
    ap.add_argument("--mcd-t", type=int, default=5)
    ap.add_argument("--mmcd-d", type=int, default=2)
    ap.add_argument("--noncausal-mmcd", action="store_true",
                    help="legacy offline block averaging (not deployment-consistent)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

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

    if args.train_patient:
        train_final(args, device)
    if args.edf:
        if not args.checkpoint.exists():
            raise SystemExit(f"missing checkpoint: {args.checkpoint}")
        predict_edf(args, device)
    if not args.train_patient and not args.edf:
        raise SystemExit("choose --train-patient or --edf")


if __name__ == "__main__":
    main()
