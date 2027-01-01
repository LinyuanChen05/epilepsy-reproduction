#!/usr/bin/env python
"""Fine-tune a context-aware PDNet detection head.

Because the current PDNet runs did not save checkpoints, this script does
two stages per patient fold:

  A. train a detection-only PDNet (shared stem + detection head) from
     scratch on the fold's training windows;
  B. freeze that shared stem, keep the detection conv stack trainable,
     append causal RepNet-alarm context to the pooled feature, and
     fine-tune only the detection head.

RepNet is frozen throughout.  Detection is evaluated on the held-out
seizure; no test labels are used for training or threshold selection.
"""
import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from pdnet_full import (
    CSL_N, FS, SIH_SEC, WIN,
    PDNet, build_windows, csl_vector, detection_batch_loss,
    load_patient, make_loader,
)

os_env = None


class ContextDataset(Dataset):
    def __init__(self, windows, ctx, scale=10.0, norm=False):
        self.windows = windows
        self.ctx = ctx
        self.scale = float(scale)
        self.norm = norm
        self._cache = {}

    def __len__(self):
        return len(self.windows)

    def _arr(self, path):
        key = str(path)
        arr = self._cache.get(key)
        if arr is None:
            arr = np.load(key, mmap_mode="r")
            self._cache[key] = arr
        return arr

    def __getitem__(self, idx):
        w = self.windows[idx]
        arr = self._arr(w.path)
        x = arr[:, w.start:w.start + WIN].astype(np.float32) / self.scale
        if self.norm:
            x = (x - x.mean()) / (x.std() + 1e-6)
        return (torch.from_numpy(x), torch.from_numpy(csl_vector(w.cat)),
                bool(w.is_ictal), torch.from_numpy(self.ctx[idx]))


def make_ctx_loader(windows, ctx, batch_size, shuffle, workers, norm=False):
    return DataLoader(ContextDataset(windows, ctx, norm=norm),
                      batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers,
                      pin_memory=torch.cuda.is_available())


def rep_context(windows, rep_root, name, heldout, mode="real", seed=42):
    z = np.load(rep_root / f"patient_{name}_sz{heldout:02d}_probs.npz")
    rt = np.asarray(z["times"], dtype=np.float64)
    mmcd = np.asarray(z["mmcd"], dtype=np.float64)
    mcd = np.asarray(z["mcd"], dtype=np.float64)
    base = np.asarray(z["base"], dtype=np.float64)
    out = np.zeros((len(windows), 4), dtype=np.float32)
    for i, w in enumerate(windows):
        j = int(np.searchsorted(rt, w.gend, side="right") - 1)
        if j < 0:
            continue
        unc = 0.5 * (abs(base[j] - mcd[j]) + abs(mcd[j] - mmcd[j]))
        age = max(0.0, float(w.gend) - float(rt[j])) / 15.0
        out[i] = [mmcd[j], mcd[j], unc, min(1.0, age)]
    if mode == "zero":
        return np.zeros_like(out)
    if mode == "random":
        rng = np.random.default_rng(seed)
        return out[rng.permutation(len(out))]
    return out


def det_logits(model, x, ctx=None, ctx_fc=None):
    feat = model.shared(x)
    z = model.det.res7(model.det.res6(model.det.res5(feat)))
    z = z.mean(dim=2)
    z = model.det.drop(z)
    if ctx is None:
        return model.det.fc(z)
    return ctx_fc(torch.cat([z, ctx], dim=1))


def evaluate_det(model, windows, ctx, device, onset, end, ctx_fc=None,
                 workers=2):
    loader = make_ctx_loader(windows, ctx, 256, False, workers)
    model.eval()
    probs = []
    with torch.no_grad():
        for x, _, _, c in loader:
            x = x.to(device, non_blocking=True)
            c = c.to(device, non_blocking=True)
            logits = det_logits(model, x, c if ctx_fc is not None else None,
                                ctx_fc)
            probs.append(torch.sigmoid(logits).cpu().numpy())
    probs = np.concatenate(probs) if probs else np.zeros((0, CSL_N))
    cls = probs.argmax(axis=1)
    pos = (cls >= 4) & (cls <= 6)
    held = np.asarray([onset <= w.gstart < end for w in windows], dtype=bool)
    nonictal = ~np.asarray([w.is_ictal for w in windows], dtype=bool)
    det_success = bool(np.any(pos & held))
    if det_success:
        idx = int(np.argmax(pos & held))
        latency = float(max(0.0, windows[idx].gend - onset))
    else:
        latency = float("nan")
    hours = float(np.sum(nonictal)) * 2.0 / 3600.0
    fa = int(np.sum(pos & nonictal))
    far = fa / hours if hours > 0 else float("nan")
    return det_success, latency, fa, far


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet")
    ap.add_argument("--repnet-root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "repnet_patient_runs")
    ap.add_argument("--out", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet_context_pilot")
    ap.add_argument("--patients", default="chb01,chb03,chb10")
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--pretrain-epochs", type=int, default=10)
    ap.add_argument("--finetune-epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--finetune-lr", type=float, default=1e-4)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--noise-std", type=float, default=0.05)
    ap.add_argument("--window-norm", action="store_true")
    ap.add_argument("--context-mode", choices=("real", "zero", "random"),
                    default="real",
                    help="real context, all-zero context, or shuffled context")
    ap.add_argument("--max-batches", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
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

    names = [x.strip() for x in args.patients.split(",") if x.strip()]
    all_rows = []
    for name in names:
        p = load_patient(name, args.root, 30 * 60)
        build_windows(p)
        rows = []
        for heldout in range(len(p.seizures)):
            if args.max_folds and heldout >= args.max_folds:
                break
            onset, end = p.seizures[heldout]
            lo, hi = onset - SIH_SEC, end + SIH_SEC
            train_windows = [w for w in p.windows
                             if not (w.gend > lo and w.gstart < hi)]
            if not train_windows:
                continue
            ctx_train = rep_context(
                train_windows, args.repnet_root, name, heldout,
                mode=args.context_mode, seed=args.seed + heldout)
            ctx_test = rep_context(
                p.windows, args.repnet_root, name, heldout,
                mode=args.context_mode, seed=args.seed + heldout + 1)
            train_loader = make_loader(
                train_windows, args.batch_size, True, args.workers,
                norm=args.window_norm)
            train_ctx_loader = make_ctx_loader(
                train_windows, ctx_train, args.batch_size, True, args.workers,
                norm=args.window_norm)
            tag = f"{name}_sz{heldout:02d}"

            model = PDNet().to(device)
            opt = torch.optim.Adam(model.parameters(), lr=args.lr)
            print(f"\n[{tag}] stage A detection pretrain "
                  f"train={len(train_windows)}", flush=True)
            for ep in range(1, args.pretrain_epochs + 1):
                model.train()
                total, count = 0.0, 0
                t0 = time.time()
                for step, (x, _, dt, _, ict, _) in enumerate(train_loader, 1):
                    if args.max_batches and step > args.max_batches:
                        break
                    x = x.to(device, non_blocking=True)
                    dt = dt.to(device, non_blocking=True)
                    ict = ict.to(device, non_blocking=True)
                    if args.noise_std > 0:
                        x = x + torch.randn_like(x) * args.noise_std
                    _, logits_d = model(x)
                    loss = detection_batch_loss(logits_d, dt, ict)
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    total += loss.item() * x.size(0)
                    count += x.size(0)
                print(f"[{tag}] detpretrain {ep:02d}/{args.pretrain_epochs} "
                      f"loss={total/max(1,count):.4f} "
                      f"{time.time()-t0:.1f}s", flush=True)
            base = evaluate_det(model, p.windows, ctx_test, device, onset, end,
                                workers=args.workers)
            print(f"[{tag}] stageA det={base[0]} lat={base[1]:.1f}s "
                  f"FA={base[2]} FAR={base[3]:.4f}/h", flush=True)

            for param in model.shared.parameters():
                param.requires_grad = False
            model.shared.eval()
            ctx_fc = nn.Linear(64 + ctx_train.shape[1], CSL_N).to(device)
            head_params = list(model.det.parameters()) + list(ctx_fc.parameters())
            opt2 = torch.optim.Adam(head_params, lr=args.finetune_lr)
            print(f"[{tag}] stage B context head fine-tune "
                  f"ctx_dim={ctx_train.shape[1]}", flush=True)
            for ep in range(1, args.finetune_epochs + 1):
                model.det.train()
                ctx_fc.train()
                total, count = 0.0, 0
                t0 = time.time()
                for step, (x, dt, ict, c) in enumerate(train_ctx_loader, 1):
                    if args.max_batches and step > args.max_batches:
                        break
                    x = x.to(device, non_blocking=True)
                    dt = dt.to(device, non_blocking=True)
                    ict = ict.to(device, non_blocking=True)
                    c = c.to(device, non_blocking=True)
                    if args.noise_std > 0:
                        x = x + torch.randn_like(x) * args.noise_std
                    with torch.no_grad():
                        feat = model.shared(x)
                    z = model.det.res7(model.det.res6(model.det.res5(feat)))
                    z = model.det.drop(z.mean(dim=2))
                    logits = ctx_fc(torch.cat([z, c], dim=1))
                    loss = detection_batch_loss(logits, dt, ict)
                    opt2.zero_grad(set_to_none=True)
                    loss.backward()
                    opt2.step()
                    total += loss.item() * x.size(0)
                    count += x.size(0)
                print(f"[{tag}] ctxfinetune {ep:02d}/{args.finetune_epochs} "
                      f"loss={total/max(1,count):.4f} "
                      f"{time.time()-t0:.1f}s", flush=True)
            after = evaluate_det(model, p.windows, ctx_test, device, onset, end,
                                 ctx_fc=ctx_fc, workers=args.workers)
            print(f"[{tag}] stageB det={after[0]} lat={after[1]:.1f}s "
                  f"FA={after[2]} FAR={after[3]:.4f}/h", flush=True)
            rows.append({
                "heldout": int(heldout),
                "stageA_det": bool(base[0]),
                "stageA_latency": base[1],
                "stageA_false": base[2],
                "stageA_far": base[3],
                "stageB_det": bool(after[0]),
                "stageB_latency": after[1],
                "stageB_false": after[2],
                "stageB_far": after[3],
            })
            del train_loader, train_ctx_loader, model, ctx_fc, opt, opt2
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if rows:
            all_rows.append({"patient": name, "folds": rows})
            print(f"{name}: folds={len(rows)} "
                  f"A={sum(r['stageA_det'] for r in rows)}/"
                  f"{len(rows)} B={sum(r['stageB_det'] for r in rows)}/"
                  f"{len(rows)}", flush=True)

    out = {"patients": all_rows, "args": vars(args)}
    path = args.out / "pdnet_context_results.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    n = sum(len(p["folds"]) for p in all_rows)
    a = sum(r["stageA_det"] for p in all_rows for r in p["folds"])
    b = sum(r["stageB_det"] for p in all_rows for r in p["folds"])
    print("\n============ CONTEXT HEAD SUMMARY ============")
    print(f"folds={n} stageA={a}/{n} stageB={b}/{n}")
    print("saved:", path)


if __name__ == "__main__":
    main()
