#!/usr/bin/env python
"""EWC + metacognitive confidence pilot for RepNet-MMCD.

Task sequence: the non-held-out seizures of one patient in chronological
order.  For each held-out seizure, a fresh RepNet is trained sequentially
on the other seizures with an EWC penalty.  Low-importance weights are
reset after each task as a selective-forgetting mechanism (not dropout).
A small logistic meta-head is trained on per-task validation predictions
to calibrate MCD/MMCD confidence; it is evaluated on the held-out seizure.

This is a pilot, not a claim that EWC solves cross-seizure prediction.
"""
import argparse
import copy
import gc
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from repnet_full import (
    FS, WIN, WIN_SEC, RepNet, build_pre_items_from_segments,
    build_windows, evaluate_loso, heldout_test_labels, load_patient,
    make_loader, run_epoch, split_train_val,
)


class EWC:
    def __init__(self, model, lam):
        self.lam = float(lam)
        self.prev = {n: p.detach().clone()
                     for n, p in model.named_parameters()}
        self.fisher = {n: torch.zeros_like(p.detach())
                       for n, p in model.named_parameters()}

    def penalty(self, model):
        loss = 0.0
        for n, p in model.named_parameters():
            loss = loss + (self.fisher[n] * (p - self.prev[n]).pow(2)).sum()
        return 0.5 * self.lam * loss

    def update(self, model, fisher):
        for n, p in model.named_parameters():
            self.fisher[n] += fisher[n]
            self.prev[n] = p.detach().clone()

    def reset_prev(self, model):
        for n, p in model.named_parameters():
            self.prev[n] = p.detach().clone()


def compute_fisher(model, loader, device, max_batches=0):
    model.eval()
    fisher = {n: torch.zeros_like(p.detach())
              for n, p in model.named_parameters() if p.requires_grad}
    criterion = nn.CrossEntropyLoss()
    for step, (x, y) in enumerate(loader, 1):
        if max_batches and step > max_batches:
            break
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        model.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        for n, p in model.named_parameters():
            if n in fisher and p.grad is not None:
                fisher[n] += p.grad.detach().pow(2)
    count = max(1, min(len(loader), max_batches or len(loader)))
    for n in fisher:
        fisher[n] /= count
    model.zero_grad(set_to_none=True)
    model.train()
    return fisher


def prune_low_importance(model, fisher, frac):
    if frac <= 0:
        return
    pairs = [(n, p) for n, p in model.named_parameters()
             if p.requires_grad and p.dim() > 1 and n in fisher]
    if not pairs:
        return
    scores = torch.cat([fisher[n].flatten() for n, _ in pairs])
    if scores.numel() == 0:
        return
    q = torch.quantile(scores, float(frac))
    with torch.no_grad():
        for n, p in pairs:
            p.data[fisher[n] <= q] = 0.0


def infer_modes(model, loader, device, T=5, D=2):
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()
    base, mcd, labels = [], [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device, non_blocking=True)
            base.append(torch.softmax(model(x), dim=1)[:, 1].cpu().numpy())
            acc = 0.0
            for _ in range(T):
                acc = acc + torch.softmax(model(x), dim=1)[:, 1]
            mcd.append((acc / T).cpu().numpy())
            labels.append(y.numpy())
    model.eval()
    base = np.concatenate(base) if base else np.zeros(0)
    mcd = np.concatenate(mcd) if mcd else np.zeros(0)
    y = np.concatenate(labels) if labels else np.zeros(0, dtype=int)
    mmcd = mcd.copy()
    for i in range(0, len(mmcd), D):
        j = min(i + D, len(mmcd))
        mmcd[i:j] = mmcd[i:j].mean()
    return base, mcd, mmcd, y


def meta_features(base, mcd, mmcd):
    base = np.clip(base, 1e-6, 1 - 1e-6)
    mcd = np.clip(mcd, 1e-6, 1 - 1e-6)
    mmcd = np.clip(mmcd, 1e-6, 1 - 1e-6)
    unc = 0.5 * (np.abs(base - mcd) + np.abs(mcd - mmcd))
    ent = -(mmcd * np.log(mmcd) + (1 - mmcd) * np.log(1 - mmcd))
    return np.stack([base, mcd, mmcd, unc, ent], axis=1)


def task_items(p, task, seed):
    segs = p.pre_segments_by_sz[task]
    pre_seconds = sum((b - a) / FS for _, a, b in segs)
    inter_seconds = len(p.inter_items) * WIN_SEC
    if pre_seconds <= 0 or inter_seconds <= 0:
        return [], []
    step_sec = WIN_SEC * (pre_seconds / inter_seconds)
    step_samples = max(1, int(round(step_sec * FS)))
    pre = build_pre_items_from_segments(segs, step_samples)
    items = p.inter_items + pre
    return split_train_val(items, seed + 1000 * task)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "repnet")
    ap.add_argument("--out", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "repnet_ewc_meta_pilot")
    ap.add_argument("--patients", default="chb01,chb03,chb10")
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--epochs-per-task", type=int, default=10)
    ap.add_argument("--ewc-lambda", type=float, default=1000.0)
    ap.add_argument("--forget-frac", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--fc-lr", type=float, default=3e-4)
    ap.add_argument("--pred-threshold", type=float, default=0.5)
    ap.add_argument("--meta-threshold", type=float, default=0.5)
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

    patients = [x.strip() for x in args.patients.split(",") if x.strip()]
    all_rows = []
    for name in patients:
        p = load_patient(name, args.root, 30 * 60)
        build_windows(p)
        rows = []
        for heldout in range(len(p.seizures)):
            if args.max_folds and heldout >= args.max_folds:
                break
            tasks = [j for j in range(len(p.seizures)) if j != heldout]
            model = RepNet().to(device)
            fc_ids = {id(q) for q in model.fc.parameters()}
            main_params = [q for q in model.parameters()
                           if id(q) not in fc_ids]
            opt = torch.optim.AdamW(
                [{"params": main_params, "lr": args.lr},
                 {"params": list(model.fc.parameters()), "lr": args.fc_lr}],
                betas=(0.9, 0.999), weight_decay=0.01)
            ewc = EWC(model, args.ewc_lambda)

            meta_X, meta_y = [], []
            val_sets = []
            val_auc_after = []
            tag = f"{name}_sz{heldout:02d}"
            print(f"\n[{tag}] tasks={tasks}", flush=True)
            for task in tasks:
                train_items, val_items = task_items(
                    p, task, args.seed + 100 * heldout)
                if not train_items or not val_items:
                    continue
                train_loader = make_loader(
                    train_items, args.batch_size, True, args.workers, 10.0)
                val_loader = make_loader(
                    val_items, args.eval_batch, False, args.workers, 10.0)
                for ep in range(1, args.epochs_per_task + 1):
                    model.train()
                    total, count = 0.0, 0
                    t0 = time.time()
                    criterion = nn.CrossEntropyLoss()
                    for step, (x, y) in enumerate(train_loader, 1):
                        if args.max_batches and step > args.max_batches:
                            break
                        x = x.to(device, non_blocking=True)
                        y = y.to(device, non_blocking=True)
                        opt.zero_grad(set_to_none=True)
                        loss = criterion(model(x), y) + ewc.penalty(model)
                        loss.backward()
                        opt.step()
                        total += loss.item() * x.size(0)
                        count += x.size(0)
                    print(f"[{tag}] task{task:02d} epoch {ep:02d}/"
                          f"{args.epochs_per_task} loss={total/max(1,count):.4f} "
                          f"{time.time()-t0:.1f}s", flush=True)

                _, val_auc = run_epoch(model, val_loader, device)
                b, mcd, mmcd, y = infer_modes(model, val_loader, device)
                meta_X.append(meta_features(b, mcd, mmcd))
                meta_y.append(y)
                val_sets.append(val_items)
                val_auc_after.append(val_auc)

                fisher = compute_fisher(model, train_loader, device,
                                        args.max_batches)
                ewc.update(model, fisher)
                prune_low_importance(model, fisher, args.forget_frac)
                ewc.reset_prev(model)
                del train_loader, val_loader
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            model.fuse()
            labels = heldout_test_labels(p, heldout)
            test_loader = make_loader(p.test_items, args.eval_batch, False,
                                      args.workers, 10.0)
            b, mcd, mmcd, _ = infer_modes(model, test_loader, device)
            base_met = evaluate_loso(p, heldout, mmcd, labels,
                                     threshold=args.pred_threshold)

            meta_met = {"auc": float("nan"), "success": False,
                        "false_alarms": 0, "fpr": float("nan")}
            if meta_X:
                X = np.concatenate(meta_X)
                y = np.concatenate(meta_y)
                if len(np.unique(y)) > 1:
                    scaler = StandardScaler()
                    Xs = scaler.fit_transform(X)
                    clf = LogisticRegression(
                        class_weight="balanced", max_iter=2000,
                        solver="liblinear")
                    clf.fit(Xs, y)
                    mt = scaler.transform(meta_features(b, mcd, mmcd))
                    score = clf.predict_proba(mt)[:, 1]
                    meta_met = evaluate_loso(
                        p, heldout, score, labels,
                        threshold=args.meta_threshold)

            forgetting = float("nan")
            if val_sets and val_auc_after:
                final_auc = []
                for vi in val_sets:
                    vl = make_loader(vi, args.eval_batch, False,
                                     args.workers, 10.0)
                    _, a = run_epoch(model, vl, device)
                    final_auc.append(a)
                    del vl
                deltas = [max(0.0, a - b) for a, b in
                          zip(val_auc_after, final_auc)
                          if not math.isnan(a) and not math.isnan(b)]
                if deltas:
                    forgetting = float(np.mean(deltas))

            rows.append({
                "heldout": int(heldout),
                "tasks": len(tasks),
                "base_success": bool(base_met["success"]),
                "base_auc": float(base_met["auc"]),
                "base_fpr": float(base_met["fpr"]),
                "meta_success": bool(meta_met["success"]),
                "meta_auc": float(meta_met["auc"]),
                "meta_fpr": float(meta_met["fpr"]),
                "forgetting": forgetting,
            })
            print(f"[{tag}] base Sn={base_met['success']} "
                  f"AUC={base_met['auc']:.4f} FPR={base_met['fpr']:.4f} | "
                  f"meta Sn={meta_met['success']} AUC={meta_met['auc']:.4f} "
                  f"FPR={meta_met['fpr']:.4f} | forget={forgetting:.4f}",
                  flush=True)
            del test_loader, model, opt
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if rows:
            all_rows.append({"patient": name, "folds": rows})
            n = len(rows)
            print(f"{name}: folds={n} base={sum(r['base_success'] for r in rows)}/"
                  f"{n} meta={sum(r['meta_success'] for r in rows)}/{n}",
                  flush=True)

    n = sum(len(p["folds"]) for p in all_rows)
    out = {
        "patients": all_rows,
        "args": vars(args),
        "overall": {
            "folds": n,
            "base_sn": sum(r["base_success"] for p in all_rows
                           for r in p["folds"]) / n if n else float("nan"),
            "meta_sn": sum(r["meta_success"] for p in all_rows
                           for r in p["folds"]) / n if n else float("nan"),
            "base_auc": float(np.nanmean([r["base_auc"] for p in all_rows
                                         for r in p["folds"]]))
            if n else float("nan"),
            "meta_auc": float(np.nanmean([r["meta_auc"] for p in all_rows
                                         for r in p["folds"]]))
            if n else float("nan"),
            "forgetting": float(np.nanmean([r["forgetting"] for p in all_rows
                                            for r in p["folds"]]))
            if n else float("nan"),
        },
    }
    path = args.out / "repnet_ewc_meta_results.json"
    path.write_text(json.dumps(out, indent=2, default=str))
    print("\n============ EWC + META SUMMARY ============")
    print(f"folds={n} base Sn={out['overall']['base_sn']*100:.2f}% "
          f"meta Sn={out['overall']['meta_sn']*100:.2f}%")
    print(f"base AUC={out['overall']['base_auc']:.4f} "
          f"meta AUC={out['overall']['meta_auc']:.4f} "
          f"forgetting={out['overall']['forgetting']:.4f}")
    print("saved:", path)


if __name__ == "__main__":
    main()
