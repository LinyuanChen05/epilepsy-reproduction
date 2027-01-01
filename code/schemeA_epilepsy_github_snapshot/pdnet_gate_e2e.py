#!/usr/bin/env python
"""Pilot: PDNet with a differentiable confirmation gate.

The base model remains PDNet: one shared stem, a prediction head, and a
detection head.  A small gate head receives the shared features and the
prediction probability.  Two training modes are supported:

  joint  : train base + gate together (previous pilot)
  frozen : train PDNet first, freeze it, then train only the gate

Two evaluation scopes are supported:

  both   : gate both early confirmation and rescue detection
  rescue : early confirmation stays raw; only rescue detection is gated

This is an exploratory pilot, not the paper-native main result.  Gate
thresholds are fixed; nothing is tuned on the held-out fold.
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
import torch.nn.functional as F

from pdnet_full import (
    MERGE_GAP, N_CH, SIH_SEC, SOP_MAX, WIN_SEC,
    build_windows, detection_batch_loss, focal_loss, load_patient, make_loader,
    PDNet,
)
from summarize_det_far import group_events
from sweep_pdnet import alarms


def safe_mean(xs):
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return float(np.mean(xs)) if xs else float("nan")


class GateHead(nn.Module):
    def __init__(self, feat_ch=N_CH * 16, hidden=128, dropout=0.3):
        super().__init__()
        self.fc1 = nn.Linear(feat_ch * 2 + 1, hidden)
        self.fc2 = nn.Linear(hidden, 1)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, feat, p_pred):
        avg = feat.mean(dim=2)
        mx = feat.max(dim=2).values
        z = torch.cat([avg, mx, p_pred.unsqueeze(1)], dim=1)
        return self.fc2(self.drop(self.act(self.fc1(z)))).squeeze(1)


class PDNetGate(nn.Module):
    def __init__(self, gate_dropout=0.3):
        super().__init__()
        self.base = PDNet()
        self.gate = GateHead(dropout=gate_dropout)

    def forward(self, x):
        feat = self.base.shared(x)
        logits_p = self.base.pred(feat)
        logits_d = self.base.det(feat)
        p_pred = torch.softmax(logits_p, dim=1)[:, 1]
        gate_logit = self.gate(feat, p_pred)
        return logits_p, logits_d, gate_logit


def gate_batch_loss(gate_logit, logits_d, ict):
    det_pos = (logits_d.argmax(dim=1) >= 4) & (logits_d.argmax(dim=1) <= 6)
    sel = ict | det_pos
    if int(sel.sum()) == 0:
        return gate_logit.sum() * 0.0
    target = ict.float()
    n_pos = target[sel].sum()
    n_neg = sel.sum() - n_pos
    pos_weight = torch.clamp(n_neg / n_pos.clamp_min(1.0), 1.0, 10.0)
    return F.binary_cross_entropy_with_logits(
        gate_logit[sel], target[sel], pos_weight=pos_weight)


def detection_metrics(times, pred_alarms, det_pos_early, labels, is_ictal,
                      onset, end, sop, args, det_pos_rescue=None):
    if det_pos_rescue is None:
        det_pos_rescue = det_pos_early
    held_early = times[(times >= onset) & (times <= end) & det_pos_early]
    early_ok = False
    early_lat = float("nan")
    for t in pred_alarms:
        lo = max(t, onset)
        hi = min(t + args.gate_sec, end)
        cand = held_early[(held_early >= lo) & (held_early <= hi)]
        if len(cand):
            early_ok = True
            early_lat = float(cand.min() - onset)
            break

    events = group_events(times, det_pos_rescue, args.event_gap,
                          args.refractory)
    held_rescue = times[(times >= onset) & (times <= end) & det_pos_rescue]
    held_events = [(a, b) for a, b in events
                   if b >= onset and a <= end]
    rescue_ok = (not early_ok) and bool(held_events)
    rescue_lat = (float(held_rescue.min() - onset)
                  if rescue_ok and len(held_rescue) else float("nan"))

    tmap = dict(zip(times.tolist(), labels.tolist()))
    early_false = 0
    for t in pred_alarms:
        if onset - sop <= t < onset:
            continue
        if tmap.get(float(t), -1) != 0:
            continue
        if np.any((times >= t) & (times <= t + args.gate_sec)
                  & det_pos_early):
            early_false += 1

    fallback_false = 0
    for a, b in events:
        inside = (times >= a) & (times <= b)
        if not np.any(inside & is_ictal):
            fallback_false += 1

    return {
        "early_success": bool(early_ok),
        "rescue_success": bool(rescue_ok),
        "combined_success": bool(early_ok or rescue_ok),
        "early_latency": early_lat,
        "rescue_latency": rescue_lat,
        "early_false": int(early_false),
        "fallback_false": int(fallback_false),
        "det_success": bool(len(held_events)),
        "pred_hours": float(np.sum(labels == 0)) * WIN_SEC / 3600.0,
        "det_hours": float(np.sum(~is_ictal)) * WIN_SEC / 3600.0,
    }


def train_frozen_stage(args, model, loader, n_train, dp_mask, alpha,
                       device, tag):
    """Train PDNet first, freeze it, then train only the gate head."""
    base_epochs = args.base_epochs if args.base_epochs > 0 else args.epochs
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    ensemble = torch.zeros(n_train, 2, device=device)
    for epoch in range(1, base_epochs + 1):
        model.train()
        t0 = time.time()
        total, count = 0.0, 0
        m = 0.6
        denom = 1.0 - m ** epoch
        target_all = ensemble / denom
        new_pred = torch.zeros_like(ensemble)
        for x, pl, dt, unlab, ict, idx in loader:
            x = x.to(device, non_blocking=True)
            pl = pl.to(device, non_blocking=True)
            dt = dt.to(device, non_blocking=True)
            ict = ict.to(device, non_blocking=True)
            idx = idx.to(device, non_blocking=True)
            if args.noise_std > 0:
                x = x + torch.randn_like(x) * args.noise_std
            logits_p, logits_d, _ = model(x)
            p_all = torch.softmax(logits_p, dim=1)
            loss = args.pred_weight * focal_loss(logits_p, pl, alpha)
            loss = loss + args.det_weight * detection_batch_loss(
                logits_d, dt, ict)
            if epoch > 1:
                sel_dp = dp_mask[idx]
                if sel_dp.any():
                    loss_mse = ((target_all[idx][sel_dp]
                                 - p_all[sel_dp]) ** 2).mean()
                    omega = math.exp(-5.0 * (1.0 - min(epoch, 10) / 10.0) ** 2)
                else:
                    loss_mse = logits_p.sum() * 0.0
                    omega = 0.0
            else:
                loss_mse = logits_p.sum() * 0.0
                omega = 0.0
            loss = loss + args.mse_weight * omega * loss_mse
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                new_pred[idx] = p_all.detach()
            total += loss.item() * x.size(0)
            count += x.size(0)
        ensemble = m * ensemble + (1.0 - m) * new_pred
        print(f"[{tag}] base {epoch:02d}/{base_epochs} "
              f"loss={total/max(1,count):.4f} {time.time()-t0:.1f}s",
              flush=True)

    for param in model.base.parameters():
        param.requires_grad = False
    gate_opt = torch.optim.Adam(model.gate.parameters(), lr=args.gate_lr)
    gate_loss_avg = float("nan")
    for epoch in range(1, args.gate_epochs + 1):
        model.base.eval()
        model.gate.train()
        t0 = time.time()
        gate_total, gate_count = 0.0, 0
        for x, _, _, _, ict, _ in loader:
            x = x.to(device, non_blocking=True)
            ict = ict.to(device, non_blocking=True)
            with torch.no_grad():
                feat = model.base.shared(x)
                logits_p = model.base.pred(feat)
                logits_d = model.base.det(feat)
                p_pred = torch.softmax(logits_p, dim=1)[:, 1]
            gate_logit = model.gate(feat, p_pred)
            loss_g = gate_batch_loss(gate_logit, logits_d, ict)
            gate_opt.zero_grad(set_to_none=True)
            loss_g.backward()
            gate_opt.step()
            gate_total += loss_g.item() * x.size(0)
            gate_count += x.size(0)
        gate_loss_avg = gate_total / max(1, gate_count)
        print(f"[{tag}] gate {epoch:02d}/{args.gate_epochs} "
              f"loss={gate_loss_avg:.4f} {time.time()-t0:.1f}s",
              flush=True)
    return gate_loss_avg


def train_fold_gate(args, p, heldout, device, out_dir):
    onset, end = p.seizures[heldout]
    lo, hi = onset - SIH_SEC, end + SIH_SEC
    train_windows = [w for w in p.windows
                     if not (w.gend > lo and w.gstart < hi)]
    if not train_windows:
        raise RuntimeError(f"{p.name}: no training windows")
    loader = make_loader(train_windows, args.batch_size, True, args.workers)
    test_loader = make_loader(p.windows, args.eval_batch, False, args.workers)
    model = PDNetGate(gate_dropout=args.gate_dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    n_train = len(train_windows)
    ensemble = torch.zeros(n_train, 2, device=device)
    dp_mask = torch.tensor(
        [(w.pred_label >= 0) or w.unlabeled for w in train_windows],
        dtype=torch.bool, device=device)
    pos = sum(1 for w in train_windows if w.pred_label == 1)
    neg = sum(1 for w in train_windows if w.pred_label == 0)
    alpha = args.alpha if args.alpha >= 0 else pos / max(1, pos + neg)
    tag = f"{p.name}_sz{heldout:02d}"
    print(f"[{tag}] train={n_train} pos={pos} neg={neg} alpha={alpha:.4f} "
          f"epochs={args.epochs} gate_start={args.gate_start_epoch} "
          f"gate_w={args.gate_weight} mode={args.gate_mode} "
          f"scope={args.gate_scope} test={len(p.windows)}", flush=True)

    gate_loss_avg = float("nan")
    if args.gate_mode == "frozen":
        gate_loss_avg = train_frozen_stage(
            args, model, loader, n_train, dp_mask, alpha, device, tag)
    joint_epochs = args.epochs if args.gate_mode == "joint" else 0
    for epoch in range(1, joint_epochs + 1):
        model.train()
        t0 = time.time()
        total, count = 0.0, 0
        gate_total, gate_count = 0.0, 0
        m = 0.6
        denom = 1.0 - m ** epoch
        target_all = ensemble / denom
        new_pred = torch.zeros_like(ensemble)
        for x, pl, dt, unlab, ict, idx in loader:
            x = x.to(device, non_blocking=True)
            pl = pl.to(device, non_blocking=True)
            dt = dt.to(device, non_blocking=True)
            unlab = unlab.to(device, non_blocking=True)
            ict = ict.to(device, non_blocking=True)
            idx = idx.to(device, non_blocking=True)
            if args.noise_std > 0:
                x = x + torch.randn_like(x) * args.noise_std
            logits_p, logits_d, gate_logit = model(x)
            p_all = torch.softmax(logits_p, dim=1)
            loss = args.pred_weight * focal_loss(logits_p, pl, alpha)
            loss = loss + args.det_weight * detection_batch_loss(
                logits_d, dt, ict)

            if (epoch >= args.gate_start_epoch
                    and args.gate_weight > 0):
                loss_g = gate_batch_loss(gate_logit, logits_d, ict)
                loss = loss + args.gate_weight * loss_g
                gate_total += loss_g.item() * x.size(0)
                gate_count += x.size(0)

            if epoch > 1:
                sel_dp = dp_mask[idx]
                if sel_dp.any():
                    loss_mse = ((target_all[idx][sel_dp]
                                 - p_all[sel_dp]) ** 2).mean()
                    omega = math.exp(-5.0 * (1.0 - min(epoch, 10) / 10.0) ** 2)
                else:
                    loss_mse = logits_p.sum() * 0.0
                    omega = 0.0
            else:
                loss_mse = logits_p.sum() * 0.0
                omega = 0.0
            loss = loss + args.mse_weight * omega * loss_mse
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                new_pred[idx] = p_all.detach()
            total += loss.item() * x.size(0)
            count += x.size(0)
        ensemble = m * ensemble + (1.0 - m) * new_pred
        if gate_count:
            gate_loss_avg = gate_total / gate_count
        print(f"[{tag}] epoch {epoch:02d}/{args.epochs} "
              f"loss={total/max(1,count):.4f} "
              f"gate={gate_loss_avg:.4f} {time.time()-t0:.1f}s",
              flush=True)

    model.eval()
    pred_probs, det_probs, gate_probs = [], [], []
    with torch.no_grad():
        for x, _, _, _, _, _ in test_loader:
            x = x.to(device, non_blocking=True)
            lp, ld, gl = model(x)
            pred_probs.append(torch.softmax(lp, dim=1)[:, 1].cpu().numpy())
            det_probs.append(torch.sigmoid(ld).cpu().numpy())
            gate_probs.append(torch.sigmoid(gl).cpu().numpy())
    pred_probs = np.concatenate(pred_probs)
    det_probs = np.concatenate(det_probs)
    gate_probs = np.concatenate(gate_probs)
    times = np.asarray([w.gend for w in p.windows])
    labels = np.full(len(p.windows), -1, dtype=int)
    for i, w in enumerate(p.windows):
        if w.gstart >= onset - args.pred_label_sec - 1e-9 and w.gend <= onset + 1e-9:
            labels[i] = 1
        elif w.pred_label == 0:
            labels[i] = 0
    is_ictal = np.asarray([w.is_ictal for w in p.windows], dtype=bool)
    np.savez_compressed(
        out_dir / f"pdnet_gate_{p.name}_sz{heldout:02d}_probs.npz",
        times=times.astype(np.float64),
        pred=pred_probs.astype(np.float32),
        det=det_probs.astype(np.float32),
        gate=gate_probs.astype(np.float32),
        auc_labels=labels,
        is_ictal=is_ictal)

    pred_alarms_all = alarms(times, pred_probs, args.pred_threshold,
                             args.k, args.n)
    leads = []
    for j, (s0, _) in enumerate(p.seizures):
        if j == heldout:
            continue
        cand = [t for t in pred_alarms_all
                if s0 - SOP_MAX <= t < s0]
        if cand:
            leads.append(s0 - min(cand))
    apt = float(np.mean(leads)) if leads else float(SOP_MAX)
    sop = min(SOP_MAX, max(0.0, apt))
    pred_alarms = [t for t in pred_alarms_all
                   if onset - sop <= t < onset]

    det_pos_raw = ((det_probs.argmax(axis=1) >= 4)
                   & (det_probs.argmax(axis=1) <= 6))
    det_pos_gate = det_pos_raw & (gate_probs >= args.gate_threshold)
    if args.gate_scope == "rescue":
        gate_early_pos = det_pos_raw
        gate_rescue_pos = det_pos_gate
    else:
        gate_early_pos = det_pos_gate
        gate_rescue_pos = det_pos_gate
    base = detection_metrics(
        times, pred_alarms, det_pos_raw, labels, is_ictal,
        onset, end, sop, args, det_pos_rescue=det_pos_raw)
    gate = detection_metrics(
        times, pred_alarms, gate_early_pos, labels, is_ictal,
        onset, end, sop, args, det_pos_rescue=gate_rescue_pos)
    rec = {
        "heldout": int(heldout),
        "onset": float(onset),
        "end": float(end),
        "apt": apt,
        "sop": sop,
        "stage1_success": bool(pred_alarms),
        "gate_mode": args.gate_mode,
        "gate_scope": args.gate_scope,
        "gate_loss": gate_loss_avg,
        "base": base,
        "gate": gate,
    }
    print(f"[{tag}] base early={int(base['early_success'])} "
          f"rescue={int(base['rescue_success'])} "
          f"early_false={base['early_false']} "
          f"fb_false={base['fallback_false']} | "
          f"gate early={int(gate['early_success'])} "
          f"rescue={int(gate['rescue_success'])} "
          f"early_false={gate['early_false']} "
          f"fb_false={gate['fallback_false']}", flush=True)
    del loader, test_loader, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rec


def summarize(rows, prefix):
    n = len(rows)
    early = sum(r[prefix]["early_success"] for r in rows)
    rescue = sum(r[prefix]["rescue_success"] for r in rows)
    early_false = sum(r[prefix]["early_false"] for r in rows)
    fallback_false = sum(r[prefix]["fallback_false"] for r in rows)
    pred_hours = sum(r[prefix]["pred_hours"] for r in rows)
    det_hours = sum(r[prefix]["det_hours"] for r in rows)
    return {
        "early_sn": early / n if n else float("nan"),
        "rescue_sn": rescue / n if n else float("nan"),
        "combined_sn": (early + rescue) / n if n else float("nan"),
        "early_false": early_false,
        "fallback_false": fallback_false,
        "pred_hours": pred_hours,
        "det_hours": det_hours,
        "early_fpr": early_false / pred_hours if pred_hours else float("nan"),
        "fallback_fpr": fallback_false / det_hours if det_hours else float("nan"),
        "early_latency": safe_mean([r[prefix]["early_latency"] for r in rows]),
        "rescue_latency": safe_mean([r[prefix]["rescue_latency"] for r in rows]),
    }


def run_patient(args, p, device, out_dir):
    rows = []
    ks = range(len(p.seizures))
    if args.max_folds > 0:
        ks = list(ks)[:args.max_folds]
    for k in ks:
        rows.append(train_fold_gate(args, p, int(k), device, out_dir))
    base = summarize(rows, "base")
    gate = summarize(rows, "gate")
    stage1 = sum(r["stage1_success"] for r in rows) / len(rows)
    rec = {
        "patient": p.name,
        "folds": len(rows),
        "stage1_sn": stage1,
        "base": base,
        "gate": gate,
        "folds_detail": rows,
    }
    print(f"{p.name}: folds={len(rows)} stage1={stage1*100:.2f}% "
          f"base={base['early_sn']*100:.2f}/"
          f"{base['combined_sn']*100:.2f} "
          f"gate={gate['early_sn']*100:.2f}/"
          f"{gate['combined_sn']*100:.2f}", flush=True)
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet")
    ap.add_argument("--out", type=Path,
                    default=Path.home() / "simulation" / "epilepsy_repro_full" /
                    "pdnet_gate_e2e_pilot")
    ap.add_argument("--patients", default="chb03,chb10")
    ap.add_argument("--max-folds", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--alpha", type=float, default=-1.0)
    ap.add_argument("--pred-weight", type=float, default=1.0)
    ap.add_argument("--det-weight", type=float, default=1.0)
    ap.add_argument("--mse-weight", type=float, default=1.0)
    ap.add_argument("--gate-weight", type=float, default=0.5)
    ap.add_argument("--gate-mode", choices=("joint", "frozen"),
                    default="joint",
                    help="joint: train base+gate together; frozen: train base, "
                         "freeze it, then train only gate")
    ap.add_argument("--gate-scope", choices=("both", "rescue"),
                    default="both",
                    help="both: gate early+rescue; rescue: early stays raw, "
                         "only rescue detection is gated")
    ap.add_argument("--base-epochs", type=int, default=0,
                    help="base epochs in frozen mode; 0 uses --epochs")
    ap.add_argument("--gate-epochs", type=int, default=5,
                    help="gate-only epochs after freezing the base")
    ap.add_argument("--gate-lr", type=float, default=1e-3)
    ap.add_argument("--gate-start-epoch", type=int, default=3)
    ap.add_argument("--gate-threshold", type=float, default=0.5)
    ap.add_argument("--gate-dropout", type=float, default=0.3)
    ap.add_argument("--pred-threshold", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=9)
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--gate-sec", type=float, default=3900.0)
    ap.add_argument("--event-gap", type=float, default=2.0)
    ap.add_argument("--refractory", type=float, default=30.0)
    ap.add_argument("--pred-label-min", type=float, default=5.0)
    ap.add_argument("--noise-std", type=float, default=0.05)
    ap.add_argument("--merge-gap", type=float, default=MERGE_GAP)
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
    args.pred_label_sec = int(round(args.pred_label_min * 60.0))
    if args.pred_label_sec <= 0 or args.pred_label_sec > SIH_SEC:
        raise SystemExit("--pred-label-min must be in (0, 120] minutes")

    names = [x.strip() for x in args.patients.split(",") if x.strip()]
    patients = []
    all_rows = []
    for name in names:
        p = load_patient(name, args.root, args.merge_gap)
        build_windows(p, args.pred_label_sec)
        print(f"{name}: files={len(p.files)} seizures={len(p.seizures)} "
              f"windows={len(p.windows)}", flush=True)
        rec = run_patient(args, p, device, args.out)
        patients.append(rec)
        all_rows.extend(rec["folds_detail"])
        (args.out / f"patient_{name}.json").write_text(
            json.dumps(rec, indent=2, default=str))

    stage1 = sum(r["stage1_success"] for r in all_rows) / len(all_rows)
    base = summarize(all_rows, "base")
    gate = summarize(all_rows, "gate")
    out = {
        "pilot": True,
        "patients": names,
        "folds": len(all_rows),
        "stage1_sn": stage1,
        "gate_threshold": float(args.gate_threshold),
        "gate_weight": float(args.gate_weight),
        "gate_mode": args.gate_mode,
        "gate_scope": args.gate_scope,
        "gate_start_epoch": int(args.gate_start_epoch),
        "base_epochs": int(args.base_epochs),
        "gate_epochs": int(args.gate_epochs),
        "gate_lr": float(args.gate_lr),
        "base": base,
        "gate": gate,
        "per_patient": patients,
    }
    (args.out / "pdnet_gate_e2e_summary.json").write_text(
        json.dumps(out, indent=2, default=str))
    print("\n============ E2E GATE PILOT ============")
    print(f"folds={len(all_rows)} stage1={stage1*100:.2f}%")
    for key in ("base", "gate"):
        print(f"{key}: early={out[key]['early_sn']*100:.2f}% "
              f"rescue={out[key]['rescue_sn']*100:.2f}% "
              f"combined={out[key]['combined_sn']*100:.2f}% "
              f"earlyFPR={out[key]['early_fpr']:.4f}/h "
              f"fallbackFPR={out[key]['fallback_fpr']:.4f}/h")
    print("saved:", args.out)


if __name__ == "__main__":
    main()
