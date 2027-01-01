#!/usr/bin/env python
"""P0-5 standalone PDNet training, clean LOSO evaluation and paper-style two-stage simulation.

NEW script; does not modify or overwrite original project code or results.
Inputs are NEW clean float16-uV caches produced by fix_timeline_cache_20261229.py.

Explicit fixes relative to legacy pdnet_full.py:
  1. True ResConv residual shortcuts in detection head; Dropout(0.5) in both heads.
  2. Focal alpha selectable explicitly; default class_balanced alpha=N_neg/(N_pos+N_neg)
     so alpha/(1-alpha)=N_neg/N_pos under Eq.(4). Paper-literal pos_ratio kept for ablation.
  3. GFL uses verified original-GFL branch form (center-only positive term, Gaussian-weighted
     non-center negative terms). Default norm follows printed PDNet Eq.(9) 1/n_c; `sum` option
     matches original GFL code normalization. Effective scale recorded and never hidden.
  4. CSL interictal uses both categories [10,0] in cyclic order; uncertain SIH transition gaps
     get det_cat=-1 and are EXCLUDED from GFL (D_dl known-label subset).
  5. Entire model (both heads/shared stem) trains only on ~excl_mask; test NPZ stores only
     excl_mask windows (heldout +-SIH zone + deterministic extra held-out interictal files),
     so every saved test probability is out-of-sample for BOTH heads.
  6. Prediction postprocessing emits ONE event per sustained k-of-n run (not one per 2 s window).
     Adaptive APT/SOP and optional threshold calibration use ONLY other folds' OOF streams.
  7. Detection event success uses causal alert timestamp in [onset,end]; a pre-onset triggered
     event is never a 0 s latency detection. Macro-patient and pooled metrics both reported.
  8. Paper Fig.5 gating simulated causally on the same domain; detector active fraction and
     analytical branch-MAC reduction reported with explicit formulas, not claimed as wall-clock.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from fix_common_20261229 import (
    FS, PDNET_WIN_SEC, PDNET_CHANNELS, PDNET_PATIENTS,
    PDNetFixed, load_clean_cache_meta, build_clean_patient_windows,
    CleanWindowDataset, make_clean_loader, focal_loss_fixed, gaussian_focal_loss_fixed, csl_vector,
    count_parameters, count_macs, model_size_bytes, binary_auc, set_seed,
    atomic_write_json, atomic_write_text, atomic_save_npz, write_csv, make_zip,
    kofn_alert_events, group_detection_events, domain_intervals_from_mask,
    intersect_intervals, subtract_intervals, merge_intervals, interval_length, interval_hours,
    time_in_intervals, eval_prediction_events, eval_detection_events,
    read_edf_uv_with_policy, safe_torch_load,
)


class MutableEpochBatchSampler:
    """Picklable batch sampler whose index list updates per epoch with persistent workers."""

    def __init__(self, batch_size):
        self.batch_size = int(batch_size)
        self.indices = np.empty(0, dtype=np.int64)
        self.seed = 0

    def set_indices(self, indices, seed):
        self.indices = np.asarray(indices, dtype=np.int64).copy()
        self.seed = int(seed)

    def __iter__(self):
        rng = np.random.default_rng(self.seed)
        idx = self.indices.copy()
        rng.shuffle(idx)
        for i in range(0, len(idx), self.batch_size):
            yield idx[i:i + self.batch_size].tolist()

    def __len__(self):
        return (len(self.indices) + self.batch_size - 1) // self.batch_size


def close_persistent_loader(loader):
    try:
        it = getattr(loader, "_iterator", None)
        if it is not None and hasattr(it, "_shutdown_workers"):
            it._shutdown_workers()
    except Exception:
        pass


def _debiased_ema_target(ensemble, m, epoch):
    # ensemble has been updated (epoch-1) times before epoch starts.
    past = max(1, int(epoch) - 1)
    return (ensemble / (1.0 - m ** past)).detach()


def alpha_from_mode(mode, alpha_value, pos_n, neg_n):
    total = max(1, int(pos_n) + int(neg_n))
    pos_ratio = float(pos_n) / float(total)
    if mode == "class_balanced":
        # Eq.(4): positive term multiplied by alpha -> alpha=N_neg/N balances class mass.
        return float(neg_n) / float(total), pos_ratio
    if mode == "pos_ratio":
        return pos_ratio, pos_ratio
    if mode == "fixed":
        return float(alpha_value), pos_ratio
    raise ValueError(f"unknown alpha mode: {mode}")


def _select_test_inter_files(w, excl_zone_mask, frac, seed):
    file_has_inter = {}
    for fi, pl in zip(w["file_idx"].tolist(), w["pred_label"].tolist()):
        if pl == 0:
            file_has_inter[fi] = file_has_inter.get(fi, 0) + 1
    all_inter_files = sorted(file_has_inter.keys())
    rng = random.Random(int(seed) + 55591)
    # Prefer files that are not entirely inside heldout SIH zone so negatives exist in test.
    extra_pool = []
    for fi in all_inter_files:
        fmask = (w["file_idx"] == fi) & (w["pred_label"] == 0)
        unseen_neg = int(np.sum(fmask & ~excl_zone_mask))
        if unseen_neg > 0:
            extra_pool.append(fi)
    n_extra = max(1, int(round(frac * len(all_inter_files)))) if all_inter_files else 0
    chosen = rng.sample(extra_pool, min(n_extra, len(extra_pool))) if extra_pool else []
    extra_arr = np.isin(w["file_idx"], np.asarray(chosen, dtype=np.int32))
    excl_mask = excl_zone_mask | extra_arr
    return excl_mask, [int(f) for f in sorted(set(chosen))], [int(fi) for fi in all_inter_files]


def _predict_windows(model, meta, w, indices, batch_size, workers, seed):
    indices = np.asarray(indices, dtype=np.int64)
    loader = make_clean_loader(meta, w, indices, int(round(PDNET_WIN_SEC * FS)),
                               batch_size, False, workers, kind="pdnet",
                               norm=False, seed=seed)
    model.eval()
    preds, dets, poss = [], [], []
    ds_ref = loader.dataset
    with torch.no_grad():
        for batch in loader:
            x, _, _, _, _, pos = batch
            x = x.to(device=next(model.parameters()).device, non_blocking=True)
            lp, ld = model(x)
            preds.append(torch.softmax(lp, dim=1)[:, 1].cpu().numpy().astype(np.float32))
            dets.append(torch.sigmoid(ld).cpu().numpy().astype(np.float32))
            poss.append(pos.numpy())
    if workers == 0 and hasattr(ds_ref, "close"):
        ds_ref.close()
    pred = np.concatenate(preds) if preds else np.empty(0, dtype=np.float32)
    det = np.concatenate(dets, axis=0) if dets else np.empty((0, 11), dtype=np.float32)
    ppos = np.concatenate(poss) if poss else np.empty(0, dtype=np.int64)
    assert np.array_equal(ppos, np.arange(len(indices))), "inference order mismatch"
    return pred, det


def train_one_fold(args, meta, w, heldout, patient_pos_idx, device, out_dir, run_macs):
    seizures = meta["evaluable_seizures_abs"]
    onset, end = float(seizures[heldout][0]), float(seizures[heldout][1])
    k = int(heldout)
    json_path = Path(out_dir) / "folds" / f"{meta['patient']}_k{k:03d}.json"
    npz_path = Path(out_dir) / "folds" / f"{meta['patient']}_k{k:03d}_probs.npz"
    ckpt_path = Path(out_dir) / "checkpoints" / f"{meta['patient']}_k{k:03d}.pt"
    if args.resume and json_path.exists() and npz_path.exists():
        print(f"[resume] skip existing fold {meta['patient']} k={k}", flush=True)
        return json.loads(json_path.read_text(encoding="utf-8"))

    fold_seed = int(args.seed) + int(patient_pos_idx) * 1009 + k * 917
    set_seed(fold_seed)
    t0_train = time.time()
    step_sec = float(args.stride_sec if args.stride_sec is not None else PDNET_WIN_SEC)
    # Rebuild labels with this run's label rule/stride to guarantee config consistency.
    w_run = build_clean_patient_windows(
        meta, PDNET_WIN_SEC, fs=FS, pred_label_sec=args.pred_label_sec,
        sih_sec=args.sih_sec, det_interictal_rule=args.det_interictal_rule,
        stride_sec=step_sec)
    lo = onset - args.sih_sec
    hi = end + args.sih_sec
    excl_zone = (w_run["gend"] > lo + 1e-9) & (w_run["gstart"] < hi - 1e-9)
    excl_mask, extra_test_files, all_inter_files = _select_test_inter_files(
        w_run, excl_zone, args.inter_test_frac, fold_seed)
    # Entire model is forbidden from seeing ANY excl_mask window in either head.
    train_allowed = ~excl_mask
    pred_train_mask = train_allowed & w_run["dp"]
    det_train_mask = train_allowed & w_run["det_known"]
    pred_train_idx = np.flatnonzero(pred_train_mask)
    det_pool_pos = np.flatnonzero(det_train_mask & (w_run["det_cat"] >= 4) & (w_run["det_cat"] <= 6))
    det_pool_neg = np.flatnonzero(det_train_mask & ~((w_run["det_cat"] >= 4) & (w_run["det_cat"] <= 6)))
    assert not np.any(excl_mask[pred_train_idx]), "test window leaked into prediction pool"
    assert np.all(w_run["det_cat"][det_pool_neg] >= 0)
    assert not np.any(det_train_mask & excl_mask), "test window leaked into detection pool"

    pos_lab = int(np.sum(w_run["pred_label"][pred_train_idx] == 1))
    neg_lab = int(np.sum(w_run["pred_label"][pred_train_idx] == 0))
    alpha, pos_ratio = alpha_from_mode(args.alpha_mode, args.alpha_value, pos_lab, neg_lab)

    model = PDNetFixed(group_count=args.group_count, dropout=args.dropout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.0)
    n_total = len(w_run["gstart"])
    ensemble = torch.zeros((n_total, 2), device=device)
    dp_train_rows = np.flatnonzero(pred_train_mask)
    dp_train_t = torch.as_tensor(dp_train_rows, dtype=torch.long, device=device)
    m_mom = float(args.momentum)
    m = float(args.momentum)

    det_resample_pool = random.Random(fold_seed + 31337)
    last_det_sel_count = 0
    history = []
    # One dataset/worker pool per fold; each epoch only swaps sampler indices.
    all_row_indices = np.arange(n_total, dtype=np.int64)
    train_ds = CleanWindowDataset(meta, w_run, all_row_indices, int(round(PDNET_WIN_SEC * FS)), kind="pdnet", norm=args.window_norm)
    epoch_sampler = MutableEpochBatchSampler(args.batch_size)
    loader = torch.utils.data.DataLoader(
        train_ds, batch_sampler=epoch_sampler, num_workers=args.workers,
        pin_memory=torch.cuda.is_available(), persistent_workers=(args.workers > 0))
    for epoch in range(1, args.epochs + 1):
        model.train()
        te = time.time()
        # Epoch-level deterministic negative resampling among KNOWN non-ictal D_dl samples.
        if args.legacy_det_batch or len(det_pool_pos) == 0:
            det_sel_mask = np.zeros(n_total, dtype=bool)
            use_resample = False
        else:
            k_pos = min(len(det_pool_pos), len(det_pool_neg))
            chosen_neg = det_resample_pool.sample(det_pool_neg.tolist(), k_pos)
            det_sel_mask = np.zeros(n_total, dtype=bool)
            det_sel_mask[det_pool_pos.tolist() + chosen_neg] = True
            use_resample = True
        last_det_sel_count = int(det_sel_mask.sum())
        union_idx = np.unique(np.concatenate([pred_train_idx, np.flatnonzero(det_sel_mask)])).astype(np.int64)
        if len(union_idx) == 0:
            raise RuntimeError(f"{meta['patient']} fold {k}: empty joint training set")
        epoch_sampler.set_indices(union_idx, fold_seed + epoch * 101)
        target_all = _debiased_ema_target(ensemble, m_mom, epoch)
        new_pred = torch.zeros_like(ensemble)
        if epoch == 1:
            omega = 0.0
        else:
            t_r = float(epoch - 1)
            t_th = max(1.0, float(args.t_th))
            omega = float(args.omega_max) * math.exp(-5.0 * (1.0 - min(t_r, t_th) / t_th) ** 2) if t_r <= t_th else float(args.omega_max)
        ep_p = ep_d = ep_m = 0.0
        nb = 0
        ds_ref = loader.dataset
        for x, pl, dt, _, _, pos in loader:
            x = x.to(device, non_blocking=True)
            pl = pl.to(device, non_blocking=True)
            dt = dt.to(device, non_blocking=True)
            # Dataset built with indices=arange(n_total), so returned pos IS the global row index.
            row_np = pos.numpy()
            row_t = pos.to(device)
            if args.noise_std > 0:
                x = x + torch.randn(x.shape, dtype=x.dtype, device=x.device) * float(args.noise_std)
            logits_p, logits_d = model(x)
            loss_p = focal_loss_fixed(logits_p, pl, alpha, gamma=args.gamma)
            loss = float(args.pred_weight) * loss_p
            ld_val = 0.0
            if not args.pred_only and args.det_weight > 0:
                if use_resample:
                    sel_d_np = det_sel_mask[row_np]
                    sel_d = torch.as_tensor(sel_d_np, device=device)
                    if bool(sel_d.any()):
                        loss_d = gaussian_focal_loss_fixed(logits_d[sel_d], dt[sel_d], beta=args.gfl_beta,
                                                           lam=args.gfl_lam, norm=args.gfl_norm)
                    else:
                        loss_d = logits_d.sum() * 0.0
                else:
                    # Legacy ablation option: batch-balanced positives/negatives (known labels only).
                    dk = torch.tensor(w_run["det_known"][row_np], device=device)
                    isic = torch.tensor(((w_run["det_cat"][row_np] >= 4) & (w_run["det_cat"][row_np] <= 6)), device=device)
                    sel_d = torch.zeros_like(dk)
                    pi = (torch.nonzero(dk & isic, as_tuple=False).flatten())
                    ni = (torch.nonzero(dk & ~isic, as_tuple=False).flatten())
                    if len(pi) > 0 and len(ni) > 0:
                        kk = min(len(pi), len(ni))
                        perm_n = ni[torch.randperm(len(ni), device=device)[:kk]]
                        sel_d[torch.cat([pi, perm_n])] = True
                    if bool(sel_d.any()):
                        loss_d = gaussian_focal_loss_fixed(logits_d[sel_d], dt[sel_d], beta=args.gfl_beta,
                                                           lam=args.gfl_lam, norm=args.gfl_norm)
                    else:
                        loss_d = logits_d.sum() * 0.0
                loss = loss + float(args.det_weight) * loss_d
                ld_val = float(loss_d.detach().item())
            loss_m = logits_p.sum() * 0.0
            if epoch > 1 and omega > 0 and args.mse_weight > 0:
                if args.mse_domain == "all_dp":
                    sel_m = torch.as_tensor(w_run["dp"][row_np], device=device)
                else:
                    sel_m = torch.as_tensor(w_run["unlabeled"][row_np], device=device)
                if bool(sel_m.any()):
                    mse_vec = ((target_all[row_t][sel_m] - torch.softmax(logits_p, dim=1)[sel_m]) ** 2).sum(dim=1)
                    loss_m = mse_vec.mean()
                    loss = loss + float(args.mse_weight) * omega * loss_m
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            with torch.no_grad():
                p_all = torch.softmax(logits_p, dim=1).detach()
                m_dp_b = torch.as_tensor(w_run["dp"][row_np], device=device)
                new_pred[row_t[m_dp_b]] = p_all[m_dp_b]
            ep_p += float(loss_p.detach().item())
            ep_d += ld_val
            ep_m += float(loss_m.detach().item()) if torch.is_tensor(loss_m) else 0.0
            nb += 1
        _ = ds_ref
        # Epoch-end temporal ensemble update on ALL Dp training rows (every row was visited).
        with torch.no_grad():
            ensemble[dp_train_t] = m * ensemble[dp_train_t] + (1.0 - m) * new_pred[dp_train_t]
        history.append({"epoch": epoch, "loss_p": ep_p / max(1, nb), "loss_d": ep_d / max(1, nb),
                        "loss_mse": ep_m / max(1, nb), "omega": omega,
                        "sec": time.time() - te, "det_selected": last_det_sel_count})
        print(f"[{meta['patient']} k={k}] epoch {epoch}/{args.epochs} "
              f"Lp={ep_p/max(1,nb):.4f} Ld={ep_d/max(1,nb):.4f} Lm={ep_m/max(1,nb):.4f} "
              f"w={omega:.3f} a={alpha:.4f} batch_n={nb} {time.time()-te:.1f}s", flush=True)

    close_persistent_loader(loader)
    train_ds.close()
    del loader
    gc.collect()

    test_idx = np.flatnonzero(excl_mask)
    pred, det = _predict_windows(model, meta, w_run, test_idx, args.eval_batch, args.workers, fold_seed + 99991)
    y_pl = w_run["pred_label"][test_idx]
    pos_c, neg_c = int(np.sum(y_pl == 1)), int(np.sum(y_pl == 0))
    auc_clean = binary_auc(y_pl[(y_pl == 0) | (y_pl == 1)], pred[(y_pl == 0) | (y_pl == 1)]) if pos_c > 0 and neg_c > 0 else float("nan")

    t_end = w_run["gend"][test_idx].astype(np.float64)
    t_start_arr = w_run["gstart"][test_idx].astype(np.float64)
    seg_file = w_run["seg_id"][test_idx].astype(np.int64)
    assert np.all(np.diff(t_start_arr) >= -1e-6), "test windows not chronological"
    atomic_save_npz(npz_path, pred=pred, det=det, times=t_end, t_start=t_start_arr,
                    seg_id=seg_file, pred_label=y_pl,
                    det_cat=w_run["det_cat"][test_idx], onset=np.float64(onset), end=np.float64(end),
                    heldout=np.int64(k), step_sec=np.float64(step_sec))

    train_config = {
        "epochs": args.epochs, "alpha_mode": args.alpha_mode, "alpha_value": args.alpha_value,
        "alpha_used": alpha, "pos_ratio_train": pos_ratio,
        "gfl_beta": args.gfl_beta, "gfl_lam": args.gfl_lam, "gfl_norm": args.gfl_norm,
        "pred_weight": args.pred_weight, "det_weight": args.det_weight,
        "mse_weight": args.mse_weight, "mse_domain": args.mse_domain, "momentum": m_mom,
        "omega_max": args.omega_max, "t_th": args.t_th,
        "pred_label_sec": args.pred_label_sec, "sih_sec": args.sih_sec,
        "det_interictal_rule": args.det_interictal_rule, "stride_sec": step_sec,
        "group_count": args.group_count, "dropout": args.dropout, "lr": args.lr,
        "batch_size": args.batch_size, "window_norm": args.window_norm, "noise_std": args.noise_std,
        "inter_test_frac": args.inter_test_frac,
    }
    # Store cache-relative file names of extra held-out test files for audit.
    extra_test_file_names = [meta["files"][int(i)]["file"] for i in extra_test_files]
    fj = {
        "patient": meta["patient"], "heldout": k,
        "seizure_onset": onset, "seizure_end": end, "onset": onset, "end": end,
        "n_global_evaluable_seizures": len(seizures),
        "train_pred_windows": int(len(pred_train_idx)),
        "train_det_pos_pool": int(len(det_pool_pos)),
        "train_det_neg_pool": int(len(det_pool_neg)),
        "test_unseen_windows": int(len(test_idx)),
        "test_pos_label_windows": pos_c, "test_neg_label_windows": neg_c,
        "test_oof_auc_clean": auc_clean,
        "extra_test_inter_files": extra_test_file_names,
        "inter_test_files_disjoint_from_train": True,
        "npz": str(npz_path), "step_sec": step_sec, "win_sec": PDNET_WIN_SEC,
        "fold_seed": fold_seed, "train_config": train_config,
        "train_macs_model": run_macs,
        "train_seconds": time.time() - t0_train, "history": history,
        "checkpoint": str(ckpt_path) if args.save_checkpoints else None,
    }
    if args.save_checkpoints:
        ckpt = {
            "model_kind": "pdnet_fixed_resconv_v1",
            "state_dict": model.state_dict(),
            "group_count": int(args.group_count), "dropout": float(args.dropout),
            "channels": meta["channels"], "unit": "uV", "fs": FS, "win_sec": PDNET_WIN_SEC,
            "filter": meta.get("filter", "0.5-45Hz order10 butter"),
            "filter_phase": meta.get("filter_phase", "zero"),
            "missing_policy": meta.get("missing_policy", "skip"),
            "stride_sec": step_sec, "patient": meta["patient"], "heldout": k,
            "train_config": train_config,
        }
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = ckpt_path.parent / f".tmp_{os.getpid()}_{ckpt_path.name}"
        torch.save(ckpt, tmp)
        os.replace(tmp, ckpt_path)
    atomic_write_json(json_path, fj)
    print(f"[fold done] {meta['patient']} k={k}/{len(seizures)} train_pred={len(pred_train_idx)} test_unseen={len(test_idx)} pos/neg={pos_c}/{neg_c} AUC_oof={auc_clean:.4f} sec={fj['train_seconds']:.1f}", flush=True)
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return fj


def workers_cleanup_needed(workers):
    return int(workers) == 0


def run_train(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_root)
    requested = [x.strip() for x in args.patients.split(",") if x.strip()] if args.patients else list(PDNET_PATIENTS)
    shard_patients = [p for i, p in enumerate(requested) if i % args.num_shards == args.shard]
    # Expected fold counts for full selected scope (read meta only).
    total_scope_folds = 0
    shard_scope_folds = 0
    for i, p in enumerate(requested):
        pm = load_clean_cache_meta(cache_root / p)
        nf = len(pm["evaluable_seizures_abs"]) if args.max_folds <= 0 else min(args.max_folds, len(pm["evaluable_seizures_abs"]))
        total_scope_folds += nf
        if i % args.num_shards == args.shard:
            shard_scope_folds += nf
    print(f"[scope] requested_patients={len(requested)} shard={args.shard}/{args.num_shards} shard_patients={len(shard_patients)} total_scope_folds={total_scope_folds} shard_scope_folds={shard_scope_folds}", flush=True)
    print(f"[scope] shard patient list: {','.join(shard_patients)}", flush=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    # Measure model branch MACs once on a fresh deterministic reference model.
    set_seed(args.seed)
    ref_model = PDNetFixed(group_count=args.group_count, dropout=args.dropout)
    x_probe = torch.randn(1, 16, 512)
    s_macs = count_macs(ref_model.shared, x_probe)
    with torch.no_grad():
        f_probe = ref_model.shared(x_probe)
    p_macs = count_macs(ref_model.pred, f_probe)
    d_macs = count_macs(ref_model.det, f_probe)
    run_macs = {"shared_macs": s_macs, "shared_plus_pred_macs": s_macs + p_macs,
                "shared_plus_det_macs": s_macs + d_macs,
                "params_total": count_parameters(ref_model),
                "params_shared": count_parameters(ref_model.shared),
                "params_pred_head": count_parameters(ref_model.pred),
                "params_det_head": count_parameters(ref_model.det),
                "model_size_bytes_train": model_size_bytes(ref_model)}
    print(f"[model profile] {run_macs} (paper reference: 5.34k/2.43M pred, 44.57k/7.37M det)", flush=True)
    del ref_model

    cfg_record = {"cache_root": str(cache_root), "mode_name": args.mode_name, "train_config": {
        "epochs": args.epochs, "alpha_mode": args.alpha_mode, "alpha_value": args.alpha_value,
        "gfl_norm": args.gfl_norm, "gfl_beta": args.gfl_beta, "gfl_lam": args.gfl_lam,
        "pred_weight": args.pred_weight, "det_weight": args.det_weight, "mse_weight": args.mse_weight,
        "mse_domain": args.mse_domain, "pred_label_sec": args.pred_label_sec, "sih_sec": args.sih_sec,
        "det_interictal_rule": args.det_interictal_rule, "stride_sec": args.stride_sec if args.stride_sec is not None else PDNET_WIN_SEC,
        "group_count": args.group_count, "dropout": args.dropout, "lr": args.lr, "batch_size": args.batch_size,
        "inter_test_frac": args.inter_test_frac}, "macs": run_macs}
    atomic_write_json(out_dir / f"run_config_shard{args.shard}.json", cfg_record)

    for local_i, pname in enumerate(shard_patients):
        meta = load_clean_cache_meta(cache_root / pname)
        w = build_clean_patient_windows(meta, PDNET_WIN_SEC, fs=FS, pred_label_sec=args.pred_label_sec,
                                        sih_sec=args.sih_sec, det_interictal_rule=args.det_interictal_rule,
                                        stride_sec=args.stride_sec if args.stride_sec is not None else PDNET_WIN_SEC)
        pos_in_requested = requested.index(pname)
        n_seiz = len(meta["evaluable_seizures_abs"])
        ks = list(range(n_seiz))
        if args.max_folds > 0:
            ks = ks[:args.max_folds]
        print(f"[patient] {pname} ({local_i+1}/{len(shard_patients)} of shard) evaluable_folds_total={n_seiz} running_folds={len(ks)}", flush=True)
        for k in ks:
            train_one_fold(args, meta, w, k, pos_in_requested, device, out_dir, run_macs)
        del w
        gc.collect()
    if args.mode == "run" and args.num_shards == 1:
        run_postprocess(args)
    else:
        print("[train done] 本 shard 完成；所有 shard 完成后单独运行 --mode postprocess（不要合并部分 fold 当全量）。", flush=True)


def _fold_stream_arrays(npz_path):
    z = np.load(npz_path)
    times = z["times"].astype(np.float64)
    seg_raw = z["seg_id"].astype(np.int64)
    from fix_common_20261229 import contiguous_segment_ids
    seg = contiguous_segment_ids(times, seg_raw, expected_dt=float(z["step_sec"]))
    return {
        "times": times, "seg": seg, "pred": z["pred"].astype(np.float64),
        "det": z["det"].astype(np.float64), "pred_label": z["pred_label"].astype(np.int8),
        "onset": float(z["onset"]), "end": float(z["end"]),
        "step_sec": float(z["step_sec"]),
    }


def _ref_alert_times(st, thr, k, n, refractory, event_merge_inactive=0):
    ev = kofn_alert_events(st["times"], st["pred"], k, n, thr,
                           refractory=refractory, seg_ids=st["seg"],
                           expected_dt=st["step_sec"], merge_inactive_windows=event_merge_inactive)
    return ev, [e["t"] for e in ev]


def _domain_and_ictal(st, all_seiz):
    dom = domain_intervals_from_mask(st["times"], np.ones(len(st["times"]), dtype=bool), st["step_sec"])
    return dom, all_seiz


def simulate_gated_detector(st, det_events_all, domain_intervals, all_ictal, active_intervals,
                            target_onset, target_end):
    # Map active intervals to window mask on this stream
    active_mask = time_in_intervals(st["times"], active_intervals)
    gated_events = group_detection_events(
        st["times"], st["det"], seg_ids=st["seg"], expected_dt=st["step_sec"],
        event_gap=st["eff_event_gap"], refractory=st["refr_ref"],
        decision=st["det_decision"], prob_threshold=st["det_prob_threshold"],
        active_mask=active_mask)
    dom = domain_intervals
    false_domain_full = subtract_intervals(dom, all_ictal)
    ts = np.array([e["t"] for e in gated_events], dtype=np.float64) if gated_events else np.empty(0)
    in_dom = time_in_intervals(ts, dom)
    ts_dom = ts[in_dom]
    sel_hit = (ts_dom >= target_onset - 1e-6) & (ts_dom <= target_end + 1e-6)
    ok = bool(sel_hit.any())
    lat = float(ts_dom[sel_hit].min() - target_onset) if ok else float("nan")
    fa_source = intersect_intervals(false_domain_full, active_intervals)
    n_fa = int(time_in_intervals(ts_dom, fa_source).sum()) if len(fa_source) else 0
    full_nonictal_h = interval_hours(false_domain_full)
    dom_h = interval_hours(dom)
    act_h = interval_hours(active_intervals)
    return {
        "success": ok, "latency": lat, "false_events": n_fa,
        "monitoring_nonictal_hours": full_nonictal_h,
        "active_hours": act_h, "domain_hours": dom_h,
        "detector_active_fraction": (act_h / dom_h) if dom_h > 0 else float("nan"),
        "gated_event_count": len(gated_events),
    }


def _simulate_gate_intervals(st, alert_times, all_seiz, target_onset, target_end,
                             sop_sec, apt_sec, gate_style, allow_ictal_trigger):
    intervals_by_seg = {}
    dom = domain_intervals_from_mask(st["times"], np.ones(len(st["times"]), dtype=bool), st["step_sec"])
    for t in alert_times:
        t = float(t)
        close_t = None
        opened = False
        if gate_style == "preictal_only":
            if target_onset - sop_sec <= t < target_onset:
                opened = True
                close_t = target_end
        elif gate_style == "paper_fig5":
            # Any predictor alarm opens gate. True preictal holds until seizure end;
            # false predictor alarm closes after APT. Optional ictal prediction trigger
            # replicates paper's 4 ictal-trigger cases explicitly.
            matched = False
            for s, e in all_seiz:
                if s - sop_sec <= t < s:
                    opened = True
                    close_t = e
                    matched = True
                    break
            if not matched and allow_ictal_trigger:
                for s, e in all_seiz:
                    if s <= t < e:
                        opened = True
                        close_t = e
                        matched = True
                        break
            if not matched:
                opened = True
                close_t = t + max(1.0, float(apt_sec))
        else:
            raise ValueError(gate_style)
        if opened and close_t is not None and close_t > t:
            # Find segment of t from stream index
            idxs = np.flatnonzero(np.abs(st["times"] - t) < 1e-6)
            if len(idxs) == 0:
                continue
            sg = int(st["seg"][idxs[0]])
            intervals_by_seg.setdefault(sg, []).append((t, close_t))
    merged_all = []
    for sg, ivs in intervals_by_seg.items():
        merged_all.extend(merge_intervals(ivs, gap=0.0))
    active = intersect_intervals(merged_all, dom)
    return active


def run_postprocess(args):
    out_dir = Path(args.out)
    fold_jsons = sorted((out_dir / "folds").glob("*.json"))
    if not fold_jsons:
        raise SystemExit(f"no fold JSONs in {out_dir / 'folds'}")
    folds = [json.loads(p.read_text(encoding="utf-8")) for p in fold_jsons]
    # Verify shard training configs agree on critical model/label hyperparameters.
    cfg_files = sorted(out_dir.glob("run_config_shard*.json"))
    if cfg_files:
        cfgs = [json.loads(p.read_text(encoding="utf-8")) for p in cfg_files]
        base_tc = cfgs[0]["train_config"]
        for c in cfgs[1:]:
            if c["train_config"] != base_tc:
                raise SystemExit("run_config_shard*.json train_config 不一致；禁止把不同配置结果聚合在一起。")
        cache_root = Path(cfgs[0]["cache_root"])
        macs_ref = cfgs[0]["macs"]
    else:
        cache_root = Path(args.cache_root)
        macs_ref = folds[0].get("train_macs_model", {})

    by_pat = {}
    for f in folds:
        by_pat.setdefault(f["patient"], {})[int(f["heldout"])] = f

    requested = [x.strip() for x in args.patients.split(",") if x.strip()] if args.patients else sorted(by_pat.keys())
    if not args.allow_partial:
        for p in requested:
            if p not in by_pat:
                raise SystemExit(f"缺少病人 {p} 的全部 fold 结果；拒绝把部分病人当全量。若仅为 pilot 请显式加 --allow-partial。")
    else:
        requested = [p for p in requested if p in by_pat]

    streams = {}
    meta_by_pat = {}
    for p in requested:
        meta_by_pat[p] = load_clean_cache_meta(cache_root / p)
        by_pat[p] = dict(sorted(by_pat[p].items()))
        ks = sorted(by_pat[p].keys())
        if not args.allow_partial:
            exp_n = len(meta_by_pat[p]["evaluable_seizures_abs"])
            if ks != list(range(exp_n)):
                raise SystemExit(f"{p} 已完成 fold 索引 {ks} != 预期 0..{exp_n-1}；拒绝部分 fold 冒充全量。")
        for k in ks:
            st = _fold_stream_arrays(by_pat[p][k]["npz"])
            st["eff_event_gap"] = float(args.event_gap if args.event_gap is not None else max(st["step_sec"], 2.0))
            st["refr_ref"] = float(args.refractory)
            st["det_decision"] = args.det_decision
            st["det_prob_threshold"] = args.det_prob_threshold
            streams[(p, k)] = st

    sop_max = float(args.sop_max_sec)
    # Pass 1: reference alerts at fixed SOP reference threshold for OOF APT/SOP.
    ref_alerts = {}
    for key, st in streams.items():
        _, ts = _ref_alert_times(st, args.sop_ref_threshold, args.k, args.n, args.pred_refractory_sec)
        ref_alerts[key] = ts
    sops, apts, apt_src = {}, {}, {}
    for (p, k), st in streams.items():
        s0 = st["onset"]
        leads = []
        for (p2, k2), st2 in streams.items():
            if p2 != p or k2 == k:
                continue
            g0 = st2["onset"]
            cand = [t for t in ref_alerts[(p2, k2)] if g0 - sop_max <= t < g0]
            if cand:
                leads.append(g0 - min(cand))
        apt = float(np.mean(leads)) if leads else float(args.fallback_sop_sec)
        apts[(p, k)] = min(sop_max, max(0.0, apt))
        sops[(p, k)] = min(sop_max, max(0.0, apts[(p, k)]))
        apt_src[(p, k)] = "OOF_other_folds_mean" if leads else "fallback_no_other_fold_leads"

    # Threshold grids: fixed vs OOF-calibrated on OTHER folds only.
    grid = [float(x) for x in args.threshold_grid.split(",") if x.strip()]
    threshold_modes = ["fixed", "calibrate_oof"] if args.include_oof_calibrated else ["fixed"]
    calib_table = {}

    systems_all = {}
    per_patient_rows = []
    for tmode in threshold_modes:
        # Per fold chosen threshold
        thr_fold = {}
        for (p, k), st in streams.items():
            if tmode == "fixed":
                thr_fold[(p, k)] = float(args.pred_threshold)
                continue
            best_th, best_key = None, None
            rows_c = []
            for th in grid:
                hits_s = fa_s = 0
                fh_s = 0.0
                for (p2, k2), st2 in streams.items():
                    if p2 != p or k2 == k:
                        continue
                    ev, ts = _ref_alert_times(st2, th, args.k, args.n, args.pred_refractory_sec)
                    dom, all_ictal = _domain_and_ictal(st2, meta_by_pat[p2]["all_global_seizures_abs"])
                    target = [(st2["onset"] - sops[(p2, k2)], st2["onset"])]
                    exc = merge_intervals(target + all_ictal)
                    r = eval_prediction_events(ev, dom, target, exc)
                    hits_s += r["n_hits"]
                    fa_s += r["false_events"]
                    fh_s += r["false_hours"]
                n_t = sum(1 for (p2, k2) in streams if p2 == p and k2 != k)
                if n_t == 0:
                    # No other folds: cannot calibrate without leakage -> use fixed default and mark.
                    best_th = float(args.pred_threshold)
                    break
                sn_o = hits_s / max(1, n_t)
                far_o = fa_s / fh_s if fh_s > 0 else float("inf")
                rows_c.append({"threshold": th, "other_fold_sn": sn_o, "other_fold_far_pooled": far_o})
            if n_t == 0:
                thr_fold[(p, k)] = best_th
                calib_table[f"{p}_{k}_{tmode}"] = {"fallback_no_other_folds": True, "chosen": best_th}
                continue
            ok_rows = [r for r in rows_c if r["other_fold_far_pooled"] <= args.calib_target_far]
            pool_r = ok_rows if ok_rows else rows_c
            chosen_r = max(pool_r, key=lambda r: (r["other_fold_sn"], -r["other_fold_far_pooled"], -abs(r["threshold"] - args.pred_threshold)))
            thr_fold[(p, k)] = float(chosen_r["threshold"])
            calib_table[f"{p}_k{k}_{tmode}"] = {"target_met": bool(ok_rows), "chosen": chosen_r["threshold"], "candidates": rows_c}

        # Collect per-patient and fold-level results for four system types
        sys_names = ["prediction_preictal", "detector_alone",
                     "two_stage_paper_fig5_ictal_tolerant", "two_stage_preictal_only"]
        agg = {s: {"patients": {}, "fold_rows": []} for s in sys_names}
        for p in requested:
            p_ks = sorted(by_pat[p].keys())
            all_seiz = meta_by_pat[p]["all_global_seizures_abs"]
            p_fold_metrics = {s: [] for s in sys_names}
            for k in p_ks:
                st = streams[(p, k)]
                th = thr_fold[(p, k)]
                ev, alert_ts = _ref_alert_times(st, th, args.k, args.n, args.pred_refractory_sec)
                dom, all_ictal = _domain_and_ictal(st, all_seiz)
                target_w = [(st["onset"] - sops[(p, k)], st["onset"])]
                exc_pred = merge_intervals(target_w + all_ictal)
                pr = eval_prediction_events(ev, dom, target_w, exc_pred)
                # Window-level clean OOF AUC on labels 0/1 in unseen test domain
                yl = st["pred_label"]
                m_auc = (yl == 0) | (yl == 1)
                auc_v = binary_auc(yl[m_auc], st["pred"][m_auc]) if m_auc.sum() and len(np.unique(yl[m_auc])) == 2 else float("nan")

                # Detector alone on identical domain & probabilities
                dev_alone = group_detection_events(
                    st["times"], st["det"], seg_ids=st["seg"], expected_dt=st["step_sec"],
                    event_gap=st["eff_event_gap"], refractory=st["refr_ref"],
                    decision=st["det_decision"], prob_threshold=st["det_prob_threshold"])
                det_r = eval_detection_events(dev_alone, dom, [(st["onset"], st["end"])], all_ictal,
                                              max_latency_sec=args.max_det_latency_sec)
                m_pred = {
                    "hit": bool(pr["hits"][0]) if pr["hits"] else False,
                    "lead_sec": pr["leads_from_window_end_sec"][0] if pr["hits"] and pr["hits"][0] else float("nan"),
                    "false_events": pr["false_events"], "false_hours": pr["false_hours"],
                    "auc": auc_v, "sop": sops[(p, k)], "apt": apts[(p, k)], "threshold": th,
                    "domain_hours": interval_hours(dom),
                }
                m_det = {
                    "hit": bool(det_r["successes"][0]) if det_r["successes"] else False,
                    "latency": det_r["latencies"][0] if det_r["latencies"] and det_r["successes"][0] else float("nan"),
                    "false_events": det_r["false_events"], "false_hours": det_r["false_hours"],
                    "domain_hours": interval_hours(dom),
                }
                # Paper-style gated two-stage variants on same probabilities/domain
                active_paper = _simulate_gate_intervals(
                    st, alert_ts, all_seiz, st["onset"], st["end"], sops[(p, k)], apts[(p, k)],
                    "paper_fig5", allow_ictal_trigger=True)
                st_g = dict(st)
                g_paper = simulate_gated_detector(st_g, dev_alone, dom, all_ictal, active_paper, st["onset"], st["end"])
                active_pre = _simulate_gate_intervals(
                    st, alert_ts, all_seiz, st["onset"], st["end"], sops[(p, k)], apts[(p, k)],
                    "preictal_only", allow_ictal_trigger=False)
                g_pre = simulate_gated_detector(st_g, dev_alone, dom, all_ictal, active_pre, st["onset"], st["end"])

                m_paper = {
                    "hit": bool(g_paper["success"]), "latency": g_paper["latency"],
                    "false_events": g_paper["false_events"],
                    "monitoring_nonictal_hours": g_paper["monitoring_nonictal_hours"],
                    "detector_active_fraction": g_paper["detector_active_fraction"],
                }
                m_pre = {
                    "hit": bool(g_pre["success"]), "latency": g_pre["latency"],
                    "false_events": g_pre["false_events"],
                    "monitoring_nonictal_hours": g_pre["monitoring_nonictal_hours"],
                    "detector_active_fraction": g_pre["detector_active_fraction"],
                }
                p_fold_metrics["prediction_preictal"].append(m_pred)
                p_fold_metrics["detector_alone"].append(m_det)
                p_fold_metrics["two_stage_paper_fig5_ictal_tolerant"].append(m_paper)
                p_fold_metrics["two_stage_preictal_only"].append(m_pre)
                for sname in sys_names:
                    agg[sname]["fold_rows"].append(p_fold_metrics[sname][-1])

            for sname in sys_names:
                fms = p_fold_metrics[sname]
                n_f = len(fms)
                if sname == "prediction_preictal":
                    hits_cnt = int(sum(m["hit"] for m in fms))
                    sn = hits_cnt / n_f
                    fa_s = sum(m["false_events"] for m in fms)
                    fh_s = sum(m["false_hours"] for m in fms)
                    far = fa_s / fh_s if fh_s > 0 else float("nan")
                    lat_vals = [m["lead_sec"] for m in fms if not math.isnan(m["lead_sec"])]
                    auc_vals = [m["auc"] for m in fms if not math.isnan(m["auc"])]
                    rec = {"sn": sn, "hits": hits_cnt, "far": far,
                           "auc": float(np.mean(auc_vals)) if auc_vals else float("nan"),
                           "lead_sec": float(np.mean(lat_vals)) if lat_vals else float("nan"),
                           "n": n_f, "fa": fa_s, "hours": fh_s}
                else:
                    hits_cnt = int(sum(m["hit"] for m in fms))
                    sn = hits_cnt / n_f
                    fa_sum = sum(m["false_events"] for m in fms)
                    h_sum = sum(m["monitoring_nonictal_hours"] if "monitoring_nonictal_hours" in m else m["false_hours"] for m in fms)
                    far = fa_sum / h_sum if h_sum > 0 else float("nan")
                    lvals = [m["latency"] for m in fms if not math.isnan(m["latency"])]
                    rec = {"sn": sn, "hits": hits_cnt, "far": far,
                           "latency": float(np.mean(lvals)) if lvals else float("nan"),
                           "n": n_f, "fa": fa_sum, "hours": h_sum}
                    if "detector_active_fraction" in fms[0]:
                        rec["active_fraction"] = sum(m["detector_active_fraction"] for m in fms) / n_f
                agg[sname]["patients"][p] = rec

        systems_all[tmode] = {}
        for sname in sys_names:
            p_recs = list(agg[sname]["patients"].values())
            n_p = len(p_recs)
            n_folds_tot = sum(r["n"] for r in p_recs)
            if sname == "prediction_preictal":
                # Macro over patients of patient Sn, FAR, AUC; micro hits over all folds
                tot_hit = sum(r["hits"] for r in p_recs)
                systems_all[tmode][sname] = {
                    "sn_patient_macro": float(np.mean([r["sn"] for r in p_recs])),
                    "sn_fold_micro": tot_hit / max(1, n_folds_tot),
                    "far_patient_macro": float(np.nanmean([r["far"] for r in p_recs])),
                    "far_pooled_fold_domains": float(sum(r["fa"] for r in p_recs) / sum(r["hours"] for r in p_recs)),
                    "auc_oof_patient_macro": float(np.nanmean([r["auc"] for r in p_recs])),
                    "mean_lead_sec_over_predicted": float(np.nanmean([r["lead_sec"] for r in p_recs])),
                    "total_false_events": int(sum(r["fa"] for r in p_recs)),
                    "total_false_hours": float(sum(r["hours"] for r in p_recs)),
                    "folds": n_folds_tot, "patients": n_p,
                }
            else:
                tot_hit = sum(r["hits"] for r in p_recs)
                lats_p = [r["latency"] for r in p_recs if not math.isnan(r["latency"])]
                out_s = {
                    "sn_patient_macro": float(np.mean([r["sn"] for r in p_recs])),
                    "sn_fold_micro": tot_hit / max(1, n_folds_tot),
                    "far_patient_macro": float(np.nanmean([r["far"] for r in p_recs])),
                    "far_pooled_fold_domains": float(sum(r["fa"] for r in p_recs) / sum(r["hours"] for r in p_recs)),
                    "latency_patient_macro": float(np.mean(lats_p)) if lats_p else float("nan"),
                    "total_false_events": int(sum(r["fa"] for r in p_recs)),
                    "total_false_monitoring_hours": float(sum(r["hours"] for r in p_recs)),
                    "folds": n_folds_tot, "patients": n_p,
                }
                if "active_fraction" in p_recs[0]:
                    af = float(np.mean([r["active_fraction"] for r in p_recs]))
                    out_s["detector_active_fraction_patient_macro"] = af
                systems_all[tmode][sname] = out_s

        # Analytical MACs estimate using paper's alternating runtime formula (explicit, not measured wall time)
        if macs_ref and "shared_plus_pred_macs" in macs_ref:
            pm_macs = float(macs_ref["shared_plus_pred_macs"])
            dm_macs = float(macs_ref["shared_plus_det_macs"])
            for tname in ("two_stage_paper_fig5_ictal_tolerant", "two_stage_preictal_only"):
                af = systems_all[tmode][tname]["detector_active_fraction_patient_macro"]
                avg_macs = (1.0 - af) * pm_macs + af * dm_macs
                systems_all[tmode][tname]["analytical_avg_macs_paper_runtime_formula"] = avg_macs
                systems_all[tmode][tname]["analytical_mac_reduction_vs_detector_alone"] = 1.0 - avg_macs / dm_macs

        # Per-patient CSV rows
        for p in requested:
            row = {"threshold_mode": tmode, "patient": p, "folds": len(by_pat[p])}
            for sname in sys_names:
                r = agg[sname]["patients"][p]
                row[f"{sname}_sn"] = r["sn"]
                row[f"{sname}_far"] = r["far"]
                row[f"{sname}_aux"] = r.get("latency", r.get("lead_sec", r.get("auc")))
            per_patient_rows.append(row)

    summary = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mode": "clean_PDNet_LOSO_event_metrics_and_two_stage",
        "patients": len(requested), "total_folds": sum(len(by_pat[p]) for p in requested),
        "allow_partial_pilot_flag": bool(args.allow_partial),
        "evaluation_rules": {
            "test_domain": "per-fold excl_mask windows never used in either head's training",
            "prediction_event_definition": "one event per sustained k-of-n true run (adjacent windows; merge_inactive=0), event timestamp = first qualifying window end",
            "sop_definition": "SOP=APT capped at sop_max; APT from OTHER folds' own heldout OOF reference alerts; fallback only when no leads",
            "fixed_threshold": args.pred_threshold,
            "oof_calibration": "chosen on other folds' OOF streams only (no fold k labels); candidate table saved separately",
            "detection_alert_timestamp": "first positive window end (causal availability), events classified by t_alert",
            "pre_onset_trigger_policy": "t_alert < onset is never a 0 s detection success; if t_alert in non-ictal domain it counts as false event",
            "far_denominator": "full non-ictal monitoring hours of domain (for two-stage) or matched prediction non-target non-ictal domain (for prediction); both patient-macro and fold-domain pooled reported",
            "paper_fig5_note": "two_stage_paper_fig5_ictal_tolerant allows ictal predictor trigger as in paper Sec V-A (4 seizures); preictal_only gates only on pre-onset candidate alerts and alarms confirmed by PDNet after onset (rename accordingly, not pure pre-onset warning)",
        },
        "model_profile_measured_macs": macs_ref,
        "paper_reference_only_not_our_results": {
            "prediction_alone": {"sn_pct": 95.0, "far_per_h": 0.006, "rho_w_pct": 11.9},
            "detector_alone": {"sn_pct": 99.0, "far_per_h": 3.01, "td_sec": 2.34},
            "two_stage_paper": {"sn_pct": 99.0, "far_per_h": 0.43, "td_sec": 3.52, "detector_active_fraction_pct": 11.9},
            "warning": "Paper Table III Average is macro over 20 patients; paper two-stage includes 4 ictal-triggered cases. Compare only matching metric aggregation.",
        },
        "systems": systems_all,
        "calibration_details_file": "threshold_calibration_oof.json",
    }
    atomic_write_json(out_dir / "summary.json", summary)
    atomic_write_json(out_dir / "threshold_calibration_oof.json", calib_table)
    fields = sorted({k for r in per_patient_rows for k in r.keys()})
    write_csv(out_dir / "per_patient_summary.csv", fields, per_patient_rows)

    md = ["# 修正版 PDNet 结果摘要（全部为项目自身结果）", "",
          f"- 病人数：{len(requested)}；fold 总数：{summary['total_folds']}；pilot 部分标志：{args.allow_partial}", ""]
    for tmode in systems_all:
        md.append(f"## {tmode}")
        for sname, s in systems_all[tmode].items():
            md.append(f"- **{sname}**：" + ", ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in s.items() if k not in ("folds", "patients")))
        md.append("")
    atomic_write_text(out_dir / "summary.md", "\n".join(md))
    make_zip(out_dir / "pdnet_summary_review.zip",
             [out_dir / "summary.json", out_dir / "summary.md", out_dir / "per_patient_summary.csv",
              out_dir / "threshold_calibration_oof.json"])
    from fix_common_20261229 import publish_review
    publish_review(out_dir / "pdnet_summary_review.zip")
    print("\n================ FIX PDNET SUMMARY ================", flush=True)
    for tmode in systems_all:
        print(f"[{tmode}]", flush=True)
        for sname in systems_all[tmode]:
            print(f"  {sname}: {systems_all[tmode][sname]}", flush=True)
    print("Saved summary zip:", out_dir / "pdnet_summary_review.zip", flush=True)


def predict_pdnet_uv(model, data_uv, fs, stride_sec=2.0, batch_size=64, device=None):
    device = device or next(model.parameters()).device
    win = int(round(PDNET_WIN_SEC * fs))
    step = int(round(stride_sec * fs))
    starts = list(range(0, max(0, data_uv.shape[1] - win + 1), step))
    model.eval()
    preds, dets = [], []
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            bstarts = starts[i:i + batch_size]
            xb = np.stack([data_uv[:, s:s + win].T for s in bstarts], axis=0)
            # xb shape (B, time=512, channels=16); PDNet expects (B, channels=16, time=512)
            xb = np.transpose(xb, (0, 2, 1)).copy()
            lp, ld = model(torch.from_numpy(xb).to(device))
            preds.append(torch.softmax(lp, dim=1)[:, 1].cpu().numpy())
            dets.append(torch.sigmoid(ld).cpu().numpy())
    pred = np.concatenate(preds) if preds else np.empty(0, dtype=np.float32)
    det = np.concatenate(dets, axis=0) if dets else np.empty((0, 11), dtype=np.float32)
    times = np.array([(s + win) / float(fs) for s in starts], dtype=np.float64)
    return times, pred, det


def run_infer_edf(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    ckpt = safe_torch_load(args.checkpoint, map_location=device)
    if ckpt.get("model_kind") != "pdnet_fixed_resconv_v1":
        raise SystemExit(f"unexpected checkpoint model_kind: {ckpt.get('model_kind')}")
    model = PDNetFixed(group_count=int(ckpt["group_count"]), dropout=float(ckpt["dropout"])).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    filter_bool = ckpt.get("filter", "") != "none"
    data_uv, fs, missing = read_edf_uv_with_policy(
        args.edf, ckpt["channels"], filter_bool=filter_bool,
        filter_phase=ckpt.get("filter_phase", "zero"),
        missing_policy=ckpt.get("missing_policy", "skip"))
    times, pred, det = predict_pdnet_uv(model, data_uv, fs, stride_sec=args.stride_sec if args.stride_sec else ckpt.get("stride_sec", 2.0),
                                        batch_size=args.eval_batch, device=device)
    seg = np.zeros(len(times), dtype=np.int64)
    events = group_detection_events(times, det, seg_ids=seg, expected_dt=args.stride_sec if args.stride_sec else ckpt.get("stride_sec", 2.0),
                                    event_gap=2.0 if (args.stride_sec or ckpt.get("stride_sec", 2.0)) <= 2.0 else (args.stride_sec or 2.0),
                                    refractory=args.refractory, decision=args.det_decision,
                                    prob_threshold=args.det_prob_threshold)
    out = {
        "checkpoint": str(args.checkpoint), "edf": str(args.edf), "patient": ckpt.get("patient"),
        "windows": len(times), "duration_sec_of_edf": data_uv.shape[1] / fs,
        "missing_channels_zero_filled": missing, "unit": "uV", "filter": ckpt.get("filter"),
        "detection_alert_count": len(events), "detection_alerts_sec_from_edf_start": [e["t"] for e in events],
        "pred_probability_max": float(pred.max()) if len(pred) else None,
        "det_probability_mean": float(det.mean()) if len(det) else None,
        "note": "Offline single-EDF inference with matching cache preprocessing and deterministic eval-mode model; not a streaming service.",
    }
    out_json = Path(args.out_json) if args.out_json else Path(str(args.edf) + ".pdnet_fix_infer.json")
    atomic_write_json(out_json, out)
    print(f"[infer-edf] windows={out['windows']} det_events={out['detection_alert_count']} missing_zero_filled={missing} out={out_json}", flush=True)


def self_test():
    # EMA bias correction exactness for first two epochs
    em = torch.zeros((1, 2))
    em = 0.6 * em + 0.4 * torch.tensor([[10.0, 10.0]])
    t_e2 = _debiased_ema_target(em, 0.6, 2)
    assert abs(float(t_e2[0, 0]) - 10.0) < 1e-6
    em = 0.6 * em + 0.4 * torch.tensor([[20.0, 20.0]])
    t_e3 = _debiased_ema_target(em, 0.6, 3)
    assert abs(float(t_e3[0, 0]) - 16.25) < 1e-6

    import tempfile
    from fix_common_20261229 import atomic_save_npy
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        cache_p = root / "cache" / "pdnet" / "chb99"
        cache_p.mkdir(parents=True)
        # 3 files of 30 min, spaced by 5000 s real start-to-start (real gaps preserved), seizures at local 900 s
        base_epoch = 1_700_000_000.0
        files = []
        seizures_abs = []
        rng = np.random.default_rng(5)
        for fi in range(3):
            abs0 = base_epoch + fi * 5000.0
            dur = 1800.0
            n = int(dur * FS)
            arr = (rng.normal(0, 20.0, size=(16, n))).astype(np.float16)
            # inject larger variance during synthetic ictal [900,1020] so labels/signals nontrivial
            arr[:, int(900 * FS):int(1020 * FS)] *= 2.0
            atomic_save_npy(cache_p / f"f{fi}.npy", arr)
            files.append({"file": f"f{fi}.edf", "npy_name": f"f{fi}.npy", "abs_start": abs0,
                          "duration": dur, "n_samples": n})
            seizures_abs.append((abs0 + 900.0, abs0 + 1020.0))
        all_seiz = merge_intervals(seizures_abs, gap=1800.0)
        meta_obj = {
            "format_version": "fix_20261229_float16_uv_v1", "paper": "pdnet", "patient": "chb99",
            "fs": FS, "channels": PDNET_CHANNELS, "unit": "uV", "storage_dtype": "float16", "scale": 1.0,
            "filter": "0.5-45Hz order10 butter", "filter_phase": "zero", "missing_policy": "skip",
            "all_global_seizures_abs": all_seiz, "evaluable_seizures_abs": all_seiz, "files": files,
        }
        atomic_write_json(cache_p / "meta.json", meta_obj)
        out_dir = root / "run_main"
        ns = argparse.Namespace(
            mode="train", cache_root=str(root / "cache" / "pdnet"), out=str(out_dir),
            patients="chb99", max_folds=0, shard=0, num_shards=1, gpu=0, resume=False,
            epochs=1, batch_size=32, eval_batch=64, workers=0, lr=1e-3,
            alpha_mode="class_balanced", alpha_value=0.9, pred_weight=1.0, det_weight=1.0,
            mse_weight=1.0, mse_domain="all_dp", momentum=0.6, omega_max=1.0, t_th=10.0,
            pred_label_sec=60.0, sih_sec=600.0, det_interictal_rule="cycle_halves",
            stride_sec=5.0, group_count=16, dropout=0.5, window_norm=False, noise_std=0.01,
            legacy_det_batch=False, inter_test_frac=0.34, pred_only=False, save_checkpoints=True,
            seed=42, gfl_beta=1.5, gfl_lam=3.0, gfl_norm="eq9", gamma=2.0, mode_name="selftest")
        run_train(ns)
        # Verify clean OOF test sets have both positive and negative labels and no train overlap
        fjsons = sorted((out_dir / "folds").glob("*.json"))
        assert len(fjsons) == 3, len(fjsons)
        for p in fjsons:
            fj = json.loads(p.read_text(encoding="utf-8"))
            assert fj["test_pos_label_windows"] > 0 and fj["test_neg_label_windows"] > 0, fj
        post_args = argparse.Namespace(
            out=str(out_dir), cache_root=str(root / "cache" / "pdnet"), patients="chb99",
            allow_partial=False, event_gap=None, refractory=30.0, det_decision="argmax_ictal",
            det_prob_threshold=0.5, max_det_latency_sec=None, sop_max_sec=3600.0,
            sop_ref_threshold=0.5, k=2, n=4, pred_refractory_sec=0.0, fallback_sop_sec=1200.0,
            threshold_grid="0.2,0.5,0.8", include_oof_calibrated=True,
            calib_target_far=1.0, pred_threshold=0.5)
        run_postprocess(post_args)
        summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["total_folds"] == 3
        assert "fixed" in summary["systems"] and "calibrate_oof" in summary["systems"]
        for tmode in ("fixed", "calibrate_oof"):
            for sname, s in summary["systems"][tmode].items():
                assert s["folds"] == 3
                assert 0.0 <= s["sn_fold_micro"] <= 1.0
                if "detector_active_fraction_patient_macro" in s:
                    assert 0.0 <= s["detector_active_fraction_patient_macro"] <= 1.0

        # Checkpoint inference determinism on uV array
        ck = sorted((out_dir / "checkpoints").glob("*.pt"))[0]
        device = torch.device("cpu")
        ckpt = safe_torch_load(ck, map_location=device)
        m = PDNetFixed(group_count=ckpt["group_count"], dropout=ckpt["dropout"])
        m.load_state_dict(ckpt["state_dict"], strict=True)
        uv = rng.normal(0, 20.0, size=(16, 256 * 120)).astype(np.float32)
        t1, p1, d1 = predict_pdnet_uv(m, uv, 256.0, stride_sec=2.0)
        t2, p2, d2 = predict_pdnet_uv(m, uv, 256.0, stride_sec=2.0)
        assert np.allclose(p1, p2, atol=0.0) and np.allclose(d1, d2, atol=0.0)
        assert p1.shape[0] == len(t1) and d1.shape == (len(t1), 11)
    print("PDNET FIX SELF-TEST PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("train", "postprocess", "run", "infer-edf"), default="train")
    ap.add_argument("--cache-root", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "pdnet"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p05_pdnet" / "main_classbal_eq9"))
    ap.add_argument("--patients", default=",".join(PDNET_PATIENTS))
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--alpha-mode", choices=("class_balanced", "pos_ratio", "fixed"), default="class_balanced")
    ap.add_argument("--alpha-value", type=float, default=0.9)
    ap.add_argument("--gamma", type=float, default=2.0)
    ap.add_argument("--pred-weight", type=float, default=1.0)
    ap.add_argument("--det-weight", type=float, default=1.0)
    ap.add_argument("--gfl-beta", type=float, default=1.5)
    ap.add_argument("--gfl-lam", type=float, default=3.0)
    ap.add_argument("--gfl-norm", choices=("eq9", "sum"), default="eq9")
    ap.add_argument("--mse-weight", type=float, default=1.0)
    ap.add_argument("--mse-domain", choices=("all_dp", "unlabeled"), default="all_dp")
    ap.add_argument("--momentum", type=float, default=0.6)
    ap.add_argument("--omega-max", type=float, default=1.0)
    ap.add_argument("--t-th", type=float, default=10.0)
    ap.add_argument("--pred-label-sec", type=float, default=300.0)
    ap.add_argument("--sih-sec", type=float, default=7200.0)
    ap.add_argument("--det-interictal-rule", choices=("cycle_halves", "legacy_zero"), default="cycle_halves")
    ap.add_argument("--stride-sec", type=float, default=None)
    ap.add_argument("--group-count", type=int, default=16)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--window-norm", action="store_true")
    ap.add_argument("--noise-std", type=float, default=0.05)
    ap.add_argument("--legacy-det-batch", action="store_true")
    ap.add_argument("--inter-test-frac", type=float, default=0.2)
    ap.add_argument("--pred-only", action="store_true")
    ap.add_argument("--save-checkpoints", dest="save_checkpoints", action="store_true", default=True)
    ap.add_argument("--no-save-checkpoints", dest="save_checkpoints", action="store_false")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--mode-name", default="fix20261229")

    # postprocess args
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--event-gap", type=float, default=None)
    ap.add_argument("--refractory", type=float, default=30.0)
    ap.add_argument("--det-decision", default="argmax_ictal")
    ap.add_argument("--det-prob-threshold", type=float, default=0.5)
    ap.add_argument("--max-det-latency-sec", type=float, default=None)
    ap.add_argument("--sop-max-sec", type=float, default=3600.0)
    ap.add_argument("--sop-ref-threshold", type=float, default=0.5)
    ap.add_argument("--pred-threshold", type=float, default=0.5, help="PDNet prediction probability threshold for fixed postprocess")
    ap.add_argument("--k", type=int, default=9)
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--pred-refractory-sec", type=float, default=0.0)
    ap.add_argument("--fallback-sop-sec", type=float, default=1800.0)
    ap.add_argument("--threshold-grid", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9")
    ap.add_argument("--include-oof-calibrated", action="store_true", default=True)
    ap.add_argument("--no-oof-calibrated", dest="include_oof_calibrated", action="store_false")
    ap.add_argument("--calib-target-far", type=float, default=0.1)

    # infer-edf args
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--edf", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        from fix_common_20261229 import isolated_review_env
        with isolated_review_env():
            self_test()
        return
    if args.mode == "train" or args.mode == "run":
        run_train(args)
    elif args.mode == "postprocess":
        run_postprocess(args)
    elif args.mode == "infer-edf":
        if not args.checkpoint or not args.edf:
            raise SystemExit("--mode infer-edf requires --checkpoint and --edf")
        run_infer_edf(args)


if __name__ == "__main__":
    main()
