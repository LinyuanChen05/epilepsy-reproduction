#!/usr/bin/env python
"""P0-4 standalone RepNet deployment training, clean fusion, inference and held-out validation.

NEW script; never modifies original code or old checkpoints/results.
Uses NEW clean float16-uV caches from fix_timeline_cache_20261229.py.

Guarantees:
  - Single unit everywhere: uV float32 (no hidden /10 or *10 mismatch).
  - True structural reparameterization: fused model has NO dead branch parameters/buffers;
    saved checkpoint stores deploy state_dict directly and reloads into fresh deploy=True model.
  - Deterministic causal MMCD computed from model.eval() softmax probabilities (never from MCD).
  - Missing channels follow checkpoint missing_policy (zero_fill records exact positions).
  - Postprocess hyperparameters read from checkpoint (CLI overrides only when explicitly given).
  - Train/val split has zero overlapping sample intervals; held-out test EDF files disjoint from training files.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import copy
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from fix_common_20261229 import (
    FS, REPNET_WIN_SEC, REPNET_CHANNELS, REPNET_PATIENTS,
    RepNetFixed, load_clean_cache_meta, build_clean_patient_windows,
    CleanWindowDataset, apply_mmcd, kofn_alert_events, count_parameters, count_macs,
    model_size_bytes, rss_mb, set_seed, binary_auc, read_edf_uv_with_policy,
    safe_torch_load, atomic_write_json, atomic_write_text, atomic_save_npz, write_csv,
    make_zip, merge_intervals, subtract_intervals, intersect_intervals, interval_length, interval_hours,
    time_in_intervals, sha256_file,
)


def parse_widths(s):
    vals = tuple(int(x) for x in str(s).split(","))
    if len(vals) != 3 or any(v <= 0 for v in vals):
        raise ValueError(f"widths must be three positive ints: {s}")
    return vals


class RepItemDataset(torch.utils.data.Dataset):
    """Reads clean uV cache items (file_idx, local_start, label); returns channel-last (t,e) uV."""

    def __init__(self, meta, items):
        self.meta = meta
        self.pdir = Path(meta["_pdir"])
        self.items = items  # numpy int64 shape (N,3)
        self._cache = {}

    def __len__(self):
        return len(self.items)

    def close(self):
        for a in self._cache.values():
            mm = getattr(a, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
        self._cache.clear()

    def _arr(self, fi):
        fi = int(fi)
        if fi not in self._cache:
            self._cache[fi] = np.load(self.pdir / self.meta["files"][fi]["npy_name"], mmap_mode="r")
        return self._cache[fi]

    def __getitem__(self, pos):
        fi, st, lab = int(self.items[pos, 0]), int(self.items[pos, 1]), int(self.items[pos, 2])
        x = self._arr(fi)[:, st:st + 3840].astype(np.float32)  # uV directly, shape (22,3840)
        return torch.from_numpy(x.T.copy()), lab, pos


def make_rep_loader(meta, items, batch_size, shuffle, workers, seed):
    ds = RepItemDataset(meta, items)
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle,
                                        num_workers=workers, pin_memory=torch.cuda.is_available(),
                                        generator=gen)
    return loader, ds


def build_file_disjoint_train_val(meta, w, heldout_seizure_indices, extra_test_file_indices,
                                  val_block_frac=0.2, seed=42, min_step_samples=32):
    """Training candidates from non-test files only; train/val have ZERO sample overlap.

    heldout_seizure_indices: seizure indices (in meta['evaluable_seizures_abs']) excluded from training preictal.
    extra_test_file_indices: EDF file indices excluded from ALL training.
    Returns train_items, val_items (N,3 [file_idx, local_start, label]), test_file_indices.
    """
    held_set = set(int(h) for h in heldout_seizure_indices)
    tfile_set = set(int(f) for f in extra_test_file_indices)
    test_files = sorted(tfile_set)

    # Non-test interictal windows (label0, outside global +-4h SIH from label builder with SIH=4h below)
    inter_mask = (w["pred_label"] == 0) & ~np.isin(w["file_idx"], list(tfile_set)) if tfile_set else (w["pred_label"] == 0)
    inter_items = np.stack([w["file_idx"][inter_mask], w["local_start"][inter_mask],
                            np.zeros(int(inter_mask.sum()), dtype=np.int64)], axis=1) if inter_mask.any() else np.empty((0, 3), dtype=np.int64)

    # Preictal intervals of non-heldout seizures, restricted to non-test cached files in absolute time
    pre_intervals_abs = []
    eval_seiz = meta["evaluable_seizures_abs"]
    all_seiz = meta["all_global_seizures_abs"]
    for j, (s, e) in enumerate(all_seiz):
        # Only train on preictal of seizures in evaluable list that are not held out
        matched_eval_idx = None
        for idx_e, (es, ee) in enumerate(eval_seiz):
            if abs(es - s) < 1e-3 and abs(ee - e) < 1e-3:
                matched_eval_idx = idx_e
                break
        if matched_eval_idx is None or matched_eval_idx in held_set:
            continue
        p0, p1 = float(s) - 2100.0, float(s) - 300.0
        # intersect with non-test cached file spans
        for fi, f in enumerate(meta["files"]):
            if fi in tfile_set:
                continue
            fa, fb = float(f["abs_start"]), float(f["abs_start"]) + float(f["duration"])
            lo, hi = max(p0, fa), min(p1, fb)
            if hi - lo >= REPNET_WIN_SEC:
                pre_intervals_abs.append((fi, lo, hi, fa))
    pre_seconds = sum(iv[2] - iv[1] for iv in pre_intervals_abs)
    inter_seconds = len(inter_items) * REPNET_WIN_SEC
    step_sec = (REPNET_WIN_SEC * pre_seconds / inter_seconds) if (pre_seconds > 0 and inter_seconds > 0) else REPNET_WIN_SEC
    step_samples = max(int(min_step_samples), int(round(step_sec * FS)))
    pre_rows = []
    for fi, lo, hi, fa in pre_intervals_abs:
        l0 = int(math.ceil((lo - fa) * FS - 1e-6))
        l1 = int(math.floor((hi - fa) * FS + 1e-6))
        last_st = l1 - 3840
        if last_st >= l0:
            for st in range(l0, last_st + 1, step_samples):
                pre_rows.append((fi, st, 1))
    pre_items = np.asarray(pre_rows, dtype=np.int64) if pre_rows else np.empty((0, 3), dtype=np.int64)
    all_items = np.concatenate([inter_items, pre_items], axis=0) if len(pre_items) else inter_items
    if len(all_items) == 0:
        raise RuntimeError("no training items after test-file exclusion")

    # Group into 10-minute blocks within each file; hash blocks to val, remove boundary-adjacent train windows.
    blocks = {}
    for idx_r, (fi, st, _) in enumerate(all_items):
        bkey = (int(fi), int(st) // int(600 * FS))
        blocks.setdefault(bkey, []).append(idx_r)
    val_block_keys = set()
    for bkey in sorted(blocks.keys()):
        h = (bkey[0] * 73856093 + bkey[1] * 19349663 + int(seed) * 83492791) % 1000
        if h < int(round(val_block_frac * 1000)):
            val_block_keys.add(bkey)
    if not val_block_keys and len(blocks) >= 5:
        # Deterministic fallback: every 5th block as val
        for i, bkey in enumerate(sorted(blocks.keys())):
            if i % 5 == 0:
                val_block_keys.add(bkey)
    elif not val_block_keys:
        # Very few blocks: last block as val if >1 block else deterministic index slice
        all_b = sorted(blocks.keys())
        val_block_keys.add(all_b[-1])

    val_idx_set = set()
    for bk in val_block_keys:
        val_idx_set.update(blocks[bk])
    val_items = all_items[sorted(val_idx_set)]
    val_mask = np.zeros(len(all_items), dtype=bool)
    val_mask[list(val_idx_set)] = True

    win_samples = 3840
    overlap_train = np.zeros(len(all_items), dtype=bool)
    for fi in np.unique(all_items[:, 0]):
        m_f = all_items[:, 0] == fi
        va_st = np.sort(val_items[val_items[:, 0] == fi, 1]) if len(val_items) else np.array([], dtype=np.int64)
        if len(va_st) == 0:
            continue
        cand_rows = np.flatnonzero(m_f)
        st_arr = all_items[cand_rows, 1]
        pos = np.searchsorted(va_st, st_arr)
        d_next = np.abs(va_st[np.clip(pos, 0, len(va_st) - 1)] - st_arr)
        d_prev = np.abs(va_st[np.clip(pos - 1, 0, len(va_st) - 1)] - st_arr)
        overlap_train[cand_rows] = np.minimum(d_next, d_prev) < win_samples
    train_mask = ~val_mask & ~overlap_train
    train_items = all_items[train_mask]

    for fi in np.unique(all_items[:, 0]):
        tr_st = np.sort(train_items[train_items[:, 0] == fi, 1]) if len(train_items) else np.array([], dtype=np.int64)
        va_st = np.sort(val_items[val_items[:, 0] == fi, 1]) if len(val_items) else np.array([], dtype=np.int64)
        for st in tr_st:
            pos = int(np.searchsorted(va_st, st))
            for q in (pos - 1, pos):
                if 0 <= q < len(va_st):
                    assert not (st < va_st[q] + win_samples and va_st[q] < st + win_samples), f"sample overlap in file {fi}"
    return train_items, val_items, test_files, {"pre_items": len(pre_items), "inter_items": len(inter_items),
                                                "pre_train_seconds_covered": pre_seconds, "step_samples": step_samples,
                                                "train_items": len(train_items), "val_items": len(val_items)}


def fit_clean_repnet(args, meta, train_items, val_items, device, seed, tag):
    set_seed(seed)
    model = RepNetFixed(args.widths, dropout=args.dropout, deploy=False).to(device)
    fc_ids = {id(p) for p in model.fc.parameters()}
    main_params = [p for p in model.parameters() if id(p) not in fc_ids]
    opt = torch.optim.AdamW(
        [{"params": main_params, "lr": args.lr}, {"params": list(model.fc.parameters()), "lr": args.fc_lr}],
        betas=(0.9, 0.999), weight_decay=args.weight_decay)
    crit = nn.CrossEntropyLoss()
    train_loader, tr_ds = make_rep_loader(meta, train_items, args.batch_size, True, args.workers, seed)
    val_loader, va_ds = make_rep_loader(meta, val_items, args.eval_batch, False, args.workers, seed + 1) if len(val_items) else (None, None)
    best_loss, best_state, best_ep, bad = float("inf"), None, 0, 0
    hist = []
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        tl, nb = 0.0, 0
        for x, y, _ in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tl += float(loss.item())
            nb += 1
            if args.max_batches_per_epoch > 0 and nb >= args.max_batches_per_epoch:
                break
        tr_ds.close()
        vl = float("nan")
        if val_loader is not None:
            model.eval()
            vtot, vn = 0.0, 0
            with torch.no_grad():
                for x, y, _ in val_loader:
                    x = x.to(device)
                    y = y.to(device)
                    vtot += float(crit(model(x), y).item()) * x.size(0)
                    vn += x.size(0)
            va_ds.close()
            vl = vtot / max(1, vn)
        else:
            # No inner val blocks: track training loss, fixed patience not triggered on train
            vl = tl / max(1, nb)
        hist.append({"epoch": ep, "train_loss": tl / max(1, nb), "val_loss": vl, "sec": time.time() - t0})
        print(f"[{tag}] epoch {ep}/{args.epochs} train={tl/max(1,nb):.4f} val={vl:.4f} {time.time()-t0:.1f}s", flush=True)
        if vl < best_loss - 1e-5 or best_state is None:
            best_loss, best_ep = vl, ep
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[{tag}] early stop at epoch {ep} (patience={args.patience})", flush=True)
                break
    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
    model.eval()
    return model, {"best_epoch": best_ep, "best_val_loss": best_loss, "history": hist,
                   "train_params_before_fuse": count_parameters(model),
                   "model_bytes_before_fuse": model_size_bytes(model),
                   "macs_unfused_per_window": count_macs(model, torch.zeros((1, 3840, 22), device=device))}


def benchmark_model_forward(model, device, widths, batch=64, n_windows=512, reps=5):
    x = torch.randn(n_windows, 3840, 22, device=device)
    model.eval()
    # warmup
    with torch.no_grad():
        for i in range(0, min(n_windows, batch * 2), batch):
            model(x[i:i + batch])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    times = []
    with torch.no_grad():
        for _ in range(reps):
            t0 = time.perf_counter()
            for i in range(0, n_windows, batch):
                model(x[i:i + batch])
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append(time.perf_counter() - t0)
    total_win = n_windows * reps
    total_sec = sum(times)
    peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2) if device.type == "cuda" else None
    return {
        "device": str(device), "batch_size": batch, "windows_measured": total_win,
        "mean_per_window_ms": 1000.0 * total_sec / total_win,
        "throughput_windows_per_sec": total_win / total_sec if total_sec > 0 else float("nan"),
        "peak_cuda_memory_mb": peak_mb, "host_rss_mb": rss_mb(),
        "params": count_parameters(model), "tensor_bytes": model_size_bytes(model),
        "forward_macs_per_window": count_macs(model, x[:1].detach().clone()),
    }


def score_uv_stream(model, data_uv, fs, win_sec=REPNET_WIN_SEC, stride_sec=REPNET_WIN_SEC,
                    mmcd_d=2, infer_batch=64):
    """Deterministic model.eval() scoring + causal MMCD from base probabilities (uV input)."""
    model.eval()
    # Ensure dropout off; fuse state irrelevant for eval forward once fused
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    win = int(round(win_sec * fs))
    step = int(round(stride_sec * fs))
    starts = list(range(0, max(0, data_uv.shape[1] - win + 1), step))
    probs = []
    device = next(model.parameters()).device
    with torch.no_grad():
        for i in range(0, len(starts), infer_batch):
            bs = starts[i:i + infer_batch]
            xb = np.stack([data_uv[:, s:s + win].T for s in bs], axis=0)  # (B,t,e) uV
            logits = model(torch.from_numpy(xb).to(device))
            probs.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy().astype(np.float64))
    base = np.concatenate(probs) if probs else np.empty(0, dtype=np.float64)
    seg = np.zeros(len(base), dtype=np.int64)
    mmcd = apply_mmcd(base, seg, D=mmcd_d, causal=True)
    times = np.array([(s + win) / float(fs) for s in starts], dtype=np.float64)  # window end from EDF start
    return times, base, mmcd


def predict_edf_from_checkpoint(checkpoint_path, edf_path, device, threshold_override=None,
                                k_override=None, n_override=None, refractory_override=None):
    ckpt = safe_torch_load(checkpoint_path, map_location=device)
    if ckpt.get("model_kind") != "repnet_deploy_clean_v1":
        raise SystemExit(f"unexpected checkpoint model_kind: {ckpt.get('model_kind')}")
    model = RepNetFixed(tuple(ckpt["widths"]), dropout=float(ckpt["dropout_p"]), deploy=True).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)  # exact clean fused keys only
    model.eval()
    filter_bool = ckpt.get("filter", "none") != "none"
    data_uv, fs, missing = read_edf_uv_with_policy(
        edf_path, ckpt["channels"], filter_bool=filter_bool,
        filter_phase=ckpt.get("filter_phase", "zero"),
        missing_policy=ckpt.get("missing_policy", "zero_fill"),
        max_missing_frac=float(ckpt.get("max_missing_frac", 0.25)))
    stride = float(ckpt.get("stride_sec", REPNET_WIN_SEC))
    mmcd_d = int(ckpt["mmcd_d"])
    times, base, mmcd = score_uv_stream(model, data_uv, fs, win_sec=float(ckpt["win_sec"]),
                                        stride_sec=stride, mmcd_d=mmcd_d,
                                        infer_batch=int(ckpt.get("infer_batch", 64)))
    thr = float(ckpt["pred_threshold"] if threshold_override is None else threshold_override)
    k = int(ckpt["k"] if k_override is None else k_override)
    n = int(ckpt["n"] if n_override is None else n_override)
    refr = float(ckpt["refractory"] if refractory_override is None else refractory_override)
    ev = kofn_alert_events(times, mmcd, k=k, n=n, threshold=thr, refractory=refr,
                           seg_ids=None, expected_dt=stride)
    alarms = [float(e["t"]) for e in ev]
    info = {
        "edf": str(edf_path), "checkpoint": str(checkpoint_path), "patient": ckpt.get("patient"),
        "unit": "uV", "missing_channels_zero_filled": missing,
        "mmcd_type": "causal_deterministic_from_eval_base", "mmcd_d": mmcd_d,
        "windows": len(times), "threshold": thr, "k": k, "n": n, "refractory": refr,
        "alarm_times_sec_from_edf_start": alarms, "alarm_count": len(alarms),
        "ckpt_sha256": sha256_file(checkpoint_path),
    }
    return info, times, base, mmcd, ckpt


def select_test_files_for_seizure(meta, heldout_idx):
    """Held-out test EDF files cover target preictal + seizure interval and are disjoint for training."""
    onset, end = meta["evaluable_seizures_abs"][heldout_idx]
    need_lo, need_hi = float(onset) - 2100.0, float(end)
    sel = []
    covered = []
    for fi, f in enumerate(meta["files"]):
        fa = float(f["abs_start"])
        fb = fa + float(f["duration"])
        if fb > need_lo and fa < need_hi:
            sel.append(fi)
            covered.append((max(need_lo, fa), min(need_hi, fb)))
    cov_frac = interval_length(covered) / max(1.0, need_hi - need_lo)
    return sel, cov_frac


def run_validation_one(args, meta, heldout_idx, device, out_dir):
    k = int(heldout_idx)
    tag_name = f"{meta['patient']}_k{k:03d}"
    jpath = Path(out_dir) / "validate_folds" / f"{tag_name}.json"
    if args.resume and jpath.exists():
        print(f"[resume] skip existing validation {tag_name}", flush=True)
        return json.loads(jpath.read_text(encoding="utf-8"))
    context_files_idx, cov_frac = select_test_files_for_seizure(meta, k)
    if cov_frac < args.min_pre_span_coverage:
        raise RuntimeError(f"{tag_name}: heldout preictal+ictal span coverage {cov_frac:.3f} < min {args.min_pre_span_coverage}; choose another heldout fold index")
    w = build_clean_patient_windows(meta, REPNET_WIN_SEC, fs=FS, pred_label_sec=300.0, sih_sec=4 * 3600.0,
                                    det_interictal_rule="legacy_zero", stride_sec=REPNET_WIN_SEC)
    starts, ends = w["gstart"], w["gend"]
    rep_pre = np.zeros(len(starts), dtype=bool)
    rep_sih = np.zeros(len(starts), dtype=bool)
    for s, e in meta["all_global_seizures_abs"]:
        rep_pre |= (starts >= float(s) - 2100.0 - 1e-6) & (ends <= float(s) - 300.0 + 1e-6)
        rep_sih |= (ends > float(s) - 4 * 3600.0 + 1e-9) & (starts < float(e) + 4 * 3600.0 - 1e-9)
    w["pred_label"] = np.where(rep_pre, 1, np.where(~rep_sih, 0, -1)).astype(np.int8)
    w["dp"] = (w["pred_label"] >= 0)

    # Held-out test EDFs = target context files + deterministic extra pure-interictal EDF files
    # (disjoint from training, providing real held-out interictal hours for false-alarm rates).
    import random as _random
    ctx_set = set(context_files_idx)
    inter_f_set = set(int(fi) for fi in w["file_idx"][w["pred_label"] == 0].tolist())
    extra_pool = sorted(fi for fi in inter_f_set if fi not in ctx_set)
    extra_files = sorted(_random.Random(int(args.seed) + k * 7919).sample(extra_pool, min(args.extra_inter_test_files, len(extra_pool))))
    test_files_idx = sorted(set(context_files_idx) | set(extra_files))
    context_set_names = [meta["files"][fi]["file"] for fi in sorted(context_files_idx)]
    extra_set_names = [meta["files"][fi]["file"] for fi in extra_files]
    train_items, val_items, test_file_idx, split_info = build_file_disjoint_train_val(
        meta, w, [k], test_files_idx, val_block_frac=args.val_block_frac, seed=args.seed + k)
    test_file_names = [meta["files"][fi]["file"] for fi in test_file_idx]

    model, fit_info = fit_clean_repnet(args, meta, train_items, val_items, device,
                                      seed=args.seed + k * 101, tag=tag_name)
    # Unfused inference timing before fuse (eval mode, same fused-independent math)
    unfused_bench = benchmark_model_forward(model, device, args.widths, batch=args.bench_batch, n_windows=args.bench_windows, reps=2)

    # Switch in-place to true fused deploy state, verify output equivalence
    model.eval()
    probe = torch.randn(4, 3840, 22, device=device)
    with torch.no_grad():
        y_before = model(probe)
    model.fuse()
    model.eval()
    with torch.no_grad():
        y_after = model(probe)
    fuse_diff = float((y_before - y_after).abs().max().item())
    assert fuse_diff < 1e-4, f"fusion output mismatch {fuse_diff}"
    fused_bench = benchmark_model_forward(model, device, args.widths, batch=args.bench_batch, n_windows=args.bench_windows, reps=3)
    params_after_fuse = count_parameters(model)
    assert params_after_fuse < fit_info["train_params_before_fuse"], (params_after_fuse, fit_info["train_params_before_fuse"])

    # Save clean fused deploy checkpoint (contains ONLY deploy keys)
    ckpt_path = Path(out_dir) / "deploy_checkpoints" / f"{meta['patient']}_k{k:03d}_deploy.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_obj = {
        "model_kind": "repnet_deploy_clean_v1",
        "state_dict": model.state_dict(),
        "widths": list(args.widths), "dropout_p": float(args.dropout), "deploy_fused": True,
        "channels": meta["channels"], "unit": "uV", "fs": FS,
        "win_sec": REPNET_WIN_SEC, "stride_sec": REPNET_WIN_SEC,
        "filter": meta.get("filter", "none"), "filter_phase": meta.get("filter_phase", "none"),
        "missing_policy": meta.get("missing_policy", "zero_fill"),
        "max_missing_frac": args.max_missing_frac,
        "pred_threshold": args.pred_threshold, "k": args.k, "n": args.n,
        "refractory": args.refractory, "mmcd_d": args.mmcd_d, "infer_batch": args.infer_batch,
        "patient": meta["patient"], "heldout": k,
        "trained_excluding_test_edf_files": test_file_names,
        "checkpoint_usage": "heldout_edf_deployment_validation",
        "best_epoch": fit_info["best_epoch"],
    }
    tmp_ck = ckpt_path.parent / f".tmp_{os.getpid()}_{ckpt_path.name}"
    torch.save(ckpt_obj, tmp_ck)
    os.replace(tmp_ck, ckpt_path)
    ckpt_bytes = ckpt_path.stat().st_size

    # Reload fresh deploy model strict and verify bit-level identical probabilities on probe
    fresh = RepNetFixed(tuple(args.widths), dropout=float(args.dropout), deploy=True).to(device)
    fresh.load_state_dict(safe_torch_load(ckpt_path, map_location=device)["state_dict"], strict=True)
    fresh.eval()
    with torch.no_grad():
        y_reload = fresh(probe)
    reload_diff = float((y_after - y_reload).abs().max().item())
    assert reload_diff < 1e-5, f"reloaded deploy checkpoint differs: {reload_diff}"

    # Evaluate deployment predictions on each held-out test EDF using raw-EDF file-level scoring
    # For local self-test without mne, --use-cache-array-for-test allows scoring directly from clean cache npz;
    # production default uses raw EDF via read_edf_uv_with_policy.
    fa_total, h_false_total, other_ignored = 0, 0.0, 0
    test_file_intervals = []
    file_alarm_global = []
    per_file_results = []
    all_seiz_abs = meta["all_global_seizures_abs"]
    for fi in test_file_idx:
        fmeta = meta["files"][fi]
        fa = float(fmeta["abs_start"])
        if args.use_cache_array_for_test:
            arr_mm = np.load(Path(meta["_pdir"]) / fmeta["npy_name"], mmap_mode="r")
            data_uv = arr_mm.astype(np.float32)
            mm = getattr(arr_mm, "_mmap", None)
            if mm is not None:
                mm.close()
            times, base, mmcd = score_uv_stream(fresh, data_uv, FS, win_sec=REPNET_WIN_SEC,
                                                stride_sec=REPNET_WIN_SEC, mmcd_d=args.mmcd_d,
                                                infer_batch=args.infer_batch)
            ev = kofn_alert_events(times, mmcd, args.k, args.n, args.pred_threshold, args.refractory,
                                   None, REPNET_WIN_SEC)
            alarms_local = [float(e["t"]) for e in ev]
            missing = list(fmeta.get("padded_channels", []))
        else:
            raw_path = Path(fmeta.get("source_edf_path") or (Path(args.chb_root) / meta["patient"] / fmeta["file"]))
            if not raw_path.exists():
                raw_path = Path(args.chb_root) / meta["patient"] / fmeta["file"]
            info, times, base, mmcd, _ = predict_edf_from_checkpoint(ckpt_path, raw_path, device)
            alarms_local = info["alarm_times_sec_from_edf_start"]
            missing = info["missing_channels_zero_filled"]
        alarms_glob = sorted(fa + t for t in alarms_local)
        file_alarm_global.extend(alarms_glob)
        fb = fa + float(fmeta["duration"])
        f_dom = [(fa, fb)]
        target_pre_iv = (float(meta["evaluable_seizures_abs"][k][0]) - 2100.0,
                         float(meta["evaluable_seizures_abs"][k][0]) - 300.0)
        f_false_dom = subtract_intervals(f_dom, [target_pre_iv] + all_seiz_abs)
        n_fa_f = int(time_in_intervals(np.asarray(alarms_glob, dtype=np.float64), f_false_dom).sum()) if f_false_dom else 0
        h_f = interval_hours(f_false_dom)
        fa_total += n_fa_f
        h_false_total += h_f
        per_file_results.append({"file": fmeta["file"], "missing_zero_filled": list(missing),
                                 "alarms": len(alarms_glob), "false_alerts": n_fa_f,
                                 "false_hours": h_f, "file_duration_hours": (fb - fa) / 3600.0})

    onset_h, end_h = float(meta["evaluable_seizures_abs"][k][0]), float(meta["evaluable_seizures_abs"][k][1])
    t_lo, t_hi = onset_h - 2100.0, onset_h - 300.0
    all_hits_t = [t for t in file_alarm_global if t_lo <= t < t_hi]
    hit = bool(all_hits_t)
    lead_min = (onset_h - min(all_hits_t)) / 60.0 if hit else float("nan")
    # True pre-onset warning delivered at FIRST qualifying alert time (minutes before onset)
    result = {
        "patient": meta["patient"], "heldout": k, "mode": "heldout_edf_deployment_validation",
        "test_edf_files": test_file_names, "context_test_edf_files": context_set_names,
        "extra_interictal_test_edf_files": extra_set_names, "train_test_file_disjoint": True,
        "pre_ictal_plus_ictal_span_coverage": cov_frac,
        "split_info": split_info, "fit_info": {k: v for k, v in fit_info.items() if k != "history"},
        "fusion": {
            "params_before": fit_info["train_params_before_fuse"], "params_after": params_after_fuse,
            "params_removed": fit_info["train_params_before_fuse"] - params_after_fuse,
            "fused_checkpoint_file_bytes": ckpt_bytes, "fused_checkpoint_file_mb": ckpt_bytes / (1024 ** 2),
            "fusion_logit_max_diff": fuse_diff, "reload_logit_max_diff": reload_diff,
            "unfused_forward_macs": fit_info["macs_unfused_per_window"],
            "fused_forward_macs": fused_bench["forward_macs_per_window"],
            "unfused_mean_per_window_ms": unfused_bench["mean_per_window_ms"],
            "fused_mean_per_window_ms": fused_bench["mean_per_window_ms"],
            "measured_forward_speedup": (unfused_bench["mean_per_window_ms"] / fused_bench["mean_per_window_ms"]) if fused_bench["mean_per_window_ms"] > 0 else float("nan"),
            "fused_bench": fused_bench, "unfused_bench": unfused_bench,
        },
        "deployment_policy_metrics_on_test_edf": {
            "definition": "User is alerted at actual causal MMCD k-of-n alarm time (no retroactive post-onset deletion). Success = alert in [onset-35m,onset-5m]. False domain = test EDF time minus target preictal window minus all ictal intervals; denominator is exact hours of that same false domain.",
            "preictal_success": hit, "n_targets": 1, "n_hits": int(hit),
            "lead_time_minutes_at_first_alert": lead_min,
            "false_alerts_total": fa_total, "false_domain_hours_total": h_false_total,
            "fpr_per_hour_false_domain": (fa_total / h_false_total) if h_false_total > 0 else float("nan"),
            "per_file": per_file_results,
        },
        "checkpoint": str(ckpt_path),
        "environment": {"torch": torch.__version__, "cuda_version": torch.version.cuda,
                        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"},
    }
    atomic_write_json(jpath, result)
    stale_fail = Path(out_dir) / "validate_failed" / f"{tag_name}.json"
    stale_fail.unlink(missing_ok=True)
    stale_skip = Path(out_dir) / "validate_failed" / f"{meta['patient']}_no_candidate.json"
    stale_skip.unlink(missing_ok=True)
    print(f"[deploy-val done] {tag_name} hit={hit} lead_min={lead_min:.2f} FA={fa_total} FPR={result['deployment_policy_metrics_on_test_edf']['fpr_per_hour_false_domain']:.4f}/h fuse_speedup={result['fusion']['measured_forward_speedup']:.3f}x params {fit_info['train_params_before_fuse']}->{params_after_fuse} ckpt_MB={ckpt_bytes/1048576:.3f}", flush=True)
    del model, fresh
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def run_validate(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_root)
    requested = [x.strip() for x in args.patients.split(",") if x.strip()] if args.patients else list(REPNET_PATIENTS)
    shard_patients = [p for i, p in enumerate(requested) if i % args.num_shards == args.shard]
    print(f"[deploy-validate scope] total_selected_patients={len(requested)} shard={args.shard}/{args.num_shards} shard_patients={len(shard_patients)} folds_per_patient={args.folds_per_patient} (total planned runs={len(requested)*args.folds_per_patient}, shard runs={len(shard_patients)*args.folds_per_patient})", flush=True)
    print(f"[deploy-validate scope] shard patients: {','.join(shard_patients)}", flush=True)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    for pname in shard_patients:
        meta = load_clean_cache_meta(cache_root / pname)
        n_sz = len(meta["evaluable_seizures_abs"])
        # Deterministically select first fold(s) with coverage >= threshold (coverage-only selection, score-independent)
        candidates = []
        for k in range(n_sz):
            _, cov = select_test_files_for_seizure(meta, k)
            if cov >= args.min_pre_span_coverage:
                candidates.append(k)
        if not candidates:
            print(f"[{pname}] SKIP patient: no fold reaches min_pre_span_coverage={args.min_pre_span_coverage}", flush=True)
            fail_dir = Path(out_dir) / "validate_failed"
            fail_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(fail_dir / f"{pname}_no_candidate.json", {"patient": pname, "reason": "no fold meets coverage threshold", "evaluable_seizures": n_sz})
            continue
        fail_dir0 = Path(out_dir) / "validate_failed"
        (fail_dir0 / f"{pname}_no_candidate.json").unlink(missing_ok=True)
        use_ks = candidates[:args.folds_per_patient]
        print(f"[{pname}] evaluable_seizures={n_sz} selected_validation_heldout_indices={use_ks}", flush=True)
        for k in use_ks:
            try:
                run_validation_one(args, meta, k, device, out_dir)
            except Exception as e:
                import traceback
                fail_dir = Path(out_dir) / "validate_failed"
                fail_dir.mkdir(parents=True, exist_ok=True)
                atomic_write_json(fail_dir / f"{pname}_k{int(k):03d}.json", {"patient": pname, "heldout": int(k), "error": repr(e), "traceback": traceback.format_exc()})
                print(f"[FAILED fold recorded, continuing] {pname} k={k}: {e!r}", flush=True)
    print("[validate shard done] 所有 shard 完成后运行 --mode aggregate --out 同一目录。", flush=True)


def run_aggregate(args):
    out_dir = Path(args.out)
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out_dir / "validate_folds").glob("*.json"))]
    fails = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out_dir / "validate_failed").glob("*.json"))] if (out_dir / "validate_failed").exists() else []
    if not rows:
        raise SystemExit(f"no successful validation fold JSONs (failed records: {len(fails)}); inspect {out_dir / 'validate_failed'}")
    n = len(rows)
    hits = sum(r["deployment_policy_metrics_on_test_edf"]["n_hits"] for r in rows)
    fa = sum(r["deployment_policy_metrics_on_test_edf"]["false_alerts_total"] for r in rows)
    fh = sum(r["deployment_policy_metrics_on_test_edf"]["false_domain_hours_total"] for r in rows)
    leads = [r["deployment_policy_metrics_on_test_edf"]["lead_time_minutes_at_first_alert"] for r in rows
             if r["deployment_policy_metrics_on_test_edf"]["preictal_success"]]
    lats = [r["deployment_policy_metrics_on_test_edf"]["lead_time_minutes_at_first_alert"] for r in rows]
    pat_rows = []
    for r in rows:
        m = r["deployment_policy_metrics_on_test_edf"]
        f = r["fusion"]
        pat_rows.append({
            "patient": r["patient"], "heldout": r["heldout"], "hit": int(m["preictal_success"]),
            "lead_min": m["lead_time_minutes_at_first_alert"], "FA": m["false_alerts_total"],
            "false_hours": m["false_domain_hours_total"], "FPR_per_h": m["fpr_per_hour_false_domain"],
            "params_before": f["params_before"], "params_after": f["params_after"],
            "ckpt_MB": f["fused_checkpoint_file_mb"], "unfused_ms": f["unfused_mean_per_window_ms"],
            "fused_ms": f["fused_mean_per_window_ms"], "speedup": f["measured_forward_speedup"],
        })
    summary = {
        "mode": "RepNet held-out EDF deployment validation (user alerted at actual pre-onset alert time)",
        "runs": n, "completed_runs": n, "failed_runs": len(fails), "failed_records": fails,
        "patients": len({r["patient"] for r in rows}),
        "preictal_warning_sensitivity_micro": hits / n,
        "total_hits": int(hits), "total_false_alerts": int(fa),
        "total_false_domain_hours": float(fh),
        "pooled_false_alarms_per_hour": (fa / fh) if fh > 0 else float("nan"),
        "mean_lead_minutes_when_successful": float(np.mean(leads)) if leads else float("nan"),
        "median_lead_minutes_when_successful": float(np.median(leads)) if leads else float("nan"),
        "fusion_summary": {
            "mean_speedup": float(np.mean([r["fusion"]["measured_forward_speedup"] for r in rows])),
            "mean_unfused_ms": float(np.mean([r["fusion"]["unfused_mean_per_window_ms"] for r in rows])),
            "mean_fused_ms": float(np.mean([r["fusion"]["fused_mean_per_window_ms"] for r in rows])),
            "params_before": rows[0]["fusion"]["params_before"], "params_after": rows[0]["fusion"]["params_after"],
            "mean_ckpt_file_mb": float(np.mean([r["fusion"]["fused_checkpoint_file_mb"] for r in rows])),
            "device_name": rows[0]["environment"]["device_name"],
        },
        "note": "All alarms emitted in real alert-time order; no post-onset retroactive false-alarm deletion. Every run's training files are disjoint from held-out test EDF files.",
        "rows": pat_rows,
    }
    atomic_write_json(out_dir / "deploy_validation_summary.json", summary)
    write_csv(out_dir / "deploy_validation_per_run.csv", list(pat_rows[0].keys()), pat_rows)
    md = [
        "# RepNet 部署验证摘要（held-out EDF、实际报警时刻、无事后回删误报）", "",
        f"- 验证完成运行数：{n}；失败记录数：{len(fails)}（详情见 deploy_validation_summary.json failed_records）；命中（提前预警成功）：{hits}/{n} ({summary['preictal_warning_sensitivity_micro']*100:.2f}%)",
        f"- 总误报（同一 false 时间域）：{fa}，总 false 小时：{fh:.2f} h，pooled FPR：{summary['pooled_false_alarms_per_hour']:.4f}/h",
        f"- 命中时平均提前量：{summary['mean_lead_minutes_when_successful']:.2f} min（中位 {summary['median_lead_minutes_when_successful']:.2f} min）",
        f"- 参数：{summary['fusion_summary']['params_before']} → {summary['fusion_summary']['params_after']}（真删除分支）；平均 checkpoint 文件：{summary['fusion_summary']['mean_ckpt_file_mb']:.3f} MB",
        f"- 实测前向耗时：{summary['fusion_summary']['mean_unfused_ms']:.3f} → {summary['fusion_summary']['mean_fused_ms']:.3f} ms/窗，平均加速 {summary['fusion_summary']['mean_speedup']:.3f}×（设备：{summary['fusion_summary']['device_name']}）",
    ]
    atomic_write_text(out_dir / "deploy_validation_summary.md", "\n".join(md))
    make_zip(out_dir / "deploy_validation_review.zip",
             [out_dir / "deploy_validation_summary.json", out_dir / "deploy_validation_summary.md", out_dir / "deploy_validation_per_run.csv"])
    from fix_common_20261229 import publish_review
    publish_review(out_dir / "deploy_validation_review.zip")
    print("\n".join(md), flush=True)


def run_final(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_root)
    requested = [x.strip() for x in args.patients.split(",") if x.strip()] if args.patients else list(REPNET_PATIENTS)
    shard_patients = [p for i, p in enumerate(requested) if i % args.num_shards == args.shard]
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"[final train scope] total_selected={len(requested)} shard={args.shard}/{args.num_shards} shard_patients={len(shard_patients)} ({'no held-out fold; deployment checkpoints only'})", flush=True)
    for pname in shard_patients:
        ckpt_path = out_dir / "final_checkpoints" / f"{pname}_final_deploy.pt"
        if args.resume and ckpt_path.exists():
            print(f"[resume] skip final {pname}", flush=True)
            continue
        meta = load_clean_cache_meta(cache_root / pname)
        w = build_clean_patient_windows(meta, REPNET_WIN_SEC, fs=FS, pred_label_sec=300.0, sih_sec=4 * 3600.0,
                                        det_interictal_rule="legacy_zero", stride_sec=REPNET_WIN_SEC)
        starts, ends = w["gstart"], w["gend"]
        rep_pre = np.zeros(len(starts), dtype=bool)
        rep_sih = np.zeros(len(starts), dtype=bool)
        for s, e in meta["all_global_seizures_abs"]:
            rep_pre |= (starts >= float(s) - 2100.0 - 1e-6) & (ends <= float(s) - 300.0 + 1e-6)
            rep_sih |= (ends > float(s) - 4 * 3600.0 + 1e-9) & (starts < float(e) + 4 * 3600.0 - 1e-9)
        w["pred_label"] = np.where(rep_pre, 1, np.where(~rep_sih, 0, -1)).astype(np.int8)
        w["dp"] = w["pred_label"] >= 0
        # No held-out seizure exclusion; still use non-overlapping train/val blocks for early stopping.
        train_items, val_items, _, split_info = build_file_disjoint_train_val(
            meta, w, [], [], val_block_frac=args.val_block_frac, seed=args.seed)
        model, fit_info = fit_clean_repnet(args, meta, train_items, val_items, device, args.seed, f"{pname}_final")
        model.eval()
        model.fuse()
        ckpt_obj = {
            "model_kind": "repnet_deploy_clean_v1", "state_dict": model.state_dict(),
            "widths": list(args.widths), "dropout_p": float(args.dropout), "deploy_fused": True,
            "channels": meta["channels"], "unit": "uV", "fs": FS,
            "win_sec": REPNET_WIN_SEC, "stride_sec": REPNET_WIN_SEC,
            "filter": meta.get("filter", "none"), "filter_phase": meta.get("filter_phase", "none"),
            "missing_policy": meta.get("missing_policy", "zero_fill"), "max_missing_frac": args.max_missing_frac,
            "pred_threshold": args.pred_threshold, "k": args.k, "n": args.n,
            "refractory": args.refractory, "mmcd_d": args.mmcd_d, "infer_batch": args.infer_batch,
            "patient": pname, "checkpoint_usage": "final_all_seizures_no_heldout_benchmark",
            "best_epoch": fit_info["best_epoch"], "split_info": split_info,
        }
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_ck = ckpt_path.parent / f".tmp_{os.getpid()}_{ckpt_path.name}"
        torch.save(ckpt_obj, tmp_ck)
        os.replace(tmp_ck, ckpt_path)
        # Verify clean reload
        fresh = RepNetFixed(tuple(args.widths), dropout=float(args.dropout), deploy=True).to(device)
        fresh.load_state_dict(safe_torch_load(ckpt_path, map_location=device)["state_dict"], strict=True)
        del model, fresh
        gc.collect()
        print(f"[final saved] {pname} -> {ckpt_path} ({ckpt_path.stat().st_size/1048576:.3f} MB)", flush=True)


def self_test():
    # Verify item split zero overlap and clean fusion checkpoint roundtrip on synthetic uV arrays
    with tempfile_dir() as td:
        td = Path(td)
        meta_pdir = td / "cache" / "repnet" / "chb98"
        meta_pdir.mkdir(parents=True)
        from fix_common_20261229 import atomic_save_npy
        rng = np.random.default_rng(11)
        base0 = 1_700_000_000.0
        files = []
        # 3 files of 2 hours -> SIH4h would exclude everything if seizures in every file; use 3 files with seizures spaced 5h apart so interictal exists
        seizures = []
        abs0_list = [base0, base0 + 40000.0, base0 + 98200.0, base0 + 150000.0]
        for fi, abs0 in enumerate(abs0_list):
            dur = 600.0
            n = int(dur * FS)
            atomic_save_npy(meta_pdir / f"s{fi}.npy", rng.normal(0, 30, size=(22, n)).astype(np.float16))
            files.append({"file": f"s{fi}.edf", "npy_name": f"s{fi}.npy", "abs_start": abs0, "duration": dur, "n_samples": n, "padded_channels": ["T7-FT9"] if fi == 1 else []})
        # Two seizures placed relative to files: seizure0 right after file0 (within 5min-35m preictal overlaps file0? Need pre windows inside file: set seizure0 onset = abs0_file0 + dur + 600 -> preictal [onset-2100,onset-300] covers last 30min before onset including file0 span!)
        s0_on = (base0 + 40000.0) + 1800.0
        s1_on = base0 + 100000.0
        all_sz = [(s0_on, s0_on + 120.0), (s1_on, s1_on + 120.0)]
        meta_obj = {
            "unit": "uV", "storage_dtype": "float16", "paper": "repnet", "patient": "chb98", "fs": FS,
            "channels": REPNET_CHANNELS, "filter": "none", "filter_phase": "none", "missing_policy": "zero_fill",
            "all_global_seizures_abs": all_sz, "evaluable_seizures_abs": all_sz, "files": files,
        }
        atomic_write_json(meta_pdir / "meta.json", meta_obj)
        meta = load_clean_cache_meta(meta_pdir)
        w = build_clean_patient_windows(meta, REPNET_WIN_SEC, fs=FS, pred_label_sec=300, sih_sec=4 * 3600,
                                        det_interictal_rule="legacy_zero")
        starts, ends = w["gstart"], w["gend"]
        rep_pre = np.zeros(len(starts), dtype=bool)
        rep_sih = np.zeros(len(starts), dtype=bool)
        for s, e in all_sz:
            rep_pre |= (starts >= s - 2100.0 - 1e-6) & (ends <= s - 300.0 + 1e-6)
            rep_sih |= (ends > s - 4 * 3600.0 + 1e-9) & (starts < e + 4 * 3600.0 - 1e-9)
        w["pred_label"] = np.where(rep_pre, 1, np.where(~rep_sih, 0, -1)).astype(np.int8)
        assert int((w["pred_label"] == 1).sum()) > 5 and int((w["pred_label"] == 0).sum()) > 5

        # Select test file containing preictal of seizure0: file0 span ends 30min before s0_on -> preictal [s0-35m,s0-5m] overlaps file0 [s0-30m-? ] -> file0 ends s0-30m, preictal overlaps last25min of file0!
        test_f = [1]
        tr, va, tfi, info = build_file_disjoint_train_val(meta, w, [0], test_f, seed=7)
        assert 1 not in set(tf for tf in tr[:, 0].tolist()) and 1 not in set(va[:, 0].tolist()), "test file leaked into training"
        assert len(tr) > 0 and len(va) > 0

        # Tiny model train 1 epoch few batches then true fuse/save/load/uV score determinism
        args_ns = argparse.Namespace(widths=(4, 8, 16), dropout=0.1, lr=4e-3, fc_lr=3e-4, weight_decay=0.01,
                                     batch_size=16, eval_batch=16, workers=0, epochs=1, patience=1,
                                     max_batches_per_epoch=2)
        model, info_fit = fit_clean_repnet(args_ns, meta, tr, va, torch.device("cpu"), 42, "selftest")
        assert info_fit["train_params_before_fuse"] > 0
        model.eval()
        uv = rng.normal(0, 40, size=(22, 256 * 300)).astype(np.float32)
        times1, base1, mm1 = score_uv_stream(model, uv, FS, mmcd_d=2)
        model.fuse()
        times2, base2, mm2 = score_uv_stream(model, uv, FS, mmcd_d=2)
        assert np.allclose(base1, base2, atol=1e-5)
        assert np.allclose(mm1, mm2, atol=1e-5)
        # Save fused clean ckpt -> fresh deploy load -> identical predictions and deterministic rerun
        ck_path = td / "mini_deploy.pt"
        ck = {"model_kind": "repnet_deploy_clean_v1", "state_dict": model.state_dict(),
              "widths": [4, 8, 16], "dropout_p": 0.1, "deploy_fused": True,
              "channels": REPNET_CHANNELS, "unit": "uV", "fs": FS, "win_sec": 15.0, "stride_sec": 15.0,
              "filter": "none", "filter_phase": "none", "missing_policy": "zero_fill", "max_missing_frac": 0.25,
              "pred_threshold": 0.1, "k": 8, "n": 10, "refractory": 1800.0, "mmcd_d": 2, "infer_batch": 16,
              "patient": "chb98"}
        tmp = ck_path.with_suffix(".tmp")
        torch.save(ck, tmp)
        os.replace(tmp, ck_path)
        fresh = RepNetFixed((4, 8, 16), dropout=0.1, deploy=True)
        fresh.load_state_dict(safe_torch_load(ck_path)["state_dict"], strict=True)
        _, b1, m1 = score_uv_stream(model, uv, FS)
        _, b2, m2 = score_uv_stream(fresh, uv, FS)
        assert np.allclose(b1, b2, atol=1e-6) and np.allclose(m1, m2, atol=1e-6)
        # Deterministic repeat gives exactly identical mmcd
        _, _, m3 = score_uv_stream(fresh, uv, FS)
        assert np.array_equal(m2, m3)
        # Verify for 1000 uV input score_uv_stream model receives exactly 1000 uV (mean check via pre-hook)
        captured = []
        h = fresh.stem_conv.register_forward_pre_hook(lambda mod, inp: captured.append(float(inp[0].mean())))
        uv_const = np.full((22, 3840), 1000.0, dtype=np.float32)
        score_uv_stream(fresh, uv_const, FS)
        h.remove()
        assert abs(captured[0] - 1000.0) < 1e-3, captured[0]
    print("REP DEPLOY SELF-TEST PASSED")


import contextlib


@contextlib.contextmanager
def tempfile_dir():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        yield td


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("validate", "aggregate", "final", "infer"), default="validate")
    ap.add_argument("--cache-root", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "repnet"))
    ap.add_argument("--chb-root", default=str(Path.home() / "chb-mit"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p04_deploy" / "validation"))
    ap.add_argument("--patients", default=",".join(REPNET_PATIENTS))
    ap.add_argument("--folds-per-patient", type=int, default=1)
    ap.add_argument("--extra-inter-test-files", type=int, default=2)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--widths", type=parse_widths, default=(16, 32, 64))
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=4e-3)
    ap.add_argument("--fc-lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--val-block-frac", type=float, default=0.2)
    ap.add_argument("--min-pre-span-coverage", type=float, default=0.5)
    ap.add_argument("--pred-threshold", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--refractory", type=float, default=1800.0)
    ap.add_argument("--mmcd-d", type=int, default=2)
    ap.add_argument("--infer-batch", type=int, default=64)
    ap.add_argument("--bench-batch", type=int, default=32)
    ap.add_argument("--bench-windows", type=int, default=256)
    ap.add_argument("--max-batches-per-epoch", type=int, default=0)
    ap.add_argument("--use-cache-array-for-test", action="store_true", help="diagnostic/unit-test mode; production default uses raw EDF")
    ap.add_argument("--max-missing-frac", type=float, default=0.25)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--edf", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--save-arrays-npz", default="")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        from fix_common_20261229 import isolated_review_env
        with isolated_review_env():
            self_test()
        return
    if args.mode == "validate":
        run_validate(args)
    elif args.mode == "aggregate":
        run_aggregate(args)
    elif args.mode == "final":
        run_final(args)
    elif args.mode == "infer":
        if not args.checkpoint or not args.edf:
            raise SystemExit("--mode infer requires --checkpoint and --edf")
        device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
        info, times, base, mmcd, _ = predict_edf_from_checkpoint(
            args.checkpoint, args.edf, device, threshold_override=args.threshold)
        out_json = Path(args.out_json) if args.out_json else Path(str(args.edf) + ".repnet_deploy_clean.json")
        atomic_write_json(out_json, info)
        if args.save_arrays_npz:
            atomic_save_npz(args.save_arrays_npz, times=times, base=base, mmcd=mmcd)
        print(json.dumps({k: v for k, v in info.items() if k != "alarm_times_sec_from_edf_start"}, ensure_ascii=False, indent=2), flush=True)
        print("alarm_count=", info["alarm_count"], "first_alarms=", info["alarm_times_sec_from_edf_start"][:20], flush=True)


if __name__ == "__main__":
    main()
