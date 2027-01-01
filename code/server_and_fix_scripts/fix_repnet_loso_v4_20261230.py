#!/usr/bin/env python
"""Standalone clean RepNet patient-specific LOSO training, MMCD/MCD evaluation and export.

NEW script; does not modify or overwrite any original project code or results.
Uses only fix_common_20261229.py (already uploaded and hash-locked on server) plus
clean float16-uV caches built by fix_timeline_cache_20261229.py --paper repnet.

Paper constants verified directly from Li et al., IEEE TNSRE 31 (2023) 180-191:
  SPH = 5 min, SOP = 30 min, inter-ictal exclusion distance = 4 h (Table IV footnote);
  preictal = [onset - SPH - SOP, onset - SPH]; window = 15 s (15x256) x 22 ch (Table II);
  AdamW lr=0.004 (classifier fine-tune lr=0.0003), betas=(0.9,0.999), batch=128,
  up to 40 epochs with early-stopping patience=10, dropout=0.1, refractory=30 min,
  k-of-n "120 s of 150 s" (at non-overlapping 15 s windows: k=8, n=10), MMCD D=2.
MMCD definitions:
  mmcd_causal: trailing D-window mean ending at current window (strictly causal);
  mmcd_paper: paper Eq.(4)-(6) non-overlapping block mean broadcast within block
              (non-causal look-ahead by design; kept as paper-native reference only).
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
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from fix_common_20261229 import (
    FS, REPNET_WIN_SEC, REPNET_CHANNELS, REPNET_PATIENTS, REPNET_PAPER_SEIZURES,
    RepNetFixed, load_clean_cache_meta, count_parameters, count_macs, model_size_bytes,
    binary_auc, set_seed, atomic_write_json, atomic_write_text, atomic_save_npz,
    write_csv, make_zip, publish_review, isolated_review_env, safe_torch_load,
    apply_mmcd, kofn_alert_events, contiguous_segment_ids, eval_prediction_events,
    merge_intervals, subtract_intervals, intersect_intervals, interval_hours,
    time_in_intervals, read_edf_uv_with_policy,
)


# Reference values read directly from paper Table IV (p.186). Used ONLY as reference columns.
REPNET_PAPER_TABLE_IV = {
    "chb01": (7, 17.0, 100.0, 0.000, 1.000), "chb02": (3, 23.0, 66.7, 0.000, 0.846),
    "chb03": (6, 25.0, 100.0, 0.000, 0.999), "chb05": (5, 14.0, 100.0, 0.000, 1.0),
    "chb08": (5, 5.0, 100.0, 0.000, 1.0), "chb09": (4, 46.3, 75.0, 0.043, 0.809),
    "chb10": (7, 24.0, 85.7, 0.000, 0.909), "chb11": (2, 32.0, 100.0, 0.000, 0.997),
    "chb13": (5, 14.0, 100.0, 0.143, 0.999), "chb14": (7, 5.0, 85.7, 0.200, 0.777),
    "chb16": (6, 7.0, 83.3, 0.000, 0.924), "chb17": (3, 6.0, 100.0, 0.000, 1.0),
    "chb18": (6, 24.0, 100.0, 0.000, 1.0), "chb19": (3, 25.0, 100.0, 0.000, 1.0),
    "chb20": (6, 20.0, 100.0, 0.000, 0.997), "chb21": (4, 24.0, 100.0, 0.000, 1.0),
    "chb22": (3, 13.0, 66.7, 0.231, 0.883), "chb23": (5, 12.9, 100.0, 0.078, 0.997),
}


# ---------------- Pure interval helpers (vectorized, unit-tested) ----------------

def merge_touching(intervals, tol=1e-6):
    ivs = sorted((float(a), float(b)) for a, b in intervals if float(b) > float(a))
    out = []
    for a, b in ivs:
        if out and a <= out[-1][1] + tol:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def merge_touching_arr(intervals, tol=1e-6):
    ivs = merge_touching(intervals, tol=tol)
    if not ivs:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    arr = np.asarray(ivs, dtype=np.float64)
    return arr[:, 0], arr[:, 1]


def overlap_mask(gs, ge, intervals):
    """Strict overlap test: window [g, e] overlaps interval [a, b] iff b_j > g and a_j < e."""
    a_arr, b_arr = merge_touching_arr(intervals)
    gs = np.asarray(gs, dtype=np.float64)
    ge = np.asarray(ge, dtype=np.float64)
    if len(a_arr) == 0:
        return np.zeros(gs.shape, dtype=bool)
    i_lo = np.searchsorted(b_arr, gs, side="right")
    i_hi = np.searchsorted(a_arr, ge, side="left")
    return (ge > gs) & (i_lo < i_hi)


def fully_inside_mask(gs, ge, intervals, tol=1e-6):
    """True iff window [g, e] lies inside one merged interval (closed boundaries within tol)."""
    a_arr, b_arr = merge_touching_arr(intervals)
    gs = np.asarray(gs, dtype=np.float64)
    ge = np.asarray(ge, dtype=np.float64)
    if len(a_arr) == 0:
        return np.zeros(gs.shape, dtype=bool)
    idx = np.searchsorted(a_arr, gs + tol, side="right") - 1
    idx_c = np.maximum(idx, 0)
    return (idx >= 0) & (b_arr[idx_c] >= ge - tol)


def time_in_iv_scalar(ts, intervals):
    return time_in_intervals(np.asarray(ts, dtype=np.float64), merge_touching(intervals))


def _finite_mean(vals):
    arr = np.asarray([float(v) for v in vals if v is not None and np.isfinite(float(v))], dtype=np.float64)
    return float(arr.mean()) if arr.size else float("nan")


def _safe_div(a, b):
    return float(a) / float(b) if b else float("nan")


# ---------------- Window grids and datasets ----------------

def build_rep_grid(meta, win_sec, stride_sec, session_gap_sec=2.0):
    win_samples = int(round(win_sec * FS))
    step_samples = int(round(stride_sec * FS))
    file_idx, local_starts, gstarts, gends, raw_seg, sess_of_file = [], [], [], [], [], []
    sess_id = -1
    prev_end = None
    for fi, f in enumerate(meta["files"]):
        abs0 = float(f["abs_start"])
        n = int(f["n_samples"])
        dur = n / float(FS)
        if prev_end is None or (abs0 - prev_end) > session_gap_sec:
            sess_id += 1
        sess_of_file.append(sess_id)
        prev_end = max(prev_end if prev_end is not None else abs0, abs0 + dur)
        starts = np.arange(0, max(0, n - win_samples + 1), step_samples, dtype=np.int64)
        if len(starts):
            file_idx.extend([fi] * len(starts))
            local_starts.extend(starts.tolist())
            gs = abs0 + starts.astype(np.float64) / float(FS)
            gstarts.extend(gs.tolist())
            gends.extend((gs + win_sec).tolist())
            raw_seg.extend([fi] * len(starts))
    return {
        "file_idx": np.asarray(file_idx, dtype=np.int64),
        "local_start": np.asarray(local_starts, dtype=np.int64),
        "gstart": np.asarray(gstarts, dtype=np.float64),
        "gend": np.asarray(gends, dtype=np.float64),
        "file_id_raw": np.asarray(raw_seg, dtype=np.int64),
        "seg_id": np.asarray([sess_of_file[int(fi)] for fi in file_idx], dtype=np.int64) if file_idx else np.empty(0, dtype=np.int64),
    }


def build_preictal_candidate_rows(meta, pre_intervals, win_sec, pos_stride_sec, session_gap_sec=2.0):
    """Fine-stride candidate rows ONLY inside given preictal intervals (never scans whole recording)."""
    win_samples = int(round(win_sec * FS))
    step_samples = int(round(pos_stride_sec * FS))
    file_idx, local_starts = [], []
    prev_end = None
    sess_id = -1
    seg_ids = []
    for fi, f in enumerate(meta["files"]):
        abs0 = float(f["abs_start"])
        n = int(f["n_samples"])
        end_abs = abs0 + n / float(FS)
        if prev_end is None or (abs0 - prev_end) > session_gap_sec:
            sess_id += 1
        prev_end = max(prev_end if prev_end is not None else abs0, end_abs)
        for a, b in pre_intervals:
            lo = max(float(a), abs0)
            hi = min(float(b), end_abs)
            if hi - lo < win_sec - 1e-9:
                continue
            st_min = int(math.ceil((lo - abs0) * FS - 1e-6))
            st_max = int(math.floor((hi - abs0) * FS - win_samples + 1e-6))
            if st_max < st_min:
                continue
            starts = np.arange(st_min, st_max + 1, step_samples, dtype=np.int64)
            if len(starts):
                file_idx.extend([fi] * len(starts))
                local_starts.extend(starts.tolist())
                seg_ids.extend([sess_id] * len(starts))
    gstart = np.array([float(meta["files"][fi]["abs_start"]) + ls / float(FS) for fi, ls in zip(file_idx, local_starts)], dtype=np.float64)
    order = np.argsort(gstart, kind="mergesort") if len(gstart) else np.empty(0, dtype=np.int64)
    file_idx = np.asarray(file_idx, dtype=np.int64)[order] if len(order) else np.empty(0, dtype=np.int64)
    local_starts = np.asarray(local_starts, dtype=np.int64)[order] if len(order) else np.empty(0, dtype=np.int64)
    gstart = gstart[order] if len(order) else np.empty(0, dtype=np.float64)
    seg_id = np.asarray(seg_ids, dtype=np.int64)[order] if len(order) else np.empty(0, dtype=np.int64)
    return {"file_idx": file_idx, "local_start": local_starts, "gstart": gstart, "gend": gstart + win_sec, "seg_id": seg_id}


class RepIndexDataset(torch.utils.data.Dataset):
    def __init__(self, meta, file_idx, local_start, labels, win_samples, norm=False):
        self.pdir = Path(meta["_pdir"])
        self.files = meta["files"]
        self.fi = np.asarray(file_idx, dtype=np.int64)
        self.ls = np.asarray(local_start, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)
        self.win_samples = int(win_samples)
        self.norm = bool(norm)
        self._cache = {}

    def __len__(self):
        return len(self.fi)

    def close(self):
        for arr in self._cache.values():
            mm = getattr(arr, "_mmap", None)
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
        self._cache.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _arr(self, fi):
        fi = int(fi)
        if fi not in self._cache:
            self._cache[fi] = np.load(self.pdir / self.files[fi]["npy_name"], mmap_mode="r")
        return self._cache[fi]

    def __getitem__(self, pos):
        arr = self._arr(self.fi[pos])
        st = int(self.ls[pos])
        x = arr[:, st:st + self.win_samples].astype(np.float32)
        if self.norm:
            x = (x - x.mean()) / (x.std() + 1e-6)
        return torch.from_numpy(np.ascontiguousarray(x.T)), int(self.labels[pos]), int(pos)


class MutableEpochBatchSampler:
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


# ---------------- Model utilities, MC dropout and inference ----------------

def set_mc_dropout_only(model):
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d)):
            m.train()


def fuse_model_clean_copy(model):
    fused = copy.deepcopy(model)
    fused.fuse()
    fused.eval()
    return fused


def model_profile(model, win_sec, n_channels, device):
    probe = torch.randn(1, int(round(win_sec * FS)), int(n_channels), device=device)
    was_training = model.training
    model.eval()
    macs = count_macs(model, probe)
    if was_training:
        model.train()
    return {
        "params": int(count_parameters(model)),
        "macs": int(macs),
        "model_size_bytes_train": int(model_size_bytes(model)),
    }


def predict_rep_arrays(model, meta, w, indices, labels, win_sec, batch_size, device,
                       mcd_t=5, window_norm=False, mc_seed=12345):
    idx = np.asarray(indices, dtype=np.int64)
    lab = np.asarray(labels, dtype=np.int64)
    ds = RepIndexDataset(meta, w["file_idx"][idx], w["local_start"][idx], lab,
                         int(round(win_sec * FS)), norm=window_norm)
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0,
                                        pin_memory=torch.cuda.is_available())
    n_ch = len(meta["channels"])

    def run_probs(mode, seed=None, t_passes=1):
        if mode == "eval":
            model.eval()
        else:
            set_mc_dropout_only(model)
        if seed is not None:
            torch.manual_seed(int(seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(seed))
        out = []
        with torch.no_grad():
            for xb, _, pos in loader:
                xb = xb.to(device=device, non_blocking=True)
                if mode == "mcd":
                    b = xb.shape[0]
                    xr = xb.unsqueeze(0).expand(t_passes, *xb.shape).reshape(t_passes * b, 1, int(round(win_sec * FS)), n_ch)
                    logits = model(xr)
                    p = torch.softmax(logits, dim=1)[:, 1].reshape(t_passes, b).mean(dim=0)
                else:
                    logits = model(xb)
                    p = torch.softmax(logits, dim=1)[:, 1]
                out.append(p.detach().cpu().numpy().astype(np.float32))
        return np.concatenate(out) if out else np.empty(0, dtype=np.float32)

    prob_eval = run_probs("eval")
    prob_mc1 = run_probs("mc", seed=mc_seed + 11)
    prob_mcd = run_probs("mcd", seed=mc_seed + 22, t_passes=max(1, int(mcd_t)))
    model.eval()
    ds.close()
    del loader, ds
    gc.collect()
    return prob_eval, prob_mc1, prob_mcd


def predict_repnet_uv(model, data_uv, fs, win_sec=15.0, stride_sec=15.0, batch_size=64,
                      device=None, window_norm=False):
    """Deterministic eval-mode sliding inference on (C, T) uV array; returns window-end times, prob, causal MMCD D=2."""
    data = np.asarray(data_uv, dtype=np.float32)
    win = int(round(win_sec * fs))
    step = int(round(stride_sec * fs))
    if data.shape[1] < win:
        return np.empty(0), np.empty(0), np.empty(0)
    starts = np.arange(0, data.shape[1] - win + 1, step, dtype=np.int64)
    device = device or next(model.parameters()).device
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(starts), batch_size):
            chunk = starts[i:i + batch_size]
            xb = np.stack([data[:, s:s + win].T for s in chunk], axis=0).astype(np.float32)
            if window_norm:
                xb = (xb - xb.mean(axis=1, keepdims=True)) / (xb.std(axis=1, keepdims=True) + 1e-6)
            xt = torch.from_numpy(np.ascontiguousarray(xb)).to(device)
            lp = model(xt)
            probs.append(torch.softmax(lp, dim=1)[:, 1].cpu().numpy())
    p = np.concatenate(probs) if probs else np.empty(0, dtype=np.float32)
    times = (starts.astype(np.float64) + win) / float(fs)
    seg = np.zeros(len(times), dtype=np.int64)
    mmcd_c = apply_mmcd(p, seg, D=2, causal=True)
    return times, p, mmcd_c


# ---------------- Fold training ----------------

def _train_config_dict(args):
    return {
        "win_sec": float(args.win_sec), "stride_sec": float(args.stride_sec),
        "pos_stride_sec": float(args.pos_stride_sec), "session_gap_sec": float(args.session_gap_sec),
        "sop_sec": float(args.sop_sec), "sph_sec": float(args.sph_sec), "sih_sec": float(args.sih_sec),
        "epochs": int(args.epochs), "patience": int(args.patience), "min_delta": float(args.min_delta),
        "batch_size": int(args.batch_size), "lr": float(args.lr), "fc_lr": float(args.fc_lr),
        "beta1": float(args.beta1), "beta2": float(args.beta2), "weight_decay": float(args.weight_decay),
        "dropout": float(args.dropout), "widths": [int(x) for x in str(args.widths).split(",")],
        "window_norm": bool(args.window_norm), "inter_test_frac": float(args.inter_test_frac),
        "split_rule_version": "v4_clean_inter_timeblock_guard_test_fixed_per_patient",
        "test_block_sec": float(getattr(args, "test_block_sec", 600.0)),
        "min_test_block_sec": float(getattr(args, "min_test_block_sec", 120.0)),
        "val_frac": float(args.val_frac), "val_block_sec": float(args.val_block_sec),
        "mcd_t": int(args.mcd_t), "mc_seed_base": int(args.mc_seed_base),
    }


def patient_common_split(meta, w, args, patient_pos_idx):
    """Fixed clean interictal TIME BLOCKS for ALL folds of this patient (seed independent of fold k).

    Clean interictal intervals exclude every seizure's [s-SIH, e+SIH] (4 h SIH). Split into blocks of
    test_block_sec (drop edge fragments shorter than min_test_block_sec, leaving them unused as buffers).
    Select ~inter_test_frac blocks deterministically per patient (canonical patient index seed) for test;
    training negatives come from remaining clean interictal outside a win_sec guard band around test blocks.
    """
    seizures = meta["evaluable_seizures_abs"]
    sih_sec = float(args.sih_sec)
    all_sih = merge_touching([(float(s) - sih_sec, float(e) + sih_sec) for s, e in seizures])
    rec_iv = merge_touching([(float(f["abs_start"]), float(f["abs_start"]) + int(f["n_samples"]) / float(FS))
                             for f in meta["files"]])
    clean_inter_rec = subtract_intervals(rec_iv, all_sih)
    block_sec = float(getattr(args, "test_block_sec", 600.0))
    min_block = float(getattr(args, "min_test_block_sec", 120.0))
    blocks = []
    for a0, b0 in clean_inter_rec:
        x = float(a0)
        while b0 - x >= min_block - 1e-9:
            bb = min(x + block_sec, float(b0))
            if bb - x >= min_block - 1e-9:
                blocks.append((x, bb))
            x = bb
    if not blocks:
        raise RuntimeError(f"{meta['patient']}: no clean interictal block outside SIH available for splitting")

    if pname_in_repnet(meta["patient"]):
        seed_off = list(REPNET_PATIENTS).index(meta["patient"]) * 1009
    else:
        seed_off = int(patient_pos_idx) * 1009
    rng = random.Random(int(args.seed) + seed_off + 555)
    nb = len(blocks)
    if nb >= 2:
        npick = max(1, min(nb - 1, int(round(float(args.inter_test_frac) * nb))))
        pick_idx = sorted(rng.sample(range(nb), npick))
        test_blocks = [blocks[i] for i in pick_idx]
    else:
        a0, b0 = blocks[0]
        mid = 0.5 * (a0 + b0)
        test_blocks = [(mid, b0)]
    win_sec = float(args.win_sec)
    tb_guard = [(a0 - win_sec, b0 + win_sec) for a0, b0 in test_blocks]
    return {"test_blocks": test_blocks, "tb_guard": tb_guard, "clean_inter_rec": clean_inter_rec, "rec_iv": rec_iv}


def pname_in_repnet(pname):
    return pname in REPNET_PATIENTS


def select_fold_pools(w, wp, test_blocks, tb_guard, heldout_zone_k, target_guard_iv,
                      pre_train_iv, sph_ictal_all, clean_inter_rec, win_sec):
    """v4 time-block holdout selection with guard band:
    - Interictal negatives from clean_inter_rec outside guard bands around test blocks.
    - Preictal positives from other seizures' preictal outside target_guard, sph_ictal and test_blocks.
    - Test stream = all main-grid windows wholly inside test_blocks (guaranteed disjoint from train by guard
      band and fixed across folds) plus heldout-zone windows that do not overlap any training candidate span.
    """
    p_gs, p_ge = wp["gstart"], wp["gend"]
    pos_ok = (fully_inside_mask(p_gs, p_ge, pre_train_iv)
              & ~overlap_mask(p_gs, p_ge, sph_ictal_all)
              & ~overlap_mask(p_gs, p_ge, target_guard_iv)
              & ~overlap_mask(p_gs, p_ge, test_blocks))
    pos_rows_wp = np.flatnonzero(pos_ok)

    n_gs, n_ge = w["gstart"], w["gend"]
    neg_ok = (fully_inside_mask(n_gs, n_ge, clean_inter_rec)
              & ~overlap_mask(n_gs, n_ge, tb_guard)
              & ~overlap_mask(n_gs, n_ge, target_guard_iv))
    neg_rows_w = np.flatnonzero(neg_ok)

    tr_gs = np.concatenate([wp["gstart"][pos_rows_wp], w["gstart"][neg_rows_w]])
    tr_ge = tr_gs + float(win_sec)
    train_spans = merge_touching(list(zip(tr_gs.tolist(), tr_ge.tolist())))

    in_tb = fully_inside_mask(n_gs, n_ge, test_blocks)
    in_hz = time_in_iv_scalar(0.5 * (n_gs + n_ge), heldout_zone_k)
    test_mask = in_tb | (in_hz & ~overlap_mask(n_gs, n_ge, train_spans))
    test_idx = np.flatnonzero(test_mask)
    test_idx = test_idx[np.argsort(n_gs[test_idx], kind="mergesort")]
    test_stream_intervals = merge_touching(list(zip(n_gs[test_idx].tolist(), n_ge[test_idx].tolist())))
    return pos_rows_wp, neg_rows_w, test_idx, test_stream_intervals


def train_one_fold(args, meta, w, wp, patient_split, heldout, patient_pos_idx, device, out_dir, run_macs, train_config):
    patient = meta["patient"]
    seizures = meta["evaluable_seizures_abs"]
    k = int(heldout)
    json_path = Path(out_dir) / "folds" / f"{patient}_k{k:03d}.json"
    npz_path = Path(out_dir) / "folds" / f"{patient}_k{k:03d}_probs.npz"
    ckpt_path = Path(out_dir) / "checkpoints" / f"{patient}_k{k:03d}.pt"
    if args.resume and json_path.exists() and npz_path.exists():
        old = json.loads(json_path.read_text(encoding="utf-8"))
        if old.get("train_config") != train_config:
            raise SystemExit(f"{json_path} 已有 fold 的 train_config 与当前命令不一致；拒绝混用。请换全新 --out 或确认配置后去掉 --resume。")
        print(f"[resume] skip existing fold {patient} k={k}", flush=True)
        return old

    t0 = time.time()
    fold_seed = int(args.seed) + int(patient_pos_idx) * 1009 + k * 917
    set_seed(fold_seed)
    s_k, e_k = float(seizures[k][0]), float(seizures[k][1])
    sih = float(args.sih_sec)
    sph = float(args.sph_sec)
    sop = float(args.sop_sec)

    heldout_zone = [(s_k - sih, e_k + sih)]
    target_guard_iv = [(s_k - sph - sop, s_k - sph)]
    test_blocks = patient_split["test_blocks"]
    tb_guard = patient_split["tb_guard"]

    train_seiz = [s for j, s in enumerate(seizures) if j != k]
    pre_train_iv = merge_touching([(float(s) - sph - sop, float(s) - sph) for s, _ in train_seiz])
    sph_ictal_all = merge_touching([(float(s) - sph, float(e)) for s, e in seizures])
    clean_inter_rec = patient_split["clean_inter_rec"]
    pos_rows_wp, neg_rows_w, test_idx, test_stream_intervals = select_fold_pools(
        w, wp, test_blocks, tb_guard, heldout_zone, target_guard_iv,
        pre_train_iv, sph_ictal_all, clean_inter_rec, args.win_sec)

    if len(test_idx) == 0:
        raise RuntimeError(f"{patient} k={k}: empty test stream windows")
    if len(pos_rows_wp) == 0 or len(neg_rows_w) == 0:
        raise RuntimeError(f"{patient} fold {k}: empty positive ({len(pos_rows_wp)}) or negative ({len(neg_rows_w)}) training pool")

    cand_fi = np.concatenate([wp["file_idx"][pos_rows_wp], w["file_idx"][neg_rows_w]])
    cand_ls = np.concatenate([wp["local_start"][pos_rows_wp], w["local_start"][neg_rows_w]])
    cand_gs = np.concatenate([wp["gstart"][pos_rows_wp], w["gstart"][neg_rows_w]])
    cand_ge = cand_gs + float(args.win_sec)
    cand_lab = np.concatenate([np.ones(len(pos_rows_wp), dtype=np.int64), np.zeros(len(neg_rows_w), dtype=np.int64)])

    overlap_with_test = int(overlap_mask(cand_gs, cand_ge, test_stream_intervals).sum())
    overlap_guard = int(overlap_mask(cand_gs, cand_ge, target_guard_iv).sum())
    overlap_sph_ict = int(overlap_mask(cand_gs, cand_ge, sph_ictal_all).sum())
    if overlap_with_test != 0 or overlap_guard != 0 or overlap_sph_ict != 0:
        raise RuntimeError(f"{patient} k={k}: overlap violations test={overlap_with_test} guard={overlap_guard} sph_ict={overlap_sph_ict}")

    # Internal validation split (only from training candidates, block-based with overlap purge).
    val_block_sec = float(args.val_block_sec)
    use_es = False
    if float(args.val_frac) > 0 and int(args.patience) > 0:
        rng_v = np.random.default_rng(fold_seed + 4242)
        val_sub_all = []
        strat_ok = True
        for cls_val in (1, 0):
            sub = np.flatnonzero(cand_lab == cls_val)
            ub = np.unique(np.floor(cand_gs[sub] / val_block_sec).astype(np.int64))
            if len(ub) < 2:
                strat_ok = False
                break
            n_vb = min(max(1, int(round(float(args.val_frac) * len(ub)))), len(ub) - 1)
            vb_sel = set(rng_v.choice(ub, size=n_vb, replace=False).tolist())
            b_sub = np.floor(cand_gs[sub] / val_block_sec).astype(np.int64)
            val_sub_all.append(sub[np.array([int(b) in vb_sel for b in b_sub], dtype=bool)])
        if strat_ok and val_sub_all:
            val_pos_local = np.sort(np.concatenate(val_sub_all))
            val_iv = merge_touching(list(zip(cand_gs[val_pos_local].tolist(), cand_ge[val_pos_local].tolist())))
            tr_keep_local = np.flatnonzero(~overlap_mask(cand_gs, cand_ge, val_iv))
            tr_pos_c = int(np.sum(cand_lab[tr_keep_local] == 1))
            tr_neg_c = int(np.sum(cand_lab[tr_keep_local] == 0))
            va_pos_c = int(np.sum(cand_lab[val_pos_local] == 1))
            va_neg_c = int(np.sum(cand_lab[val_pos_local] == 0))
            if tr_pos_c > 0 and tr_neg_c > 0 and va_pos_c > 0 and va_neg_c > 0:
                if int(overlap_mask(cand_gs[tr_keep_local], cand_ge[tr_keep_local], val_iv).sum()) != 0:
                    raise RuntimeError("internal val purge failed: train/val window overlap")
                use_es = True
    if not use_es:
        tr_keep_local = np.arange(len(cand_lab), dtype=np.int64)
        val_pos_local = np.empty(0, dtype=np.int64)
        tr_pos_c = int(np.sum(cand_lab == 1))
        tr_neg_c = int(np.sum(cand_lab == 0))
        va_pos_c = va_neg_c = 0

    train_ds = RepIndexDataset(meta, cand_fi, cand_ls, cand_lab, int(round(args.win_sec * FS)), norm=args.window_norm)
    epoch_sampler = MutableEpochBatchSampler(args.batch_size)
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_sampler=epoch_sampler, num_workers=args.workers,
        pin_memory=torch.cuda.is_available(), persistent_workers=(args.workers > 0))
    val_loader = None
    if use_es:
        val_ds = RepIndexDataset(meta, cand_fi[val_pos_local], cand_ls[val_pos_local],
                                 cand_lab[val_pos_local], int(round(args.win_sec * FS)), norm=args.window_norm)
        val_loader = torch.utils.data.DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                                                 num_workers=0, pin_memory=torch.cuda.is_available())
    else:
        val_ds = None

    widths = tuple(int(x) for x in str(args.widths).split(","))
    model = RepNetFixed(widths=widths, dropout=args.dropout).to(device)
    fc_params = [p for n, p in model.named_parameters() if n.startswith("fc.")]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    opt = torch.optim.AdamW([
        {"params": other_params, "lr": float(args.lr)},
        {"params": fc_params, "lr": float(args.fc_lr)},
    ], betas=(float(args.beta1), float(args.beta2)), weight_decay=float(args.weight_decay))
    criterion = nn.CrossEntropyLoss()

    history = []
    best_loss = float("inf")
    best_epoch = 0
    bad_epochs = 0
    best_state = None
    pos_tr_local = tr_keep_local[cand_lab[tr_keep_local] == 1]
    neg_tr_local = tr_keep_local[cand_lab[tr_keep_local] == 0]

    for epoch in range(1, int(args.epochs) + 1):
        te = time.time()
        model.train()
        rng_e = np.random.default_rng(fold_seed + epoch * 31)
        n_each = min(len(pos_tr_local), len(neg_tr_local))
        p_sel = rng_e.choice(pos_tr_local, size=n_each, replace=False)
        n_sel = rng_e.choice(neg_tr_local, size=n_each, replace=False)
        ep_idx = np.concatenate([p_sel, n_sel])
        epoch_sampler.set_indices(ep_idx, seed=fold_seed + epoch * 31 + 7)

        loss_sum, nb, n_correct, n_seen = 0.0, 0, 0, 0
        for xb, yb, _ in train_loader:
            xb = xb.to(device=device, non_blocking=True)
            yb = yb.to(device=device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * int(yb.numel())
            nb += 1
            n_correct += int((logits.argmax(dim=1) == yb).sum().item())
            n_seen += int(yb.numel())

        val_loss = None
        if use_es:
            model.eval()
            v_sum, v_n = 0.0, 0
            with torch.no_grad():
                for xb, yb, _ in val_loader:
                    xb = xb.to(device=device, non_blocking=True)
                    yb = yb.to(device=device, non_blocking=True)
                    v_loss = criterion(model(xb), yb)
                    v_sum += float(v_loss.item()) * int(yb.numel())
                    v_n += int(yb.numel())
            val_loss = v_sum / max(1, v_n)
            if val_loss < best_loss - float(args.min_delta):
                best_loss = val_loss
                best_epoch = epoch
                bad_epochs = 0
                best_state = {k_name: v.detach().cpu().clone() for k_name, v in model.state_dict().items()}
            else:
                bad_epochs += 1

        history.append({"epoch": epoch, "train_loss": loss_sum / max(1, n_seen),
                        "train_acc": n_correct / max(1, n_seen), "val_loss": val_loss,
                        "epoch_train_windows": int(2 * n_each), "sec": time.time() - te})
        print(f"[{patient} k={k}] epoch {epoch}/{args.epochs} "
              f"L={loss_sum/max(1,n_seen):.4f} acc={n_correct/max(1,n_seen):.3f} "
              f"valL={val_loss if val_loss is not None else float('nan'):.4f} "
              f"ep_n={2*n_each} {time.time()-te:.1f}s", flush=True)
        if use_es and bad_epochs >= int(args.patience):
            print(f"[{patient} k={k}] early stop at epoch {epoch} (patience={args.patience}, best_epoch={best_epoch})", flush=True)
            break

    close_persistent_loader(train_loader)
    train_ds.close()
    del train_loader, train_ds
    if val_ds is not None:
        val_ds.close()
    del val_loader, val_ds
    gc.collect()

    epochs_ran = len(history)
    if use_es and best_state is not None:
        model.load_state_dict(best_state, strict=True)
    model.eval()

    # Clean test window labels (1: heldout preictal; 0: clean interictal outside all 4h SIH; -1: other).
    held_pre_iv = [(s_k - sph - sop, s_k - sph)]
    y_all = np.full(len(w["gstart"]), -1, dtype=np.int8)
    y_all[fully_inside_mask(w["gstart"], w["gend"], held_pre_iv)] = 1
    y_all[fully_inside_mask(w["gstart"], w["gend"], clean_inter_rec)] = 0
    y_test = y_all[test_idx].astype(np.int8)

    prob_eval, prob_mc1, prob_mcd = predict_rep_arrays(
        model, meta, w, test_idx, y_test, args.win_sec, args.eval_batch, device,
        mcd_t=args.mcd_t, window_norm=args.window_norm, mc_seed=int(args.mc_seed_base) + fold_seed)
    m_auc = (y_test == 0) | (y_test == 1)
    auc_clean = binary_auc(y_test[m_auc], prob_eval[m_auc]) if int((y_test == 1).sum()) > 0 and int((y_test == 0).sum()) > 0 else float("nan")

    if args.save_checkpoints:
        ckpt = {
            "model_kind": "repnet_fixed_clean_v1",
            "state_dict": {k_name: v.detach().cpu() for k_name, v in model.state_dict().items()},
            "widths": list(widths), "dropout": float(args.dropout),
            "channels": list(meta["channels"]), "win_sec": float(args.win_sec),
            "stride_sec": float(args.stride_sec), "filter": meta.get("filter", "none"),
            "filter_phase": meta.get("filter_phase", "none"),
            "missing_policy": meta.get("missing_policy", "zero_fill"), "max_missing_frac": 0.25,
            "window_norm": bool(args.window_norm), "patient": patient, "heldout": k,
            "onset": s_k, "end": e_k, "fold_seed": fold_seed, "train_config": train_config,
        }
        Path(out_dir, "checkpoints").mkdir(parents=True, exist_ok=True)
        torch.save(ckpt, ckpt_path)

    Path(out_dir, "folds").mkdir(parents=True, exist_ok=True)
    # NPZ written before JSON: presence of JSON means NPZ is complete for --resume.
    atomic_save_npz(
        npz_path, pred_eval=prob_eval, pred_mc1=prob_mc1, pred_mcd=prob_mcd,
        times=w["gend"][test_idx].astype(np.float64), t_start=w["gstart"][test_idx].astype(np.float64),
        seg_id=w["seg_id"][test_idx].astype(np.int64), pred_label=y_test,
        onset=np.float64(s_k), end=np.float64(e_k), heldout=np.int64(k),
        step_sec=np.float64(args.stride_sec), win_sec=np.float64(args.win_sec))

    del model, opt
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    pos_c = int((y_test == 1).sum())
    neg_c = int((y_test == 0).sum())
    label_config = {"sop_sec": sop, "sph_sec": sph, "sih_sec": sih, "preictal_def": "[onset-SPH-SOP, onset-SPH]"}
    fj = {
        "fold_complete": True, "patient": patient, "heldout": k,
        "seizure_onset": s_k, "seizure_end": e_k, "onset": s_k, "end": e_k,
        "n_evaluable_seizures_total": len(seizures),
        "merge_rule": meta.get("merge_rule"), "global_merged_total_meta": meta.get("global_merged_all_scanned_files_count"),
        "train_pos_candidates": int(len(pos_rows_wp)), "train_neg_candidates": int(len(neg_rows_w)),
        "train_after_val_split_windows": int(len(tr_keep_local)),
        "internal_val_windows": int(len(val_pos_local)),
        "early_stop_active": bool(use_es), "best_epoch": int(best_epoch if use_es else epochs_ran),
        "best_val_loss": best_loss if (use_es and math.isfinite(best_loss)) else None,
        "epochs_ran": int(epochs_ran),
        "train_pool_pos_neg": [tr_pos_c, tr_neg_c], "internal_val_pos_neg": [va_pos_c, va_neg_c],
        "test_unseen_windows": int(len(test_idx)), "test_pos_label_windows": pos_c, "test_neg_label_windows": neg_c,
        "test_oof_auc_clean": auc_clean if math.isfinite(auc_clean) else None,
        "train_test_sample_overlap_windows": 0, "train_target_guard_overlap_count": 0,
        "train_sph_ictal_overlap_count": 0,
        "heldout_zone": heldout_zone, "target_guard_iv": target_guard_iv,
        "test_ic_blocks": test_blocks,
        "n_padded_cache_files_patient": int(sum(1 for f in meta["files"] if f.get("padded_channels"))),
        "n_skipped_files_meta": int(meta.get("n_skipped_files", 0)),
        "label_config": label_config, "step_sec": float(args.stride_sec), "win_sec": float(args.win_sec),
        "fold_seed": fold_seed, "train_config": train_config, "model_profile": run_macs,
        "train_and_eval_seconds": time.time() - t0, "history": history,
        "npz": str(npz_path), "checkpoint": str(ckpt_path) if args.save_checkpoints else None,
    }
    atomic_write_json(json_path, fj)
    print(f"[fold done] {patient} k={k}/{len(seizures)} pos/neg={pos_c}/{neg_c} "
          f"train_pos/neg={len(pos_rows_wp)}/{len(neg_rows_w)} es={use_es} epochs={epochs_ran} "
          f"AUC_eval={auc_clean:.4f} sec={fj['train_and_eval_seconds']:.1f}", flush=True)
    return fj


def run_train(args):
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "folds").mkdir(parents=True, exist_ok=True)
    (out_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_root)
    requested = [x.strip() for x in args.patients.split(",") if x.strip()] if args.patients else list(REPNET_PATIENTS)
    shard_patients = [p for i, p in enumerate(requested) if i % args.num_shards == args.shard]
    total_scope_folds, shard_scope_folds = 0, 0
    metas = {}
    for i, p in enumerate(requested):
        pm = load_clean_cache_meta(cache_root / p)
        metas[p] = pm
        nf = len(pm["evaluable_seizures_abs"]) if args.max_folds <= 0 else min(args.max_folds, len(pm["evaluable_seizures_abs"]))
        total_scope_folds += nf
        if i % args.num_shards == args.shard:
            shard_scope_folds += nf
    print(f"[scope] requested_patients={len(requested)} shard={args.shard}/{args.num_shards} "
          f"shard_patients={len(shard_patients)} total_scope_folds={total_scope_folds} shard_scope_folds={shard_scope_folds}", flush=True)
    print(f"[scope] shard patient list: {','.join(shard_patients)}", flush=True)
    print(f"[scope] scope note: all evaluable folds of each selected patient run unless --max-folds>0 (smoke/pilot only).", flush=True)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    widths = tuple(int(x) for x in str(args.widths).split(","))
    ref_model = RepNetFixed(widths=widths, dropout=args.dropout).to(device)
    set_seed(args.seed)
    prof_eval = model_profile(ref_model, args.win_sec, len(next(iter(metas.values()))["channels"]), device)
    ref_model.fuse()
    prof_fused = model_profile(ref_model, args.win_sec, len(next(iter(metas.values()))["channels"]), device)
    del ref_model
    gc.collect()
    run_macs = {"unfused": prof_eval, "fused": prof_fused,
                "paper_table_vi_mmcd_params_m": 0.163, "paper_table_vi_mmcd_madds_g": 0.030,
                "paper_table_vii_train_params_m": 0.164, "paper_table_vii_train_madds_g": 0.034}
    print(f"[model profile] {run_macs}", flush=True)

    train_config = _train_config_dict(args)
    atomic_write_json(out_dir / f"run_config_shard{args.shard}.json", {
        "cache_root": str(cache_root), "train_config": train_config, "model_profile": run_macs})

    for local_i, pname in enumerate(shard_patients):
        pos_in_requested = requested.index(pname)
        meta = metas[pname]
        w = build_rep_grid(meta, args.win_sec, args.stride_sec, args.session_gap_sec)
        wp = build_preictal_candidate_rows(meta, [(float(s) - args.sph_sec - args.sop_sec, float(s) - args.sph_sec)
                                                 for s, _ in meta["evaluable_seizures_abs"]],
                                           args.win_sec, args.pos_stride_sec, args.session_gap_sec)
        split_info = patient_common_split(meta, w, args, pos_in_requested)
        ks = list(range(len(meta["evaluable_seizures_abs"])))
        if args.max_folds > 0:
            ks = ks[:int(args.max_folds)]
        print(f"[patient] {pname} ({local_i+1}/{len(shard_patients)} of shard) evaluable_folds_total={len(meta['evaluable_seizures_abs'])} "
              f"running_folds={len(ks)} test_ic_blocks={len(split_info['test_blocks'])} clean_inter_hours_total={interval_hours(split_info['clean_inter_rec']):.2f} "
              f"padded_files={sum(1 for f in meta['files'] if f.get('padded_channels'))}", flush=True)
        for k in ks:
            train_one_fold(args, meta, w, wp, split_info, k, pos_in_requested, device, out_dir, run_macs, train_config)
        del w, wp
        gc.collect()
    if args.mode == "run" and args.num_shards == 1:
        run_postprocess(args)
    else:
        print("[train done] 本 shard 完成；所有 shard 完成后单独运行 --mode postprocess（不要合并部分 fold 当全量）。", flush=True)


# ---------------- Postprocessing, MMCD/MCD comparisons and bundles ----------------

def _stream_from_npz(npz_path):
    with np.load(npz_path) as z:
        times = z["times"].astype(np.float64)
        t_start = z["t_start"].astype(np.float64)
        seg_raw = z["seg_id"].astype(np.int64)
        step = float(z["step_sec"])
        return {
            "times": times, "t_start": t_start, "step": step, "win": float(z["win_sec"]),
            "seg": contiguous_segment_ids(times, seg_raw, expected_dt=step),
            "pred_eval": z["pred_eval"].astype(np.float64),
            "pred_mc1": z["pred_mc1"].astype(np.float64),
            "pred_mcd": z["pred_mcd"].astype(np.float64),
            "pred_label": z["pred_label"].astype(np.int8),
            "onset": float(z["onset"]), "end": float(z["end"]),
        }


def _eval_at_threshold(st, probs, thr, args, domain_iv, target_iv):
    ev = kofn_alert_events(st["times"], probs, args.k, args.n, thr,
                           refractory=args.refractory, seg_ids=st["seg"],
                           expected_dt=st["step"], merge_inactive_windows=args.merge_inactive_windows)
    return eval_prediction_events(ev, domain_iv, target_iv, false_excluded_intervals=target_iv), ev


def _write_random_bundle(out_dir, tag, segments_raw):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_segs, ptr, arrs = [], [0], []
    for s in segments_raw:
        a = np.asarray(s["alerts_rel"], dtype=np.float64)
        arrs.append(a)
        ptr.append(ptr[-1] + len(a))
        meta_segs.append({k: s[k] for k in ("patient", "fold_key", "task_type", "L",
                                           "target_intervals_rel", "target_onsets_rel", "fa_intervals_rel")})
    all_a = np.concatenate(arrs) if arrs else np.empty(0, dtype=np.float64)
    atomic_save_npz(out_dir / f"{tag}.npz", alert_t_rel=all_a, seg_ptr=np.asarray(ptr, dtype=np.int64))
    atomic_write_json(out_dir / f"{tag}.json", {"tag": tag, "segments": meta_segs})


def _build_circle_geom(st, tgt_iv, fa_iv):
    """One circle segment per connected test-stream block; at most ONE target-bearing segment per fold.

    Circles follow connected spans of recorded test windows. Non-target SIH/SPH/ictal portions
    of a circle are neutral (neither target nor false interval), matching main metric exclusions.
    """
    stream_iv = merge_touching(list(zip(st["t_start"].tolist(), st["times"].tolist())))
    best_idx, best_ov = None, 0.0
    overlaps = []
    for i, (A, B) in enumerate(stream_iv):
        ov = sum(max(0.0, min(B, tb) - max(A, ta)) for ta, tb in tgt_iv)
        overlaps.append(ov)
        if ov > best_ov + 1e-9:
            best_ov, best_idx = ov, i
    geom = []
    for i, (A, B) in enumerate(stream_iv):
        L = float(B - A)
        if L < 1.0:
            continue
        ta_r, tb_r, to_r = [], [], []
        if i == best_idx:
            for ta, tb in tgt_iv:
                if tb <= A or ta >= B:
                    continue
                lo, hi = max(ta, A), min(tb, B)
                if hi > lo + 1e-6:
                    ta_r.append(lo - A)
                    tb_r.append(hi - A)
                    to_r.append(st["onset"] - A)
        fa_r = []
        for fa0, fb0 in fa_iv:
            if fb0 <= A or fa0 >= B:
                continue
            lo, hi = max(A, fa0), min(B, fb0)
            if hi > lo:
                fa_r.append((lo - A, hi - A))
        geom.append((A, L, ta_r, tb_r, to_r, fa_r))
    return geom


def run_postprocess(args):
    out_dir = Path(args.out)
    fold_jsons = sorted((out_dir / "folds").glob("*.json"))
    if not fold_jsons:
        raise SystemExit(f"no fold JSONs in {out_dir / 'folds'}")
    folds = [json.loads(p.read_text(encoding="utf-8")) for p in fold_jsons]

    cfg_files = sorted(out_dir.glob("run_config_shard*.json"))
    if cfg_files:
        cfgs = [json.loads(p.read_text(encoding="utf-8")) for p in cfg_files]
        base_tc = cfgs[0]["train_config"]
        for c in cfgs[1:]:
            if c["train_config"] != base_tc:
                raise SystemExit("run_config_shard*.json train_config 不一致；禁止聚合不同训练配置。")
        cache_root = Path(cfgs[0]["cache_root"])
        model_prof_ref = cfgs[0]["model_profile"]
    else:
        cache_root = Path(args.cache_root)
        model_prof_ref = folds[0].get("model_profile", {})

    by_pat = {}
    label_cfg_ref = None
    step_ref = None
    for f in folds:
        by_pat.setdefault(f["patient"], {})[int(f["heldout"])] = f
        lc = f.get("label_config")
        if label_cfg_ref is None:
            label_cfg_ref = lc
            step_ref = float(f["step_sec"])
        elif lc != label_cfg_ref or float(f["step_sec"]) != step_ref:
            raise SystemExit("fold label_config / step_sec 不一致；请换全新 --out 目录训练。")
    assert label_cfg_ref is not None

    requested = [x.strip() for x in args.patients.split(",") if x.strip()] if args.patients else sorted(by_pat.keys())
    if not args.allow_partial:
        for p in requested:
            if p not in by_pat:
                raise SystemExit(f"缺少病人 {p} 的 fold 结果；拒绝把部分病人当全量。若仅为 pilot 请显式加 --allow-partial。")
    else:
        requested = [p for p in requested if p in by_pat]

    streams, meta_by_pat = {}, {}
    for p in requested:
        meta_by_pat[p] = load_clean_cache_meta(cache_root / p)
        by_pat[p] = dict(sorted(by_pat[p].items()))
        ks = sorted(by_pat[p].keys())
        if not args.allow_partial:
            exp_n = len(meta_by_pat[p]["evaluable_seizures_abs"])
            if ks != list(range(exp_n)):
                raise SystemExit(f"{p} 已完成 fold 索引 {ks} != 预期 0..{exp_n-1}；拒绝部分 fold 冒充全量。")
        for k in ks:
            fj = by_pat[p][k]
            streams[(p, k)] = _stream_from_npz(fj["npz"])

    mmcd_modes = {
        "base_eval": lambda st: st["pred_eval"],
        f"mcd_t{int(args.mcd_t)}": lambda st: st["pred_mcd"],
        "mmcd_causal_mc": lambda st: apply_mmcd(st["pred_mc1"], st["seg"], D=args.mmcd_d, causal=True),
        "mmcd_paper_mc": lambda st: apply_mmcd(st["pred_mc1"], st["seg"], D=args.mmcd_d, causal=False),
        "mmcd_causal_eval": lambda st: apply_mmcd(st["pred_eval"], st["seg"], D=args.mmcd_d, causal=True),
        "mmcd_paper_eval": lambda st: apply_mmcd(st["pred_eval"], st["seg"], D=args.mmcd_d, causal=False),
    }
    probs_mm = {mname: {key: fn(st) for key, st in streams.items()} for mname, fn in mmcd_modes.items()}
    fold_auc_mode = {}
    for mname in mmcd_modes:
        for key, st in streams.items():
            yl = st["pred_label"]
            m = (yl == 0) | (yl == 1)
            has_both = int((yl == 1).sum()) > 0 and int((yl == 0).sum()) > 0
            fold_auc_mode[(mname, key)] = binary_auc(yl[m], probs_mm[mname][key][m]) if has_both else float("nan")

    dom_by, tgt_by, fa_by, circle_geom_by = {}, {}, {}, {}
    ref_ts_causal = {}
    if args.sop_mode == "oof_apt":
        for key, st in streams.items():
            ev = kofn_alert_events(st["times"], probs_mm["mmcd_causal_mc"][key], args.k, args.n,
                                   args.sop_ref_threshold, refractory=args.refractory,
                                   seg_ids=st["seg"], expected_dt=st["step"])
            ref_ts_causal[key] = [e["t"] for e in ev]

    sph_c = float(label_cfg_ref["sph_sec"])
    sih_c = float(label_cfg_ref["sih_sec"])
    for (p, k), st in streams.items():
        s_k = st["onset"]
        if args.sop_mode == "oof_apt":
            leads = []
            for (p2, k2), st2 in streams.items():
                if p2 != p or k2 == k:
                    continue
                cand = [t for t in ref_ts_causal[(p2, k2)]
                        if (st2["onset"] - args.sop_max_sec) <= t < (st2["onset"] - sph_c)]
                if cand:
                    leads.append((st2["onset"] - sph_c) - min(cand))
            apt = _finite_mean(leads)
            apt_use = min(float(args.sop_max_sec), max(0.0, apt)) if math.isfinite(apt) else float(args.fallback_sop_sec)
            t_iv = [(s_k - sph_c - apt_use, s_k - sph_c)]
        else:
            t_iv = [(s_k - float(label_cfg_ref["sop_sec"]), s_k - sph_c)]
        stream_iv = merge_touching(list(zip(st["t_start"].tolist(), st["times"].tolist())))
        all_sih = merge_touching([(float(s) - sih_c, float(e) + sih_c) for s, e in meta_by_pat[p]["all_global_seizures_abs"]])
        fa_iv = subtract_intervals(stream_iv, all_sih)
        d_iv = merge_touching(intersect_intervals(stream_iv, t_iv) + fa_iv)
        dom_by[(p, k)], tgt_by[(p, k)], fa_by[(p, k)] = d_iv, t_iv, fa_iv
        circle_geom_by[(p, k)] = _build_circle_geom(st, t_iv, fa_iv)

    grid = [float(x) for x in str(args.threshold_grid).split(",") if x.strip()]
    t_modes = ["fixed"] + (["calibrate_oof"] if args.include_oof_calibrated else [])
    systems = {}
    calib_table = {}
    fold_metric_rows = []
    bundle_dir = out_dir / "random_bundles"
    bundle_tags_for_random = []

    for tmode in t_modes:
        systems[tmode] = {}
        for mname in mmcd_modes:
            thr_fold, calib_info = {}, {}
            if tmode == "fixed":
                for key in streams:
                    thr_fold[key] = float(args.threshold)
            else:
                # Precompute each fold's own metrics at each grid threshold once; LOO sums via total-minus-self.
                pre = {}
                for key, st in streams.items():
                    mname_p = probs_mm[mname][key]
                    pre[key] = {}
                    for th in grid:
                        r, _ = _eval_at_threshold(st, mname_p, th, args, dom_by[key], tgt_by[key])
                        pre[key][th] = (int(r["n_hits"]), int(r["false_events"]), float(r["false_hours"]), int(r["n_targets"]))
                for key, st in streams.items():
                    p, k = key
                    other_keys = [(p2, k2) for (p2, k2) in streams if p2 == p and k2 != k]
                    if not other_keys:
                        thr_fold[key] = float(args.threshold)
                        calib_info[key] = {"fallback_no_other_folds": True, "chosen": float(args.threshold)}
                        continue
                    rows_c = []
                    for th in grid:
                        vals = [pre[ok][th] for ok in other_keys]
                        h_s = sum(v[0] for v in vals)
                        fa_s = sum(v[1] for v in vals)
                        fh_s = sum(v[2] for v in vals)
                        nt_s = sum(v[3] for v in vals)
                        sn_o = h_s / nt_s if nt_s else 0.0
                        far_o = fa_s / fh_s if fh_s > 0 else (0.0 if fa_s == 0 else float("inf"))
                        rows_c.append({"threshold": th, "other_fold_sn": sn_o, "other_fold_far_pooled": far_o})
                    ok_rows = [r for r in rows_c if r["other_fold_far_pooled"] <= float(args.calib_target_far)]
                    pool_r = ok_rows if ok_rows else rows_c
                    chosen = max(pool_r, key=lambda r: (r["other_fold_sn"], -r["other_fold_far_pooled"], -abs(r["threshold"] - float(args.threshold))))
                    thr_fold[key] = float(chosen["threshold"])
                    calib_info[key] = {"target_met": bool(ok_rows), "chosen": float(chosen["threshold"]), "candidates": rows_c}

            pat_rows = {}
            all_fold_sn, all_fold_fpr, all_fold_auc, all_leads = [], [], [], []
            tot_hits = tot_nt = tot_fa = 0
            tot_fh = 0.0
            bundle_segs = []
            for p in requested:
                p_ks = sorted(by_pat[p].keys())
                p_hits = p_fa = 0
                p_fh = 0.0
                p_leads = []
                p_fold_fpr = []
                p_auc = []
                p_sph_al = p_ict_al = 0
                for k in p_ks:
                    key = (p, k)
                    st = streams[key]
                    r, ev = _eval_at_threshold(st, probs_mm[mname][key], thr_fold[key], args, dom_by[key], tgt_by[key])
                    ts_al = np.array([e["t"] for e in ev], dtype=np.float64)
                    sph_iv = [(st["onset"] - float(label_cfg_ref["sph_sec"]), st["onset"])]
                    ict_iv = [(st["onset"], st["end"])]
                    n_sph_al = int(time_in_iv_scalar(ts_al, sph_iv).sum()) if len(ts_al) else 0
                    n_ict_al = int(time_in_iv_scalar(ts_al, ict_iv).sum()) if len(ts_al) else 0
                    leads = [float(x) for x in r["leads_from_window_end_sec"] if math.isfinite(float(x))]
                    fold_lead = _finite_mean(leads)
                    p_hits += int(r["n_hits"])
                    p_fa += int(r["false_events"])
                    p_fh += float(r["false_hours"])
                    p_leads.extend(leads)
                    if r["false_hours"] > 0:
                        p_fold_fpr.append(float(r["false_events"]) / float(r["false_hours"]))
                    auc_mode_k = fold_auc_mode[(mname, key)]
                    if math.isfinite(auc_mode_k):
                        p_auc.append(auc_mode_k)
                    p_sph_al += n_sph_al
                    p_ict_al += n_ict_al
                    all_fold_sn.append(1.0 if r["n_hits"] > 0 else 0.0)
                    if r["false_hours"] > 0:
                        all_fold_fpr.append(float(r["false_events"]) / float(r["false_hours"]))
                    if math.isfinite(auc_mode_k):
                        all_fold_auc.append(auc_mode_k)
                    if math.isfinite(fold_lead):
                        all_leads.append(fold_lead)
                    tot_hits += int(r["n_hits"])
                    tot_nt += int(r["n_targets"])
                    tot_fa += int(r["false_events"])
                    tot_fh += float(r["false_hours"])
                    fold_metric_rows.append({
                        "tmode": tmode, "mmcd_mode": mname, "patient": p, "fold": k,
                        "hit": int(r["n_hits"]), "fa_clean_interictal": int(r["false_events"]),
                        "false_hours_clean_interictal": float(r["false_hours"]),
                        "threshold": float(thr_fold[key]), "alerts_in_sph_ignored": n_sph_al,
                        "alerts_in_ictal_ignored": n_ict_al, "lead_from_sph_boundary_sec": fold_lead,
                        "auc_window_clean": auc_mode_k if math.isfinite(auc_mode_k) else None,
                    })

                    alerts_arr = np.asarray(ts_al, dtype=np.float64)
                    for si_c, (A, L, ta_r, tb_r, to_r, fa_r) in enumerate(circle_geom_by[key]):
                        B = A + L
                        sel = (alerts_arr >= A - 1e-6) & (alerts_arr <= B + 1e-6)
                        bundle_segs.append({
                            "patient": p, "fold_key": f"k{k:03d}_c{si_c}", "task_type": "prediction", "L": L,
                            "alerts_rel": (alerts_arr[sel] - A).tolist(),
                            "target_intervals_rel": list(zip(ta_r, tb_r)),
                            "target_onsets_rel": to_r, "fa_intervals_rel": fa_r,
                        })
                p_fpr = p_fa / p_fh if p_fh > 0 else float("nan")
                ref = REPNET_PAPER_TABLE_IV.get(p)
                pat_rows[p] = {
                    "patient": p, "n_folds": len(p_ks), "hits": int(p_hits),
                    "sn_patient": (p_hits / len(p_ks)) if p_ks else float("nan"),
                    "fpr_patient_pooled_per_h": p_fpr,
                    "fa_events": int(p_fa), "false_hours": float(p_fh),
                    "auc_window_oof_patient_macro": _finite_mean(p_auc),
                    "folds_with_valid_auc": len(p_auc),
                    "mean_lead_pre_sph_sec": _finite_mean(p_leads),
                    "alerts_in_sph_ignored": int(p_sph_al), "alerts_in_ictal_ignored": int(p_ict_al),
                    "paper_table_iv_ref": ({"N": ref[0], "interictal_hours": ref[1], "sn_pct": ref[2], "fpr_per_h": ref[3], "auc": ref[4]} if ref else None),
                    "fold_count_minus_paper_N": (len(p_ks) - ref[0]) if ref else None,
                }

            pat_list = list(pat_rows.values())
            fprs_pat = [r["fpr_patient_pooled_per_h"] for r in pat_list if math.isfinite(r["fpr_patient_pooled_per_h"])]
            summary_m = {
                "patients": len(pat_list), "folds": int(tot_nt), "hits": int(tot_hits),
                "false_events_clean_interictal": int(tot_fa), "false_hours_clean_interictal": float(tot_fh),
                "sn_fold_micro": (tot_hits / tot_nt) if tot_nt else float("nan"),
                "sn_patient_macro": _finite_mean([r["sn_patient"] for r in pat_list]),
                "fpr_pooled_per_h": (tot_fa / tot_fh) if tot_fh > 0 else float("nan"),
                "fpr_patient_macro_per_h": _finite_mean(fprs_pat),
                "fpr_fold_mean_per_h": _finite_mean(all_fold_fpr),
                "auc_window_oof_fold_macro": _finite_mean(all_fold_auc),
                "folds_with_valid_auc": len(all_fold_auc),
                "mean_lead_pre_sph_sec_over_predicted": _finite_mean(all_leads),
                "k_of_n": [int(args.k), int(args.n)], "k_seconds": float(args.k * step_ref),
                "n_seconds": float(args.n * step_ref), "refractory_sec": float(args.refractory),
                "mean_chosen_threshold": _finite_mean(list(thr_fold.values())),
                "per_patient": pat_rows,
            }
            systems[tmode][mname] = summary_m
            calib_table[f"{tmode}__{mname}"] = {f"{p}_k{k:03d}": v for (p, k), v in calib_info.items()}

            # Export compact random-baseline bundles for the 4 core modes (one consistent file per mode+tmode).
            if mname in ("base_eval", f"mcd_t{int(args.mcd_t)}", "mmcd_causal_mc", "mmcd_paper_mc") and bundle_segs:
                btag = f"repnet_r1_{tmode}_{mname}"
                _write_random_bundle(bundle_dir, btag, bundle_segs)
                bundle_tags_for_random.append(btag)

    out_summary = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "patients_requested": requested, "patient_count": len(requested),
        "total_folds": int(sum(len(by_pat[p]) for p in requested)),
        "allow_partial": bool(args.allow_partial),
        "cache_root": str(cache_root),
        "label_config": label_cfg_ref, "step_sec": step_ref, "win_sec": float(folds[0]["win_sec"]),
        "k_of_n": [int(args.k), int(args.n)], "k_seconds": float(args.k * step_ref), "n_seconds": float(args.n * step_ref),
        "refractory_sec": float(args.refractory), "mmcd_D": int(args.mmcd_d), "sop_mode": args.sop_mode,
        "model_profile": model_prof_ref,
        "paper_table_iv_reported_average": {"N_sum": 87, "interictal_hours_sum": 337.2, "sn_micro": 81 / 87.0, "sn_macro_of_printed": 0.92394,
                                            "fpr_avg_printed": 0.033, "auc_avg_printed": 0.950},
        "paper_table_iv_recomputed_from_18_rows": {"fpr_pooled_from_printed_rows": 9.0 / 337.2, "fpr_macro_of_printed": 0.03861,
                                                   "auc_macro_of_printed": 0.95206},
        "convention_notes": {
            "fold_definition": "R1: global cross-file <15min merge on public chb01-chb23 annotations for the 18 paper patient IDs; all evaluable merged events included, no cherry-picking.",
            "isolation": "4h SIH defines interictal negatives only. Training preictal positives come from other seizures' preictal outside heldout target guard and SPH/ictal. Fixed clean-interictal time blocks (with window-length guard band on training negatives) form the common test interictal domain per patient. Training-vs-test raw sample overlap is asserted == 0 on every fold. Early stopping uses overlap-purged stratified blocks from training candidates only.",
            "sn": "sn_fold_micro = total predicted heldout seizures / total folds (paper Table IV 93.1% = 81/87 micro). sn_patient_macro = unweighted mean of patient Sn.",
            "fpr": "Clean interictal false domain = recorded test-stream intervals outside every seizure's [s-4h, e+4h] SIH zone. SPH and ictal alerts are excluded from both hit target and FA domain and counted separately as informational columns.",
            "mmcd": "mmcd_causal_* aggregates current and past D-1 windows (strictly causal); mmcd_paper_* reproduces paper Eq.(4)-(6) non-overlapping block averaging (non-causal look-ahead within block, reported as paper-native reference). _mc uses single-pass stochastic dropout (BN frozen); _eval uses deterministic eval-mode probabilities.",
            "auc": "Window AUC is OOF clean test window AUC averaged over folds with both classes defined (folds with zero recorded labeled positives have AUC undefined and are counted in folds_with_valid_auc).",
            "random_bundles": f"Random-baseline bundles saved in {bundle_dir}; run fix_random_baseline_20261229.py --input-dir <this>/random_bundles.",
        },
        "systems": systems,
        "excluding_chb08_sensitivity": _excl_patient_systems(systems, exclude_pid="chb08"),
    }

    atomic_write_json(out_dir / "summary.json", out_summary)
    atomic_write_json(out_dir / "threshold_calibration_oof.json", calib_table)
    # CSV tables
    rep_csv = []
    for tmode in t_modes:
        for mname, sm in systems[tmode].items():
            for p, pr in sm["per_patient"].items():
                rep_csv.append({
                    "tmode": tmode, "mmcd_mode": mname, "patient": p, "n_folds_run": pr["n_folds"],
                    "paper_N": (pr["paper_table_iv_ref"]["N"] if pr["paper_table_iv_ref"] else None),
                    "fold_count_minus_paper_N": pr["fold_count_minus_paper_N"],
                    "hits": pr["hits"], "sn_patient": pr["sn_patient"], "fpr_patient_per_h": pr["fpr_patient_pooled_per_h"],
                    "false_hours": pr["false_hours"], "auc_window_macro": pr["auc_window_oof_patient_macro"],
                    "mean_lead_pre_sph_sec": pr["mean_lead_pre_sph_sec"],
                })
    write_csv(out_dir / "per_patient_summary.csv",
              list(rep_csv[0].keys()) if rep_csv else ["patient"], rep_csv)
    fm_fields = list(fold_metric_rows[0].keys()) if fold_metric_rows else ["patient"]
    write_csv(out_dir / "per_fold_metrics.csv", fm_fields, fold_metric_rows)

    md = ["# RepNet 干净患者内 LOSO + MMCD 汇总（R1 规则）", ""]
    md.append(f"- 病人数={len(requested)}，总 fold 数={out_summary['total_folds']}（allow_partial={bool(args.allow_partial)}）")
    md.append(f"- SOP={label_cfg_ref['sop_sec']}s，SPH={label_cfg_ref['sph_sec']}s，SIH排除={label_cfg_ref['sih_sec']}s；"
              f"k/n={args.k}/{args.n}（对应 {args.k*step_ref:.0f}s / {args.n*step_ref:.0f}s），refractory={args.refractory}s，MMCD D={args.mmcd_d}，SOP模式={args.sop_mode}")
    md.append(f"- 参数量/MACs 实测（未融合/融合）：{model_prof_ref}")
    md.append("- 口径：Sn_micro 为总命中/总折；Sn_macro 为病人宏平均；FPR_pooled 为所有折干净发作间期测试域 FA 总和 / 小时总和；"
              "FPR_macro 为各病人 FPR 的均值；FA 域严格排除全部 4h SIH、SPH 与 ictal。")
    md.append("")
    for tmode in t_modes:
        md.append(f"## 阈值模式 {tmode}")
        md.append("")
        md.append("| MMCD/基线模式 | Sn_micro | Sn_patient_macro | FPR_pooled(/h) | FPR_patient_macro(/h) | AUC_fold_macro | 有效AUC折数 | 平均提前(SPH前,s) |")
        md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for mname, sm in systems[tmode].items():
            md.append(f"| {mname} | {_pct(sm['sn_fold_micro'])} | {_pct(sm['sn_patient_macro'])} | {_f3(sm['fpr_pooled_per_h'])} | "
                      f"{_f3(sm['fpr_patient_macro_per_h'])} | {_f3(sm['auc_window_oof_fold_macro'])} | "
                      f"{sm['folds_with_valid_auc']}/{sm['folds']} | {_f1(sm['mean_lead_pre_sph_sec_over_predicted'])} |")
        md.append("")
    md.append("## 逐病人 fold 数与论文 Table IV 对照（fixed 阈值，主模式 mmcd_causal_mc）")
    md.append("")
    md.append("| 病人 | 本次fold数 | 论文N | 差值 | 本次命中 | Sn_patient | FPR_patient(/h) | AUC_window | 论文Sn% | 论文FPR(/h) | 论文AUC |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    prim = systems.get("fixed", {}).get("mmcd_causal_mc", {}).get("per_patient", {})
    for p in requested:
        pr = prim.get(p)
        if not pr:
            continue
        rf = pr["paper_table_iv_ref"] or {}
        md.append(f"| {p} | {pr['n_folds']} | {rf.get('N','-')} | {pr['fold_count_minus_paper_N']} | {pr['hits']} | "
                  f"{_pct(pr['sn_patient'])} | {_f3(pr['fpr_patient_pooled_per_h'])} | {_f3(pr['auc_window_oof_patient_macro'])} | "
                  f"{rf.get('sn_pct','-')} | {rf.get('fpr_per_h','-')} | {rf.get('auc','-')} |")
    md.append("")
    md.append("说明：R1 在 chb01–chb23 公开 summary 原始标注上按全局跨文件 <15 min 规则统一合并，绝不人为挑删发作凑 87；"
              "与论文 Table IV 的 N 差异及跨文件合并效应已逐人列明。")
    md.append("论文 Table IV 表底 FPR=0.033 与 18 行反推（约 9 次误报/337.2h=0.0267/h）不一致、AUC 表底 0.950 与 18 行均值 0.95206 不一致，"
              "比较时只作论文报告值并列参考，不强行等同。")
    atomic_write_text(out_dir / "summary.md", "\n".join(md) + "\n")

    zip_files = [out_dir / "summary.json", out_dir / "summary.md", out_dir / "per_patient_summary.csv",
                 out_dir / "per_fold_metrics.csv", out_dir / "threshold_calibration_oof.json"]
    for btag in bundle_tags_for_random:
        zip_files.extend([bundle_dir / f"{btag}.json", bundle_dir / f"{btag}.npz"])
    zip_path = out_dir / "repnet_loso_summary_review.zip"
    make_zip(zip_path, [p for p in zip_files if Path(p).exists()])
    publish_review(zip_path)

    print("\n================ REP NET LOSO SUMMARY ================")
    for tmode in t_modes:
        print(f"[{tmode}]")
        for mname, sm in systems[tmode].items():
            brief = {k: sm[k] for k in ("sn_fold_micro", "sn_patient_macro", "fpr_pooled_per_h",
                                        "fpr_patient_macro_per_h", "auc_window_oof_fold_macro", "folds")}
            print(f"  {mname}: {brief}")
    print(f"Saved RepNet LOSO review zip: {zip_path}", flush=True)


def _excl_patient_systems(systems, exclude_pid="chb08"):
    out = {}
    for tmode, md in systems.items():
        out[tmode] = {}
        for mname, sm in md.items():
            prs = [pr for p, pr in sm["per_patient"].items() if p != exclude_pid]
            nh = sum(int(pr["hits"]) for pr in prs)
            nf = sum(int(pr["n_folds"]) for pr in prs)
            fa = sum(int(pr["fa_events"]) for pr in prs)
            fh = sum(float(pr["false_hours"]) for pr in prs)
            out[tmode][mname] = {
                "patients": len(prs), "folds": nf, "hits": nh,
                "sn_fold_micro": (nh / nf) if nf else float("nan"),
                "sn_patient_macro": _finite_mean([pr["sn_patient"] for pr in prs]),
                "false_events": fa, "false_hours": fh,
                "fpr_pooled_per_h": (fa / fh) if fh > 0 else float("nan"),
                "fpr_patient_macro_per_h": _finite_mean([pr["fpr_patient_pooled_per_h"] for pr in prs]),
                "auc_window_oof_patient_macro": _finite_mean([pr["auc_window_oof_patient_macro"] for pr in prs]),
            }
    return out


def _pct(v):
    return f"{100.0 * v:.2f}%" if v is not None and math.isfinite(float(v)) else "nan"


def _f3(v):
    return f"{v:.4f}" if v is not None and math.isfinite(float(v)) else "nan"


def _f1(v):
    return f"{v:.1f}" if v is not None and math.isfinite(float(v)) else "nan"


# ---------------- Deployment single-EDF inference ----------------

def run_infer_edf(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    ckpt = safe_torch_load(args.checkpoint, map_location=device)
    if ckpt.get("model_kind") != "repnet_fixed_clean_v1":
        raise SystemExit(f"unexpected checkpoint model_kind: {ckpt.get('model_kind')}")
    widths = tuple(int(x) for x in ckpt["widths"])
    model = RepNetFixed(widths=widths, dropout=float(ckpt["dropout"])).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    filter_str = ckpt.get("filter", "none")
    filter_bool = filter_str not in ("", "none", None)
    data_uv, fs, missing = read_edf_uv_with_policy(
        args.edf, ckpt["channels"], filter_bool=filter_bool,
        filter_phase=ckpt.get("filter_phase", "none") if filter_bool else "none",
        missing_policy=ckpt.get("missing_policy", "zero_fill"),
        max_missing_frac=float(ckpt.get("max_missing_frac", 0.25)))
    win_sec = float(ckpt["win_sec"])
    stride_sec = float(ckpt["stride_sec"])
    t_eval, p_eval, mmcd_c_eval = predict_repnet_uv(model, data_uv, fs, win_sec, stride_sec,
                                                    args.eval_batch, device, ckpt.get("window_norm", False))
    fused = fuse_model_clean_copy(model)
    t_f, p_f, mmcd_f = predict_repnet_uv(fused, data_uv, fs, win_sec, stride_sec,
                                        args.eval_batch, device, ckpt.get("window_norm", False))
    p_mm = mmcd_c_eval if args.infer_postprocess == "mmcd_causal_eval" else p_eval
    ev = kofn_alert_events(t_eval, p_mm, args.k, args.n, args.threshold,
                           refractory=args.refractory, expected_dt=stride_sec)
    max_diff = float(np.max(np.abs(p_eval - p_f))) if len(p_eval) else 0.0
    out = {
        "checkpoint": str(args.checkpoint), "edf": str(args.edf), "patient": ckpt.get("patient"),
        "windows": int(len(t_eval)), "duration_sec_of_edf": float(data_uv.shape[1] / fs),
        "win_sec": win_sec, "stride_sec": stride_sec, "filter": filter_str,
        "missing_channels_zero_filled": missing, "window_norm": bool(ckpt.get("window_norm", False)),
        "k_of_n": [int(args.k), int(args.n)], "refractory_sec": float(args.refractory),
        "infer_postprocess": args.infer_postprocess, "threshold": float(args.threshold),
        "alert_count": int(len(ev)), "alerts_sec_from_edf_start": [float(e["t"]) for e in ev],
        "prob_eval_max": float(p_eval.max()) if len(p_eval) else None,
        "fused_vs_unfused_prob_max_abs_diff": max_diff,
        "params_unfused": int(count_parameters(model)), "params_fused": int(count_parameters(fused)),
        "note": "Single-EDF deterministic inference; fused-vs-unfused max prob diff verifies structural reparameterization on real EDF.",
    }
    out_json = Path(args.out_json) if args.out_json else (Path(args.checkpoint).parent / "infer_out.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_json, out)
    print(f"[infer-edf] windows={out['windows']} alerts={out['alert_count']} missing={missing} "
          f"fuse_max_prob_diff={max_diff:.3e} out={out_json}", flush=True)


# ---------------- Fast in-process self-test ----------------

def _write_synth_clean_cache(root, pname, n_files=4, file_dur_sec=1200.0, seiz_specs=((250.0, 290.0), (610.0, 650.0), (960.0, 1010.0)),
                             seed=0, session_gap=1.0):
    rng = np.random.default_rng(seed)
    pdir = Path(root) / pname
    pdir.mkdir(parents=True, exist_ok=True)
    n_samp = int(round(file_dur_sec * FS))
    abs_starts = []
    cur = 1_700_000_000.0 + seed * 10_000.0
    files = []
    for fi in range(n_files):
        abs0 = cur if fi == 0 else abs_starts[-1] + file_dur_sec + session_gap
        abs_starts.append(abs0)
        arr = rng.normal(0.0, 15.0, size=(len(REPNET_CHANNELS), n_samp)).astype(np.float32)
        npy_name = f"{pname}_{fi:03d}.npy"
        np.save(pdir / npy_name, arr.astype(np.float16))
        files.append({
            "file": f"{pname}_{fi:02d}.edf", "npy_name": npy_name, "abs_start": float(abs0),
            "duration": float(file_dur_sec), "n_samples": int(n_samp), "padded_channels": [],
            "status": "ok", "sfreq": float(FS),
        })
    seiz_abs = [(abs_starts[0] + s, abs_starts[0] + e) for s, e in seiz_specs]
    meta = {
        "format_version": "fix_20261229_float16_uv_v1", "paper": "repnet", "patient": pname, "fs": FS,
        "channels": list(REPNET_CHANNELS), "unit": "uV", "scale": 1.0, "storage_dtype": "float16",
        "filter": "none", "filter_phase": "none", "missing_policy": "zero_fill",
        "merge_rule": {"scope": "global_cross_file_absolute_epoch", "gap_min": 15.0},
        "global_merged_all_scanned_files_count": len(seiz_abs), "evaluable_merged_seizures_count": len(seiz_abs),
        "all_global_seizures_abs": seiz_abs, "evaluable_seizures_abs": seiz_abs,
        "files": files, "skipped_files": [], "n_skipped_files": 0,
    }
    atomic_write_json(pdir / "meta.json", meta)
    return meta


def _self_test_main():
    # 0) chb08-like single 60.4-min clean interictal segment test (time-block guard split must keep both pools).
    import types
    st_args = types.SimpleNamespace(seed=42, sih_sec=14400.0, inter_test_frac=0.2, win_sec=15.0, test_block_sec=600.0, min_test_block_sec=120.0)
    # One patient with only one 60.4-min clean segment: emulate via meta whose SIH covers rest.
    base_t = 1_700_000_000.0
    meta_ct = {
        "patient": "chbT08",
        "files": [{"abs_start": base_t, "n_samples": int(20.0 * 3600 * FS), "file": "f0.edf", "npy_name": "f0.npy"}],
        "evaluable_seizures_abs": [(base_t + 1200.0 + i * 3.5 * 3600.0, base_t + 1230.0 + i * 3.5 * 3600.0) for i in range(5)],
    }
    # Instead build explicit clean interval directly for pool test:
    test_blocks = [(base_t + 10.0 * 3600.0 + j * 600.0, base_t + 10.0 * 3600.0 + (j + 1) * 600.0) for j in range(6)]
    tb_guard = [(a - 15.0, b + 15.0) for a, b in test_blocks]
    clean_inter_rec = [(base_t + 10.0 * 3600.0, base_t + 10.0 * 3600.0 + 3640.0)]
    w_arr = np.arange(base_t, base_t + 20.0 * 3600.0, 15.0)
    w_ct = {"file_idx": np.zeros(len(w_arr), dtype=np.int64), "local_start": np.zeros(len(w_arr), dtype=np.int64),
            "gstart": w_arr, "gend": w_arr + 15.0}
    wp_arr = np.arange(base_t, base_t + 20.0 * 3600.0, 2.0)
    wp_ct = {"file_idx": np.zeros(len(wp_arr), dtype=np.int64), "local_start": np.zeros(len(wp_arr), dtype=np.int64),
             "gstart": wp_arr, "gend": wp_arr + 15.0}
    pos_r, neg_r, t_idx, _tiv = select_fold_pools(
        w_ct, wp_ct, test_blocks, tb_guard, [(base_t, base_t + 20.0 * 3600.0)],
        [(base_t + 3000.0, base_t + 4800.0)], [(base_t + 4000.0, base_t + 5800.0)], [], clean_inter_rec, 15.0)
    assert len(pos_r) > 0 and len(neg_r) > 0 and len(t_idx) > 0
    train_samp = set()
    for g in np.concatenate([wp_ct["gstart"][pos_r], w_ct["gstart"][neg_r]]):
        s0 = int(round(float(g) * FS))
        train_samp.update(range(s0, s0 + int(round(15.0 * FS))))
    for t in w_ct["gstart"][t_idx]:
        s0 = int(round(float(t) * FS))
        tset = set(range(s0, s0 + int(round(15.0 * FS))))
        assert len(train_samp & tset) == 0, "shared raw EEG samples between train and test"

    # 1) Pure interval algebra vs brute force on touching/random cases.
    rng = np.random.default_rng(20261229)
    for _ in range(200):
        ivs = []
        for _j in range(8):
            a = float(rng.integers(0, 100))
            b = a + float(rng.integers(1, 30))
            ivs.append((a, b))
        m_iv = merge_touching(ivs)
        gs = np.array([float(rng.integers(-5, 140)) for _ in range(40)])
        ge = gs + rng.choice([0.0, 1.0, 5.0, 20.0], size=len(gs))
        ov_ref = np.array([any((e > a and s < b) for a, b in ivs if e > s) for s, e in zip(gs, ge)]) if False else None
        ov_ref = []
        for s, e in zip(gs, ge):
            ov_ref.append(any((min(e, b) > max(s, a)) for a, b in m_iv))
        ov_ref = np.array(ov_ref, dtype=bool)
        assert np.array_equal(overlap_mask(gs, ge, ivs), ov_ref)
        in_ref = np.array([any((a - 1e-6 <= s and e <= b + 1e-6) for a, b in m_iv) for s, e in zip(gs, ge)])
        assert np.array_equal(fully_inside_mask(gs, ge, ivs), in_ref)

    # 2) MMCD causality proof vs paper noncausal block MMCD.
    p_test = np.linspace(0.05, 0.95, 12)
    seg_t = np.zeros(12, dtype=np.int64)
    c1 = apply_mmcd(p_test, seg_t, D=3, causal=True)
    p2 = p_test.copy(); p2[4] = 0.0
    c2 = apply_mmcd(p2, seg_t, D=3, causal=True)
    assert np.allclose(c1[:4], c2[:4], atol=0.0), "causal MMCD looked into future"
    pb = apply_mmcd(p_test, seg_t, D=3, causal=False)
    pb2 = apply_mmcd(p2, seg_t, D=3, causal=False)
    assert not np.allclose(pb[3:6], pb2[3:6]), "paper block MMCD expected to share within block"
    assert np.allclose(pb[:3], pb2[:3], atol=0.0)

    # 3) Fusion equivalence and strict deploy checkpoint roundtrip.
    m0 = RepNetFixed(dropout=0.1)
    m0.eval()
    xr = torch.randn(2, 3840, 22)
    with torch.no_grad():
        o0 = m0(xr)
    mf = fuse_model_clean_copy(m0)
    with torch.no_grad():
        o1 = mf(xr)
    assert float((o0 - o1).abs().max()) < 1e-4
    for blk_name in ("reparam1", "reparam2", "reparam3"):
        blk = getattr(mf, blk_name)
        assert blk.dw3 is None and blk.bn3 is None and blk.dw5 is None and blk.bn5 is None
    assert count_parameters(mf) < count_parameters(m0)
    m_deploy = RepNetFixed(dropout=0.1, deploy=True)
    m_deploy.load_state_dict(mf.state_dict(), strict=True)

    # 4) End-to-end synthetic clean cache train -> resume -> postprocess -> bundles -> random baseline.
    with tempfile.TemporaryDirectory(prefix="rep_loso_st_") as td:
        with isolated_review_env() as rdir:
            root = Path(td)
            cache_root = root / "cache" / "repnet"
            _write_synth_clean_cache(cache_root, "chb91", seed=11)
            _write_synth_clean_cache(cache_root, "chb92", seed=22)
            out_full = root / "full_run"
            common = dict(
                patients="chb91,chb92", max_folds=0, shard=0, num_shards=1, gpu=0, resume=False,
                win_sec=15.0, stride_sec=15.0, pos_stride_sec=2.0, session_gap_sec=2.0,
                sop_sec=90.0, sph_sec=20.0, sih_sec=120.0, epochs=2, patience=1, min_delta=1e-4,
                batch_size=16, eval_batch=32, workers=0, lr=0.004, fc_lr=0.0003, beta1=0.9, beta2=0.999,
                weight_decay=0.0, dropout=0.1, widths="16,32,64", window_norm=False,
                inter_test_frac=0.25, val_frac=0.2, val_block_sec=60.0, mcd_t=3, mc_seed_base=777,
                seed=42, save_checkpoints=True)
            t_args = argparse.Namespace(mode="train", cache_root=str(cache_root), out=str(out_full), **common)
            run_train(t_args)
            fjsons = sorted((out_full / "folds").glob("*.json"))
            assert len(fjsons) == 6, len(fjsons)
            mtimes = {p: p.stat().st_mtime_ns for p in fjsons}

            # Resume must not rewrite any fold JSON.
            t_args.resume = True
            run_train(t_args)
            assert all(p.stat().st_mtime_ns == mtimes[p] for p in fjsons)

            # Config mismatch guard on resume must raise.
            t_args.bad = True
            t_args.epochs = 3
            raised = False
            try:
                run_train(t_args)
            except SystemExit:
                raised = True
            assert raised, "resume with mismatched train_config should raise"
            t_args.epochs = 2

            def mk_post(out, allow_partial):
                return argparse.Namespace(
                    mode="postprocess", out=str(out), cache_root=str(cache_root), patients="chb91,chb92",
                    allow_partial=allow_partial, threshold=0.5, threshold_grid="0.2,0.4,0.6,0.8",
                    include_oof_calibrated=True, calib_target_far=10.0, k=2, n=4, refractory=30.0,
                    merge_inactive_windows=0, mmcd_d=2, mcd_t=3, sop_mode="fixed", sop_ref_threshold=0.5,
                    sop_max_sec=3600.0, fallback_sop_sec=90.0)
            run_postprocess(mk_post(out_full, False))
            s = json.loads((out_full / "summary.json").read_text(encoding="utf-8"))
            assert s["total_folds"] == 6 and s["patient_count"] == 2
            assert "excluding_chb08_sensitivity" in s and s["excluding_chb08_sensitivity"]["fixed"]["mmcd_causal_mc"]["patients"] == 2
            assert "fixed" in s["systems"] and "calibrate_oof" in s["systems"]
            for tm in ("fixed", "calibrate_oof"):
                for mn, sm in s["systems"][tm].items():
                    assert sm["folds"] == 6, (tm, mn, sm["folds"])
                    assert 0.0 <= sm["sn_fold_micro"] <= 1.0
                    assert sm["false_hours_clean_interictal"] > 0, (tm, mn)
            bdir = out_full / "random_bundles"
            bjsons = sorted(bdir.glob("*.json"))
            assert len(bjsons) == 8 and len(list(bdir.glob("*.npz"))) == 8, len(bjsons)
            from fix_random_baseline_20261229 import load_bundle, run_randomization
            bmap = {p.stem: p for p in bjsons}
            target_tag = "repnet_r1_fixed_mmcd_causal_mc"
            assert target_tag in bmap, sorted(bmap.keys())
            tg0, segs0 = load_bundle(bmap[target_tag])
            rr, _, _ = run_randomization(segs0, "prediction", n_rep=25, seed=123, shift_scope="fold")
            assert 0.0 < rr["p_upper_one_sided_better_than_random"] <= 1.0
            sm_main = s["systems"]["fixed"]["mmcd_causal_mc"]
            assert rr["observed_success"] == sm_main["hits"], (rr["observed_success"], sm_main["hits"])
            assert rr["n_targets"] == sm_main["folds"], (rr["n_targets"], sm_main["folds"])
            assert abs(rr["observed_far_per_hour"] - sm_main["fpr_pooled_per_h"]) < 1e-6, (rr["observed_far_per_hour"], sm_main["fpr_pooled_per_h"])

            # Partial fold refusal unless allow_partial=True.
            out_part = root / "part_run"
            part_common = dict(common)
            part_common.update(patients="chb91", max_folds=2, epochs=1, resume=False)
            p_args = argparse.Namespace(mode="train", cache_root=str(cache_root), out=str(out_part), **part_common)
            run_train(p_args)
            pp_no = mk_post(out_part, False)
            pp_no.patients = "chb91"
            raised_p = False
            try:
                run_postprocess(pp_no)
            except SystemExit:
                raised_p = True
            assert raised_p, "partial folds must be refused without allow_partial"
            run_postprocess(mk_post(out_part, True))

            # Clean deploy checkpoint roundtrip from real saved fold checkpoint.
            ck = sorted((out_full / "checkpoints").glob("*.pt"))[0]
            ckd = safe_torch_load(ck, map_location=torch.device("cpu"))
            m_tr = RepNetFixed(widths=tuple(ckd["widths"]), dropout=ckd["dropout"])
            m_tr.load_state_dict(ckd["state_dict"], strict=True)
            m_fz = fuse_model_clean_copy(m_tr)
            m_dp = RepNetFixed(widths=tuple(ckd["widths"]), dropout=ckd["dropout"], deploy=True)
            m_dp.load_state_dict(m_fz.state_dict(), strict=True)
            uv = rng.normal(0, 20.0, size=(22, int(256 * 180))).astype(np.float32)
            t1, pe1, pc1 = predict_repnet_uv(m_dp, uv, 256.0, win_sec=15.0, stride_sec=15.0)
            t2, pe2, pc2 = predict_repnet_uv(m_dp, uv, 256.0, win_sec=15.0, stride_sec=15.0)
            assert np.array_equal(pe1, pe2) and np.array_equal(pc1, pc2)
            assert Path(rdir, "repnet_loso_summary_review.zip").exists()
    gc.collect()
    print("REPNET LOSO SELF-TEST PASSED")


# ---------------- CLI ----------------

def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("train", "postprocess", "run", "infer-edf"), default="train")
    ap.add_argument("--cache-root", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p07_data" / "cache" / "repnet"))
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "main_v4"))
    ap.add_argument("--patients", default=",".join(REPNET_PATIENTS))
    ap.add_argument("--max-folds", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--win-sec", type=float, default=REPNET_WIN_SEC)
    ap.add_argument("--stride-sec", type=float, default=15.0)
    ap.add_argument("--pos-stride-sec", type=float, default=1.0)
    ap.add_argument("--session-gap-sec", type=float, default=2.0)
    ap.add_argument("--sop-sec", type=float, default=1800.0)
    ap.add_argument("--sph-sec", type=float, default=300.0)
    ap.add_argument("--sih-sec", type=float, default=14400.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--min-delta", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.004)
    ap.add_argument("--fc-lr", type=float, default=0.0003)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.999)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--widths", default="16,32,64")
    ap.add_argument("--window-norm", action="store_true")
    ap.add_argument("--inter-test-frac", type=float, default=0.2)
    ap.add_argument("--test-block-sec", type=float, default=600.0)
    ap.add_argument("--min-test-block-sec", type=float, default=120.0)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--val-block-sec", type=float, default=600.0)
    ap.add_argument("--mcd-t", type=int, default=5)
    ap.add_argument("--mc-seed-base", type=int, default=20261229)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save-checkpoints", dest="save_checkpoints", action="store_true", default=True)
    ap.add_argument("--no-save-checkpoints", dest="save_checkpoints", action="store_false")

    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--threshold-grid", default="0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8")
    ap.add_argument("--include-oof-calibrated", action="store_true", default=True)
    ap.add_argument("--no-oof-calibrated", dest="include_oof_calibrated", action="store_false")
    ap.add_argument("--calib-target-far", type=float, default=0.1)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--refractory", type=float, default=1800.0)
    ap.add_argument("--merge-inactive-windows", type=int, default=0)
    ap.add_argument("--mmcd-d", type=int, default=2)
    ap.add_argument("--sop-mode", choices=("fixed", "oof_apt"), default="fixed")
    ap.add_argument("--sop-ref-threshold", type=float, default=0.5)
    ap.add_argument("--sop-max-sec", type=float, default=3600.0)
    ap.add_argument("--fallback-sop-sec", type=float, default=1800.0)

    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--edf", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--infer-postprocess", choices=("mmcd_causal_eval", "raw_eval"), default="mmcd_causal_eval")
    ap.add_argument("--self-test", action="store_true")
    return ap


def main():
    args = build_parser().parse_args()
    if args.self_test:
        _self_test_main()
        return
    if args.mode in ("train", "run"):
        run_train(args)
    elif args.mode == "postprocess":
        run_postprocess(args)
    elif args.mode == "infer-edf":
        if not args.checkpoint or not args.edf:
            raise SystemExit("--mode infer-edf requires --checkpoint and --edf")
        run_infer_edf(args)


if __name__ == "__main__":
    main()
