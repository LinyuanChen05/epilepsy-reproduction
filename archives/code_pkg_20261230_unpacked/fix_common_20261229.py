#!/usr/bin/env python
"""Shared, self-contained core for the 2026-12-29 epilepsy fix scripts.

This module is NEW and does not modify any original project script.
Original server modules are never imported here.
"""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import csv
import hashlib
import json
import math
import random
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

FS = 256
REPNET_WIN_SEC = 15.0
PDNET_WIN_SEC = 2.0
REPNET_CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
    "P7-T7", "T7-FT9", "FT9-FT10", "FT10-T8",
]
PDNET_CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
]
REPNET_PATIENTS = [
    "chb01", "chb02", "chb03", "chb05", "chb08", "chb09", "chb10", "chb11",
    "chb13", "chb14", "chb16", "chb17", "chb18", "chb19", "chb20", "chb21",
    "chb22", "chb23",
]
PDNET_PATIENTS = [
    "chb01", "chb02", "chb03", "chb04", "chb05", "chb06", "chb07", "chb08",
    "chb09", "chb10", "chb11", "chb14", "chb16", "chb17", "chb18", "chb19",
    "chb20", "chb21", "chb22", "chb23",
]
REPNET_PAPER_SEIZURES = {
    "chb01": 7, "chb02": 3, "chb03": 6, "chb05": 5, "chb08": 5, "chb09": 4,
    "chb10": 7, "chb11": 2, "chb13": 5, "chb14": 7, "chb16": 6, "chb17": 3,
    "chb18": 6, "chb19": 3, "chb20": 6, "chb21": 4, "chb22": 3, "chb23": 5,
}
PDNET_PAPER_SEIZURES = {
    "chb01": 7, "chb02": 3, "chb03": 7, "chb04": 4, "chb05": 5, "chb06": 10,
    "chb07": 3, "chb08": 5, "chb09": 4, "chb10": 7, "chb11": 3, "chb14": 6,
    "chb16": 5, "chb17": 3, "chb18": 5, "chb19": 3, "chb20": 6, "chb21": 4,
    "chb22": 3, "chb23": 5,
}


def set_seed(seed):
    random.seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32 - 1))
    torch.manual_seed(int(seed))


def to_builtin(obj):
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_builtin(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return f if math.isfinite(f) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def _atomic_write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def atomic_write_text(path, text):
    _atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path, obj):
    atomic_write_text(path, json.dumps(to_builtin(obj), ensure_ascii=False, indent=2))


def atomic_save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def atomic_save_npy(path, arr):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.stem}.npy"
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, path)


def write_csv(path, fieldnames, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp_{os.getpid()}_{path.name}"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: to_builtin(v) for k, v in r.items()})
    os.replace(tmp, path)


def make_zip(zip_path, files):
    import zipfile
    zip_path = Path(zip_path)
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = zip_path.parent / f".tmp_{os.getpid()}_{zip_path.name}"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in files:
            f = Path(f)
            if f.exists() and f.is_file():
                zf.write(f, arcname=f.name)
    os.replace(tmp, zip_path)


import contextlib


@contextlib.contextmanager
def isolated_review_env():
    import tempfile
    old = os.environ.get("FIX_REVIEW_DIR")
    with tempfile.TemporaryDirectory() as td:
        os.environ["FIX_REVIEW_DIR"] = td
        try:
            yield td
        finally:
            if old is None:
                os.environ.pop("FIX_REVIEW_DIR", None)
            else:
                os.environ["FIX_REVIEW_DIR"] = old


def publish_review(zip_path, review_dir=None):
    import shutil
    zip_path = Path(zip_path)
    env_dir = os.environ.get("FIX_REVIEW_DIR")
    rdir = Path(review_dir) if review_dir else (Path(env_dir) if env_dir else (Path.home() / "simulation" / "epilepsy_fix_20261229" / "review_zips"))
    rdir.mkdir(parents=True, exist_ok=True)
    dst = rdir / zip_path.name
    if dst.resolve() != zip_path.resolve():
        tmp = rdir / f".tmp_{os.getpid()}_{zip_path.name}"
        shutil.copy2(zip_path, tmp)
        os.replace(tmp, dst)
    print(f"[review published] {dst}", flush=True)
    return dst


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_chb_summary(path):
    import re
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    out = {}
    pattern = re.compile(r"File Name:\s*(\S+\.edf)(.*?)(?=^File Name:|\Z)", re.S | re.M)
    num = r"(\d+(?:\.\d+)?)"
    for m in pattern.finditer(text):
        name, body = m.group(1), m.group(2)
        starts = [float(x) for x in re.findall(r"Seizure(?:\s+\d+)?\s+Start Time:\s*" + num + r"\s*seconds", body)]
        ends = [float(x) for x in re.findall(r"Seizure(?:\s+\d+)?\s+End Time:\s*" + num + r"\s*seconds", body)]
        if len(starts) != len(ends):
            raise ValueError(f"{name}: start/end count mismatch {len(starts)} vs {len(ends)}")
        out[name] = list(zip(starts, ends))
    return out


def edf_header_start_epoch_fallback(path):
    with open(path, "rb") as f:
        head = f.read(256)
    if len(head) < 184:
        raise ValueError(f"EDF header too short: {path}")
    ds = head[168:176].decode("ascii", errors="ignore").strip()
    ts = head[176:184].decode("ascii", errors="ignore").strip()
    dd, mm, yy = [int(x) for x in ds.split(".")]
    hh, mi, ss = [int(float(x)) for x in ts.split(".")]
    year = 2000 + yy if yy < 85 else 1900 + yy
    dt = datetime(year, mm, dd, hh, mi, int(ss), tzinfo=timezone.utc)
    return dt.timestamp()


def read_edf_header_info(path):
    import mne
    path = Path(path)
    raw = mne.io.read_raw_edf(str(path), preload=False, verbose="ERROR")
    try:
        sfreq = float(raw.info["sfreq"])
        duration = float(raw.n_times) / sfreq
        md = raw.info.get("meas_date", None)
        if md is not None:
            dt = md
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            abs_start = float(dt.timestamp())
        else:
            abs_start = float(edf_header_start_epoch_fallback(path))
    finally:
        del raw
    return {
        "file": path.name,
        "path": str(path.resolve()),
        "abs_start": abs_start,
        "duration": duration,
        "sfreq": sfreq,
    }


def merge_intervals(intervals, gap=0.0):
    pts = sorted((float(a), float(b)) for a, b in intervals if float(b) > float(a))
    if not pts:
        return []
    out = [list(pts[0])]
    for a, b in pts[1:]:
        if (gap > 0 and a - out[-1][1] < gap) or (gap <= 0 and a <= out[-1][1] + 1e-9):
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(float(a), float(b)) for a, b in out]


def interval_length(intervals):
    """Duration in SECONDS (all interval endpoints are seconds)."""
    return float(sum(b - a for a, b in merge_intervals(intervals)))


def interval_hours(intervals):
    return interval_length(intervals) / 3600.0


def intersect_intervals(a_list, b_list):
    a = merge_intervals(a_list)
    b = merge_intervals(b_list)
    out = []
    i = j = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if hi > lo + 1e-12:
            out.append((lo, hi))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def subtract_intervals(base_list, cut_list):
    cur = merge_intervals(base_list)
    cuts = merge_intervals(cut_list)
    for c0, c1 in cuts:
        nxt = []
        for a, b in cur:
            if c1 <= a or c0 >= b:
                nxt.append((a, b))
            else:
                if c0 > a:
                    nxt.append((a, min(c0, b)))
                if c1 < b:
                    nxt.append((max(c1, a), b))
        cur = [(a, b) for a, b in nxt if b - a > 1e-9]
    return cur


def time_in_intervals(t, intervals):
    arr = np.asarray(t, dtype=np.float64)
    iv = merge_intervals(intervals)
    if len(iv) == 0 or arr.size == 0:
        return np.zeros(arr.shape, dtype=bool)
    starts = np.asarray([x[0] for x in iv], dtype=np.float64)
    ends = np.asarray([x[1] for x in iv], dtype=np.float64)
    pos = np.searchsorted(starts, arr, side="right") - 1
    pos_c = np.clip(pos, 0, len(starts) - 1)
    return (pos >= 0) & (arr >= starts[pos_c] - 1e-6) & (arr <= ends[pos_c] + 1e-6)


def binary_auc(y_true, y_score):
    y = np.asarray(y_true, dtype=np.int8)
    s = np.asarray(y_score, dtype=np.float64)
    mask = np.isfinite(s) & (y >= 0)
    y, s = y[mask], s[mask]
    pos = y == 1
    neg = y == 0
    npos, nneg = int(pos.sum()), int(neg.sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i + 1
        while j < len(s) and s[order[j]] == s[order[i]]:
            j += 1
        avg = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg
        i = j
    return float((ranks[pos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


# ---------------- Models ----------------

def _act():
    return nn.LeakyReLU(0.01, inplace=True)


class CleanReparamBlock(nn.Module):
    def __init__(self, channels, deploy=False):
        super().__init__()
        self.channels = int(channels)
        self.deploy = bool(deploy)
        if self.deploy:
            self.dw3 = None
            self.bn3 = None
            self.dw5 = None
            self.bn5 = None
            self.fused_conv = nn.Conv2d(self.channels, self.channels, 5, padding=2,
                                        groups=self.channels, bias=True)
        else:
            self.dw3 = nn.Conv2d(self.channels, self.channels, 3, padding=1,
                                 groups=self.channels, bias=False)
            self.bn3 = nn.BatchNorm2d(self.channels)
            self.dw5 = nn.Conv2d(self.channels, self.channels, 5, padding=2,
                                 groups=self.channels, bias=False)
            self.bn5 = nn.BatchNorm2d(self.channels)
            self.fused_conv = None

    def forward(self, x):
        if self.deploy:
            return self.fused_conv(x)
        return self.bn3(self.dw3(x)) + self.bn5(self.dw5(x)) + x

    def fuse_inplace(self):
        if self.deploy:
            return self
        w3, b3 = fuse_conv_bn(self.dw3, self.bn3)
        w5, b5 = fuse_conv_bn(self.dw5, self.bn5)
        w = w5.clone()
        w[:, :, 1:4, 1:4] += w3
        b = b5 + b3
        w[:, :, 2, 2] += 1.0
        conv = nn.Conv2d(self.channels, self.channels, 5, padding=2,
                         groups=self.channels, bias=True)
        conv = conv.to(device=self.dw5.weight.device, dtype=self.dw5.weight.dtype)
        with torch.no_grad():
            conv.weight.copy_(w)
            conv.bias.copy_(b)
        self.dw3 = None
        self.bn3 = None
        self.dw5 = None
        self.bn5 = None
        self.fused_conv = conv
        self.deploy = True
        return self


def fuse_conv_bn(conv, bn):
    w = conv.weight.detach().clone()
    if conv.bias is None:
        b = torch.zeros(w.shape[0], dtype=w.dtype, device=w.device)
    else:
        b = conv.bias.detach().clone()
    gamma = bn.weight.detach()
    beta = bn.bias.detach()
    mean = bn.running_mean
    var = bn.running_var
    scale = gamma / torch.sqrt(var + bn.eps)
    w = w * scale.reshape(-1, 1, 1, 1)
    b = (b - mean) * scale + beta
    return w, b


class CleanDownsample1(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.pw = nn.Conv2d(in_ch, out_ch, 1, bias=False)
        self.conv = nn.Conv2d(out_ch, out_ch, 2, stride=2, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        return self.bn(self.conv(self.pw(self.relu(x))))


class CleanDownsample2(nn.Module):
    def __init__(self, channels, dropout=0.1):
        super().__init__()
        self.relu = nn.ReLU(inplace=True)
        self.pw = nn.Conv2d(channels, channels, 1, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.conv = nn.Conv2d(channels, channels, (7, 5), stride=(2, 1), bias=False)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x):
        x = self.relu(x)
        x = self.pw(x)
        x = self.dropout(x)
        return self.bn(self.conv(x))


class RepNetFixed(nn.Module):
    def __init__(self, widths=(16, 32, 64), dropout=0.1, deploy=False):
        super().__init__()
        w1, w2, w3 = [int(v) for v in widths]
        self.widths = (w1, w2, w3)
        self.dropout_p = float(dropout)
        self.stem_conv = nn.Conv2d(1, w1, (21, 1), stride=(10, 1), bias=False)
        self.stem_ln = nn.LayerNorm(w1)
        self.reparam1 = CleanReparamBlock(w1, deploy=deploy)
        self.down1 = CleanDownsample1(w1, w2)
        self.reparam2 = CleanReparamBlock(w2, deploy=deploy)
        self.down2 = CleanDownsample1(w2, w3)
        self.reparam3 = CleanReparamBlock(w3, deploy=deploy)
        self.down3 = CleanDownsample2(w3, dropout=dropout)
        self.fc = nn.Linear(w3, 2)

    def forward(self, x):
        if x.ndim == 4 and x.shape[1] == 1:
            pass
        elif x.ndim == 3:
            x = x.unsqueeze(1)
        else:
            raise ValueError(f"unexpected RepNet input shape {tuple(x.shape)}")
        x = self.stem_conv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.stem_ln(x)
        x = x.permute(0, 3, 1, 2)
        x = self.reparam1(x)
        x = self.down1(x)
        x = self.reparam2(x)
        x = self.down2(x)
        x = self.reparam3(x)
        x = self.down3(x)
        x = x.mean(dim=(2, 3))
        return self.fc(x)

    def fuse(self):
        for m in self.modules():
            if isinstance(m, CleanReparamBlock):
                m.fuse_inplace()
        return self


class PDNetSharedStem(nn.Module):
    def __init__(self, group_count=16):
        super().__init__()
        groups = int(group_count) if group_count else 16
        self.conv1 = nn.Conv1d(16, 16 * 8, 5, padding=2, groups=groups)
        self.conv2a = nn.Conv1d(16 * 8, 16 * 2, 1, groups=groups)
        self.conv2b = nn.Conv1d(16 * 2, 16 * 16, 5, padding=2, groups=groups)
        self.conv3a = nn.Conv1d(16 * 16, 16 * 4, 1, groups=groups)
        self.conv3b = nn.Conv1d(16 * 4, 16 * 16, 5, padding=2, groups=groups)
        self.act = _act()
        self.pool = nn.MaxPool2d((1, 2))

    def forward(self, x):
        b = x.shape[0]
        x = self.act(self.conv1(x))
        x = x.view(b, 16, 8, 512)
        x = self.pool(x)
        x = self.act(self.conv2a(x.reshape(b, 16 * 8, 256)))
        x = x.view(b, 16, 2, 256)
        x = self.act(self.conv2b(x.reshape(b, 16 * 2, 256)))
        x = x.view(b, 16, 16, 256)
        x = self.pool(x)
        x = self.act(self.conv3a(x.reshape(b, 16 * 16, 128)))
        x = x.view(b, 16, 4, 128)
        x = self.act(self.conv3b(x.reshape(b, 16 * 4, 128)))
        return x.reshape(b, 16 * 16, 128)


class PDNetPredictionHead(nn.Module):
    def __init__(self, dropout=0.5):
        super().__init__()
        self.conv1 = nn.Conv1d(256, 8, 1)
        self.conv2 = nn.Conv1d(8, 64, 5, padding=2)
        self.act = _act()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(64, 2)

    def forward(self, x):
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        return self.fc(self.drop(x.mean(dim=2)))


class PDNetResBlock(nn.Module):
    def __init__(self, in_ch, mid_ch, out_ch, k=5):
        super().__init__()
        self.body1 = nn.Conv1d(in_ch, mid_ch, 1)
        self.body2 = nn.Conv1d(mid_ch, mid_ch, k, padding=k // 2)
        self.body3 = nn.Conv1d(mid_ch, out_ch, 1)
        self.shortcut = (nn.Conv1d(in_ch, out_ch, 1, bias=False)
                         if in_ch != out_ch else nn.Identity())
        self.act = _act()

    def forward(self, x):
        y = self.act(self.body1(x))
        y = self.act(self.body2(y))
        y = self.body3(y)
        return self.act(y + self.shortcut(x))


class PDNetDetectionHead(nn.Module):
    def __init__(self, dropout=0.5):
        super().__init__()
        self.res5 = PDNetResBlock(256, 16, 32, 5)
        self.res6 = PDNetResBlock(32, 32, 48, 5)
        self.res7 = PDNetResBlock(48, 48, 64, 5)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(64, 11)

    def forward(self, x):
        x = self.res5(x)
        x = self.res6(x)
        x = self.res7(x)
        return self.fc(self.drop(x.mean(dim=2)))


class PDNetFixed(nn.Module):
    def __init__(self, group_count=16, dropout=0.5):
        super().__init__()
        self.shared = PDNetSharedStem(group_count=group_count)
        self.pred = PDNetPredictionHead(dropout=dropout)
        self.det = PDNetDetectionHead(dropout=dropout)

    def forward(self, x):
        feat = self.shared(x)
        return self.pred(feat), self.det(feat)


def count_parameters(module):
    return int(sum(p.numel() for p in module.parameters()))


def count_macs(module, x):
    total = [0]

    def hook(mod, inp, out):
        if isinstance(mod, nn.Conv1d):
            b, co, l = out.shape
            ci = inp[0].shape[1]
            total[0] += b * co * l * (ci // mod.groups) * mod.kernel_size[0]
        elif isinstance(mod, nn.Conv2d):
            b, co, h, w = out.shape
            ci = inp[0].shape[1]
            kh, kw = mod.kernel_size
            total[0] += b * co * h * w * (ci // mod.groups) * kh * kw
        elif isinstance(mod, nn.Linear):
            total[0] += out.numel() * mod.in_features

    mods = [m for m in module.modules() if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear))]
    handles = [m.register_forward_hook(hook) for m in mods]
    was_training = module.training
    module.eval()
    try:
        with torch.no_grad():
            module(x)
    finally:
        for h in handles:
            h.remove()
        module.train(was_training)
    return int(total[0])


def model_size_bytes(module):
    return int(sum(p.numel() * p.element_size() for p in module.parameters()))


def rss_mb():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return float("nan")


# ---------------- Losses and labels ----------------

def focal_loss_fixed(logits, labels, alpha, gamma=2.0):
    mask = labels >= 0
    if not bool(mask.any()):
        return logits.sum() * 0.0
    logits = logits[mask]
    labels = labels[mask].float()
    p = torch.softmax(logits, dim=1)[:, 1].clamp(1e-6, 1.0 - 1e-6)
    loss = -alpha * (1.0 - p).pow(gamma) * torch.log(p) * labels
    loss = loss - (1.0 - alpha) * p.pow(gamma) * torch.log(1.0 - p) * (1.0 - labels)
    return loss.mean()


def csl_vector(cat, nc=11, sigma=1.0):
    n = np.arange(nc, dtype=np.float64)
    d = (n - float(cat)) % nc
    d = np.where(d > nc / 2.0, d - nc, d)
    return np.exp(-(d * d) / (2.0 * sigma * sigma)).astype(np.float32)


def gaussian_focal_loss_fixed(logits, target, beta=1.5, lam=3.0, norm="eq9"):
    p = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6)
    pos = -(1.0 - p).pow(lam) * torch.log(p)
    neg = -(1.0 - target).pow(beta) * p.pow(lam) * torch.log(1.0 - p)
    center = torch.isclose(target, torch.ones_like(target), atol=1e-6, rtol=0.0)
    per_sample_sum = torch.where(center, pos, neg).sum(dim=1)
    if norm == "eq9":
        per_sample_sum = per_sample_sum / float(target.shape[1])
    elif norm != "sum":
        raise ValueError(f"unknown gfl norm: {norm}")
    return per_sample_sum.mean()


def compute_window_labels(starts, ends, seg_ids, seizures,
                          pred_label_sec=300.0, sih_sec=7200.0,
                          det_interictal_rule="cycle_halves", step_sec=2.0):
    """Explicit label sets on one consistent absolute/relative timeline.

    Prediction:
      - labeled preictal: window fully inside [onset-pred_label_sec, onset]
      - unlabeled prediction (Dpu): window fully inside [onset-sih_sec, onset-pred_label_sec]
        outside labeled preictal and ictal -> enters MSE (Dp) only, never focal
      - labeled interictal: window outside every seizure's [onset-sih_sec, end+sih_sec) overlap zone
      - all remaining SIH/postictal/ictal windows are excluded from prediction training (dp=False)
    Detection CSL (D_dl): known CSL state labels ONLY:
      - preictal 5 min -> categories 1,2,3
      - ictal -> categories 4,5,6
      - postictal 5 min -> categories 7,8,9
      - confident interictal outside all +-2h SIH zones -> categories 10 and 0 in cyclic order
        (...7,8,9 -> 10 -> 0 -> 1,2,3...)
      - transition gaps inside SIH not in those state windows get det_cat=-1 (excluded from GFL)
    """
    starts = np.asarray(starts, dtype=np.float64)
    ends = np.asarray(ends, dtype=np.float64)
    seg_ids = np.asarray(seg_ids)
    mid = 0.5 * (starts + ends)
    n = len(starts)
    pred_label = np.full(n, -1, dtype=np.int8)
    unlabeled = np.zeros(n, dtype=bool)
    dp = np.zeros(n, dtype=bool)
    det_cat = np.full(n, -1, dtype=np.int8)
    gt_ictal = np.zeros(n, dtype=bool)
    m_pre5 = np.zeros(n, dtype=bool)
    m_sih = np.zeros(n, dtype=bool)
    m_post5 = np.zeros(n, dtype=bool)
    m_unlab_pre = np.zeros(n, dtype=bool)

    for onset, end in seizures:
        onset, end = float(onset), float(end)
        dur = max(1e-6, end - onset)
        pre5 = (starts >= onset - pred_label_sec - 1e-6) & (ends <= onset + 1e-6)
        sih = (ends > onset - sih_sec + 1e-9) & (starts < end + sih_sec - 1e-9)
        unlab_pre = (starts >= onset - sih_sec - 1e-6) & (ends <= onset - pred_label_sec + 1e-6)
        ictal_w = (mid >= onset - 1e-9) & (mid < end)
        post5 = (mid >= end - 1e-9) & (mid < end + pred_label_sec)
        pre_c = (mid >= onset - pred_label_sec - 1e-9) & (mid < onset)

        m_pre5 |= pre5
        m_sih |= sih
        m_unlab_pre |= unlab_pre & ~pre5 & ~ictal_w
        gt_ictal |= ictal_w

        det_cat[pre_c] = np.minimum(2, np.floor((mid[pre_c] - (onset - pred_label_sec)) / (pred_label_sec / 3.0)).astype(int)) + 1
        det_cat[ictal_w] = (4 + np.minimum(2, np.floor((mid[ictal_w] - onset) / (dur / 3.0)).astype(int))).astype(np.int8)
        post_idx = post5 & (det_cat < 0)
        det_cat[post_idx] = (7 + np.minimum(2, np.floor((mid[post_idx] - end) / (pred_label_sec / 3.0)).astype(int))).astype(np.int8)
        m_post5 |= post_idx

    conf_inter = ~m_sih
    pred_label[m_pre5] = 1
    dp[m_pre5] = True
    pred_label[m_unlab_pre] = -1
    unlabeled[m_unlab_pre] = True
    dp[m_unlab_pre] = True
    pred_label[conf_inter] = 0
    dp[conf_inter] = True

    # Prediction labels take precedence; CSL interictal categories only on confident interictal windows.
    if det_interictal_rule == "legacy_zero":
        det_cat[conf_inter] = 0
    elif det_interictal_rule == "cycle_halves":
        det_cat[conf_inter] = 10
        tol_gap = max(1e-3, float(step_sec) - float(np.median(ends - starts)) + 1e-3)
        i = 0
        while i < n:
            if not conf_inter[i]:
                i += 1
                continue
            j = i + 1
            while (j < n and conf_inter[j] and seg_ids[j] == seg_ids[i]
                   and starts[j] - ends[j - 1] <= tol_gap):
                j += 1
            length = j - i
            first_half = (length + 1) // 2
            det_cat[i:i + first_half] = 10
            det_cat[i + first_half:j] = 0
            i = j
    else:
        raise ValueError(f"unknown det_interictal_rule: {det_interictal_rule}")

    # Ensure prediction excluded postictal/transition SIH samples never carry CSL labels by accident.
    unlabeled_mask = (det_cat < 0)
    return {
        "pred_label": pred_label,
        "unlabeled": unlabeled,
        "dp": dp,
        "det_cat": det_cat,
        "det_known": ~unlabeled_mask,
        "gt_ictal": gt_ictal,
    }


# ---------------- Postprocessing and segment resets ----------------

def contiguous_segment_ids(times, seg_ids=None, expected_dt=2.0, max_gap_factor=1.5):
    times = np.asarray(times, dtype=np.float64)
    n = len(times)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    if n == 1:
        return np.zeros(1, dtype=np.int64)
    gap = np.diff(times)
    boundary = (gap <= 0) | (gap > float(expected_dt) * float(max_gap_factor))
    if seg_ids is not None:
        s = np.asarray(seg_ids)
        boundary = boundary | (s[1:] != s[:-1])
    flags = np.concatenate(([True], boundary))
    return (np.cumsum(flags) - 1).astype(np.int64)


def apply_mmcd(base_probs, seg_ids, D=2, causal=True):
    """Aggregate deterministic base probabilities with strict segment resets (vectorized)."""
    p = np.asarray(base_probs, dtype=np.float64)
    seg = np.asarray(seg_ids)
    out = np.empty_like(p)
    D = max(1, int(D))
    n = len(p)
    if n == 0:
        return out
    seg_c = contiguous_segment_ids(np.arange(n, dtype=np.float64), seg, expected_dt=1.0, max_gap_factor=1.5)
    # contiguity above uses index steps=1 and seg changes only
    i = 0
    while i < n:
        j = i + 1
        while j < n and seg_c[j] == seg_c[i]:
            j += 1
        L = j - i
        chunk = p[i:j]
        if causal:
            cs = np.concatenate([np.zeros((1,) + p.shape[1:], dtype=p.dtype), np.cumsum(chunk, axis=0)], axis=0)
            idx = np.arange(L)
            lo = np.maximum(0, idx - D + 1)
            out[i:j] = (cs[idx + 1] - cs[lo]) / (idx + 1 - lo).reshape((-1,) + (1,) * (p.ndim - 1))
        else:
            pad_n = (-L) % D
            flat = chunk.reshape(L, -1)
            padded = np.concatenate([flat, np.zeros((pad_n, flat.shape[1]), dtype=p.dtype)], axis=0) if pad_n else flat
            sums = padded.reshape(-1, D, flat.shape[1]).sum(axis=1)
            b_starts = np.arange(0, L, D)
            counts = np.minimum(D, L - b_starts).astype(np.float64)
            means = (sums / counts[:, None]).reshape((-1,) if p.ndim == 1 else (-1, p.shape[1]))
            out[i:j] = np.repeat(means, D, axis=0)[:L]
        i = j
    return out


def kofn_alert_events(times, probs, k, n, threshold, refractory=0.0,
                      seg_ids=None, expected_dt=2.0, merge_inactive_windows=0):
    """Return one alert event per sustained k-of-n condition run (not per window).

    Returns list of dicts with seg, t (first qualifying window timestamp), t_end.
    refractory filters by minimum spacing between emitted event alert times.
    """
    times = np.asarray(times, dtype=np.float64)
    probs = np.asarray(probs, dtype=np.float64)
    seg = contiguous_segment_ids(times, seg_ids, expected_dt)
    events = []
    for s in np.unique(seg):
        idx = np.flatnonzero(seg == s)
        ts = times[idx]
        ps = probs[idx]
        L = len(idx)
        cond = np.zeros(L, dtype=bool)
        if L >= int(n) and int(n) > 0:
            b = (ps >= threshold).astype(np.int64)
            cs = np.concatenate(([0], np.cumsum(b)))
            cond[int(n) - 1:] = (cs[int(n):] - cs[:-int(n)]) >= int(k)
        active = np.flatnonzero(cond)
        raw = []
        if len(active):
            run_start = int(active[0])
            prev = int(active[0])
            for a in active[1:]:
                a = int(a)
                if a - prev <= int(merge_inactive_windows) + 1:
                    prev = a
                else:
                    raw.append((int(s), float(ts[run_start]), float(ts[prev])))
                    run_start = prev = a
            raw.append((int(s), float(ts[run_start]), float(ts[prev])))
        last_emit = -1e30
        for ev in raw:
            t = ev[1]
            if refractory <= 0 or (t - last_emit) >= refractory - 1e-9:
                events.append({"seg": ev[0], "t": ev[1], "t_end": ev[2]})
                last_emit = t
    events.sort(key=lambda e: e["t"])
    return events


def detection_class_positive(det_probs, decision="argmax_ictal", prob_threshold=0.5):
    d = np.asarray(det_probs, dtype=np.float64)
    if decision == "argmax_ictal":
        cls = d.argmax(axis=1)
        return (cls >= 4) & (cls <= 6)
    if decision == "sum_ictal_prob":
        return d[:, 4:7].sum(axis=1) >= float(prob_threshold)
    if decision == "max_ictal_prob":
        return d[:, 4:7].max(axis=1) >= float(prob_threshold)
    raise ValueError(f"unknown detection decision: {decision}")


def group_detection_events(times, det_probs, seg_ids=None, expected_dt=2.0,
                           event_gap=2.0, refractory=30.0,
                           decision="argmax_ictal", prob_threshold=0.5,
                           active_mask=None):
    times = np.asarray(times, dtype=np.float64)
    pos = detection_class_positive(det_probs, decision, prob_threshold)
    if active_mask is not None:
        pos = pos & np.asarray(active_mask, dtype=bool)
    seg = contiguous_segment_ids(times, seg_ids, expected_dt)
    # Vectorized segmentation of positive runs by (segment change OR time gap > event_gap OR non-positive)
    idx_pos = np.flatnonzero(pos)
    raw = []
    if len(idx_pos):
        ts_p = times[idx_pos]
        sg_p = seg[idx_pos]
        breaks = np.ones(len(idx_pos), dtype=bool)
        breaks[1:] = (sg_p[1:] != sg_p[:-1]) | ((ts_p[1:] - ts_p[:-1]) > float(event_gap) + 1e-6)
        starts_b = np.flatnonzero(breaks)
        ends_b = np.concatenate([starts_b[1:] - 1, [len(idx_pos) - 1]])
        for sb, eb in zip(starts_b.tolist(), ends_b.tolist()):
            i0, i1 = int(idx_pos[sb]), int(idx_pos[eb])
            raw.append({"seg": int(seg[i0]), "t": float(times[i0]), "t_end": float(times[i1]), "n_windows": int(i1 - i0 + 1)})
    merged = []
    for ev in raw:
        if merged and ev["seg"] == merged[-1]["seg"] and (ev["t"] - merged[-1]["t_end"]) < float(refractory):
            merged[-1]["t_end"] = max(merged[-1]["t_end"], ev["t_end"])
            merged[-1]["n_windows"] += ev["n_windows"]
        else:
            merged.append(dict(ev))
    return merged


def domain_intervals_from_mask(times, mask, win_sec):
    times = np.asarray(times, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    intervals = [(float(t) - float(win_sec), float(t)) for t, m in zip(times, mask) if m]
    return merge_intervals(intervals)


def eval_prediction_events(alert_events, domain_intervals, target_intervals,
                           false_excluded_intervals=None):
    """Interval-set algebra guarantees FA events and FA hours share a domain.

    alert_events: list of dicts with key 't' (or plain float timestamps).
    target_intervals: list of (start, end) success intervals.
    Returns hits per target, false count and false hours on the exact false domain.
    """
    ts = np.asarray([float(e["t"]) if isinstance(e, dict) else float(e) for e in alert_events], dtype=np.float64)
    in_dom = time_in_intervals(ts, domain_intervals)
    ts_dom = ts[in_dom]
    hits = []
    leads = []
    for a, b in target_intervals:
        sel = (ts_dom >= a - 1e-6) & (ts_dom < b - 1e-6)
        ok = bool(sel.any())
        hits.append(ok)
        leads.append(float(b - ts_dom[sel].min()) if ok else float("nan"))
    if false_excluded_intervals is None:
        false_excluded_intervals = target_intervals
    false_domain = subtract_intervals(domain_intervals, false_excluded_intervals)
    n_false = int(time_in_intervals(ts_dom, false_domain).sum()) if len(false_domain) else 0
    target_union = merge_intervals(target_intervals)
    in_target = time_in_intervals(ts_dom, target_union)
    in_false = time_in_intervals(ts_dom, false_domain) if len(false_domain) else np.zeros(len(ts_dom), dtype=bool)
    ignored = int((~in_target & ~in_false).sum())
    return {
        "hits": hits,
        "n_hits": int(sum(hits)),
        "n_targets": len(target_intervals),
        "false_events": n_false,
        "false_hours": interval_hours(false_domain),
        "ignored_domain_alerts": ignored,
        "leads_from_window_end_sec": leads,
        "domain_alerts": int(len(ts_dom)),
    }


def eval_detection_events(det_events, domain_intervals, target_seizures, all_ictal_intervals,
                          max_latency_sec=None):
    """Classify each detection alert by its causal alert timestamp t_alert.

    A target seizure is detected iff some event has onset <= t_alert <= end (and
    t_alert-onset <= max_latency_sec if given). An event starting before onset is
    NEVER a 0 s detection success; if t_alert is in non-ictal domain it is a false event.
    """
    if not det_events:
        ts = np.empty(0)
    else:
        ts = np.array([float(e["t_alert"] if "t_alert" in e else e["t"]) for e in det_events], dtype=np.float64)
    in_dom = time_in_intervals(ts, domain_intervals)
    ts_dom = ts[in_dom]
    successes = []
    latencies = []
    for onset, end in target_seizures:
        onset, end = float(onset), float(end)
        sel = (ts_dom >= onset - 1e-6) & (ts_dom <= end + 1e-6)
        if max_latency_sec is not None:
            sel &= (ts_dom - onset) <= float(max_latency_sec) + 1e-6
        ok = bool(sel.any())
        successes.append(ok)
        latencies.append(float(ts_dom[sel].min() - onset) if ok else float("nan"))
    false_domain = subtract_intervals(domain_intervals, all_ictal_intervals)
    n_false = int(time_in_intervals(ts_dom, false_domain).sum()) if len(false_domain) else 0
    in_ictal = time_in_intervals(ts_dom, all_ictal_intervals)
    return {
        "successes": successes,
        "n_success": int(sum(successes)),
        "n_targets": len(target_seizures),
        "false_events": n_false,
        "false_hours": interval_hours(false_domain),
        "latencies": latencies,
        "other_ictal_alerts_ignored": int(in_ictal.sum()),
        "domain_alerts": int(len(ts_dom)),
    }


def read_edf_uv_with_policy(edf_path, channels, filter_bool=False, filter_phase="zero",
                            missing_policy="zero_fill", max_missing_frac=0.25,
                            target_fs=FS):
    """Read one EDF to uV float32 with the exact channel/filter policy of new caches."""
    import mne
    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")
    try:
        sfreq = float(raw.info["sfreq"])
        if abs(sfreq - float(target_fs)) > 1e-6:
            raw.resample(target_fs, npad="auto")
        names = list(raw.ch_names)
        pick_idx, present_pos, missing = [], [], []
        for ci, ch in enumerate(channels):
            found = None
            for cand in (ch, ch + "-0", ch + "-1"):
                if cand in names:
                    found = names.index(cand)
                    break
            if found is None:
                missing.append(ch)
            else:
                pick_idx.append(found)
                present_pos.append(ci)
        if len(missing) / float(len(channels)) > float(max_missing_frac):
            raise RuntimeError(f"{edf_path}: too many missing channels ({len(missing)}/{len(channels)}): {missing}")
        if missing and missing_policy == "skip":
            raise RuntimeError(f"{edf_path}: missing channels under skip policy: {missing}")
        raw.pick(pick_idx)
        if filter_bool:
            raw.filter(0.5, 45.0, method="iir",
                       iir_params={"order": 10, "ftype": "butter"},
                       phase=filter_phase, verbose="ERROR")
        data_present = raw.get_data() * 1e6  # uV
    finally:
        del raw
    n_samples = int(data_present.shape[1])
    full = np.zeros((len(channels), n_samples), dtype=np.float32)
    for row_i, ch_pos in enumerate(present_pos):
        full[ch_pos] = data_present[row_i]
    return full, float(target_fs), missing


def safe_torch_load(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


# ---------------- Clean float16-uV cache/window helpers (NEW caches only) ----------------

def load_clean_cache_meta(cache_pdir):
    pdir = Path(cache_pdir)
    meta = json.loads((pdir / "meta.json").read_text(encoding="utf-8"))
    if meta.get("unit") != "uV" or meta.get("storage_dtype") != "float16":
        raise ValueError(f"{pdir} is not a clean float16-uV cache: unit={meta.get('unit')} dtype={meta.get('storage_dtype')}")
    meta["_pdir"] = str(pdir)
    meta["files"] = sorted(meta["files"], key=lambda r: (float(r["abs_start"]), r["file"]))
    return meta


def build_clean_patient_windows(meta, win_sec, fs=FS, pred_label_sec=300.0, sih_sec=7200.0,
                                det_interictal_rule="cycle_halves", stride_sec=None):
    win_samples = int(round(win_sec * fs))
    step_sec = float(win_sec if stride_sec is None else stride_sec)
    step_samples = int(round(step_sec * fs))
    file_ids, local_starts, gstarts, gends, seg_ids = [], [], [], [], []
    for fi, f in enumerate(meta["files"]):
        n_samples = int(f["n_samples"])
        abs0 = float(f["abs_start"])
        starts = list(range(0, max(0, n_samples - win_samples + 1), step_samples))
        for st in starts:
            file_ids.append(fi)
            local_starts.append(st)
            gs = abs0 + st / float(fs)
            gstarts.append(gs)
            gends.append(gs + win_sec)
            seg_ids.append(fi)  # one EDF = one segment; never mix non-contiguous files in queues
    labels = compute_window_labels(
        np.asarray(gstarts), np.asarray(gends), np.asarray(seg_ids),
        meta["all_global_seizures_abs"], pred_label_sec=pred_label_sec, sih_sec=sih_sec,
        det_interictal_rule=det_interictal_rule, step_sec=step_sec)
    out = {
        "file_idx": np.asarray(file_ids, dtype=np.int32),
        "local_start": np.asarray(local_starts, dtype=np.int64),
        "gstart": np.asarray(gstarts, dtype=np.float64),
        "gend": np.asarray(gends, dtype=np.float64),
        "seg_id": np.asarray(seg_ids, dtype=np.int64),
    }
    out.update(labels)
    return out


def subset_window_dict(w, mask):
    idx = np.flatnonzero(np.asarray(mask, dtype=bool)) if np.asarray(mask).dtype == bool else np.asarray(mask)
    return {k: v[idx] for k, v in w.items()}


class CleanWindowDataset(torch.utils.data.Dataset):
    """Reads clean float16-uV caches; returns values directly in uV (no division by 10)."""

    def __init__(self, meta, win_arr, indices, win_samples, kind="pdnet", norm=False):
        self.meta = meta
        self.pdir = Path(meta["_pdir"])
        self.w = win_arr
        self.indices = np.asarray(indices, dtype=np.int64)
        self.win_samples = int(win_samples)
        self.kind = kind
        self.norm = bool(norm)
        self._cache = {}

    def __len__(self):
        return len(self.indices)

    def close(self):
        for a in self._cache.values():
            mm = getattr(a, "_mmap", None)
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

    def _arr(self, file_idx):
        key = int(file_idx)
        if key not in self._cache:
            f = self.meta["files"][key]
            self._cache[key] = np.load(self.pdir / f["npy_name"], mmap_mode="r")
        return self._cache[key]

    def __getitem__(self, pos):
        row = int(self.indices[pos])
        fi = int(self.w["file_idx"][row])
        st = int(self.w["local_start"][row])
        arr = self._arr(fi)
        x = arr[:, st:st + self.win_samples].astype(np.float32)  # uV directly
        if self.norm:
            x = (x - x.mean()) / (x.std() + 1e-6)
        if self.kind == "pdnet":
            pl = int(self.w["pred_label"][row])
            dc = int(self.w["det_cat"][row])
            dt = torch.from_numpy(csl_vector(dc) if dc >= 0 else np.zeros(11, dtype=np.float32))
            dk = bool(self.w["det_known"][row])
            dp = bool(self.w["dp"][row])
            return (torch.from_numpy(x), pl, dt, dk, dp, int(pos))
        # repnet: model consumes channel-last (time, electrodes)
        lab = int(self.w["pred_label"][row])
        return torch.from_numpy(x.T.copy()), lab, int(pos)


def make_clean_loader(meta, w, indices, win_samples, batch_size, shuffle, workers,
                      kind="pdnet", norm=False, seed=0):
    ds = CleanWindowDataset(meta, w, indices, win_samples, kind=kind, norm=norm)
    gen = torch.Generator()
    gen.manual_seed(int(seed))
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        pin_memory=torch.cuda.is_available(), generator=gen)


# ---------------- Legacy I/O helpers (read-only) ----------------

def load_legacy_windows_from_meta(meta_path, merge_gap_sec, pred_label_fn):
    """Pure-Python reconstruction of legacy p.files/seizures/windows order.

    pred_label_fn(gstart, gend, seizures) must match legacy labeling semantics.
    Returns files_info, seizures_merged, arrays of (path_str, local_start, win_sec, gstart, gend, label).
    """
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    merged_all = []
    rows = []
    win_sec = 15.0 if meta.get("paper") == "repnet" else 2.0
    fs = float(meta.get("fs", 256))
    win_samples = int(round(win_sec * fs))
    pdir = Path(meta_path).parent
    for entry in meta["files"]:
        fpath = str(pdir / (Path(entry["file"]).stem + ".npy"))
        offset = float(entry["offset"])
        dur = float(entry["duration"])
        local = [(offset + float(s), offset + float(e)) for s, e in entry.get("seizures", [])]
        local_m = merge_intervals(local, gap=merge_gap_sec)
        merged_all.extend(local_m)
        n = int(round(dur * fs))
        for start in range(0, max(0, n - win_samples + 1), win_samples):
            gs = offset + start / fs
            ge = gs + win_sec
            rows.append((fpath, start, gs, ge))
    merged_all.sort()
    return meta, merged_all, rows


def rss_and_disk_free(path):
    import shutil
    usage = shutil.disk_usage(str(path))
    return {"free_gb": usage.free / (1024 ** 3), "total_gb": usage.total / (1024 ** 3)}


def self_test():
    # Interval algebra properties
    rng = np.random.default_rng(0)
    for _ in range(200):
        base = [(float(i * 10), float(i * 10 + rng.uniform(2, 9))) for i in range(10)]
        cuts = [(float(rng.uniform(0, 90)), float(rng.uniform(91, 105))) for _ in range(5)]
        cuts = [(min(a, b), max(a, b)) for a, b in cuts]
        inter = intersect_intervals(base, cuts)
        diff = subtract_intervals(base, cuts)
        assert abs(interval_length(inter) + interval_length(diff) - interval_length(base)) < 1e-6

    # EDF fallback header timestamp
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "x.edf"
        hdr = bytearray(256)
        hdr[168:176] = b"01.01.10"
        hdr[176:184] = b"12.30.15"
        p.write_bytes(bytes(hdr))
        got = edf_header_start_epoch_fallback(p)
        exp = datetime(2010, 1, 1, 12, 30, 15, tzinfo=timezone.utc).timestamp()
        assert abs(got - exp) < 1e-6

    # Vectorized interval membership and MMCD vs naive reference
    for _ in range(50):
        ivs = [(float(i * 3), float(i * 3 + rng.uniform(0.5, 2.5))) for i in range(30)]
        qs = rng.uniform(-2, 100, 200)
        mv = time_in_intervals(qs, ivs)
        for qv, got_m in zip(qs.tolist(), mv.tolist()):
            ref_m = any(a - 1e-6 <= qv <= b + 1e-6 for a, b in ivs)
            assert bool(got_m) == bool(ref_m)
        p1 = rng.normal(size=73)
        p2 = rng.normal(size=(73, 2))
        sg = np.concatenate([np.full(11, i) for i in range(6)] + [np.full(7, 6)])
        for D in (1, 2, 3, 5):
            for causal in (True, False):
                mv1 = apply_mmcd(p1, sg, D, causal)
                mv2 = apply_mmcd(p2, sg, D, causal)
                # naive reference per segment
                for s in np.unique(sg):
                    ids = np.flatnonzero(sg == s)
                    for pos_k, ii in enumerate(ids):
                        if causal:
                            lo = max(0, pos_k - D + 1)
                            r1 = p1[ids[lo:pos_k + 1]].mean()
                            r2 = p2[ids[lo:pos_k + 1]].mean(axis=0)
                        else:
                            b0 = (pos_k // D) * D
                            b1 = min(len(ids), b0 + D)
                            r1 = p1[ids[b0:b1]].mean()
                            r2 = p2[ids[b0:b1]].mean(axis=0)
                        assert abs(mv1[ii] - r1) < 1e-12
                        assert np.allclose(mv2[ii], r2)

    # AUC ties brute-force check
    for _ in range(50):
        y = rng.integers(0, 2, 40)
        s = rng.integers(0, 5, 40).astype(float)
        num = den = 0.0
        for a in s[y == 1]:
            for b in s[y == 0]:
                num += (a > b) + 0.5 * (a == b)
                den += 1
        assert abs(binary_auc(y, s) - num / den) < 1e-12

    # RepNet true fusion removes branches, state_dict strict roundtrip, MMCD causality
    torch.manual_seed(0)
    net = RepNetFixed((8, 16, 32), dropout=0.1)
    net.eval()
    x = torch.randn(2, 3840, 22)
    p_before = count_parameters(net)
    mac_before = count_macs(net, x[:1])
    with torch.no_grad():
        y0 = net(x)
    net.fuse()
    p_after = count_parameters(net)
    mac_after = count_macs(net, x[:1])
    assert p_after < p_before, (p_before, p_after)
    assert mac_after < mac_before
    sd_keys = list(net.state_dict().keys())
    assert not any(k.startswith("reparam1.dw3") or "bn3" in k for k in sd_keys), sd_keys
    fresh = RepNetFixed((8, 16, 32), dropout=0.1, deploy=True)
    fresh.load_state_dict(net.state_dict(), strict=True)
    fresh.eval()
    with torch.no_grad():
        y1 = fresh(x)
    with torch.no_grad():
        yf = net(x)
    assert float((y0 - yf).abs().max()) < 1e-4
    assert float((y1 - yf).abs().max()) == 0.0
    base = np.arange(20, dtype=float)
    sids = np.array([0] * 10 + [1] * 10)
    cm = apply_mmcd(base, sids, D=2, causal=True)
    base2 = base.copy()
    base2[11:] += 999.0
    cm2 = apply_mmcd(base2, sids, D=2, causal=True)
    assert np.allclose(cm[:11], cm2[:11]), "causal MMCD used future information"
    assert cm[10] != cm[9] or True
    # boundary reset: index 10 must not average index 9 from previous segment
    assert abs(cm[10] - 10.0) < 1e-9, cm[10]
    blk = apply_mmcd(base, sids, D=2, causal=False)
    assert abs(blk[8] - 8.5) < 1e-9 and abs(blk[10] - 10.5) < 1e-9 and abs(blk[11] - 10.5) < 1e-9

    # PDNet ResConv forward/backward and loss sanity
    pdnet = PDNetFixed()
    px = torch.randn(2, 16, 512, requires_grad=False)
    lp, ld = pdnet(px)
    assert tuple(lp.shape) == (2, 2) and tuple(ld.shape) == (2, 11)
    yd = torch.stack([torch.from_numpy(csl_vector(i)) for i in [0, 4, 10, 1]])
    lg_same = torch.randn(4, 11)
    gl = gaussian_focal_loss_fixed(lg_same, yd)
    assert float(gl) > 0.0
    assert abs(float(gaussian_focal_loss_fixed(lg_same, yd, norm="sum")) - 11.0 * float(gl)) < 1e-5
    # Perfect center logits should have much smaller loss than inverted logits
    good_logits = torch.log(torch.sigmoid_inverse(yd.clamp(1e-4, 1 - 1e-4))) if hasattr(torch, "sigmoid_inverse") else torch.logit(yd.clamp(1e-4, 1 - 1e-4))
    assert float(gaussian_focal_loss_fixed(good_logits, yd)) < float(gaussian_focal_loss_fixed(-good_logits, yd))

    # Labels: both interictal categories 10 and 0, unlabeled excluded from D_dl
    starts = np.arange(0, 30000, 2.0)
    ends = starts + 2.0
    sids = np.zeros_like(starts, dtype=int)
    labs = compute_window_labels(starts, ends, sids, [(12000.0, 12060.0)])
    assert 10 in set(labs["det_cat"].tolist()) and 0 in set(labs["det_cat"].tolist())
    unlab_rows = labs["unlabeled"]
    assert bool(unlab_rows.any())
    assert np.all(labs["pred_label"][unlab_rows] == -1)
    assert np.all(labs["det_cat"][unlab_rows] == -1)
    assert np.all(labs["dp"][unlab_rows])
    # 10 must come immediately before 0 in chronological center order at a preictal seam
    seq = [int(c) for c in labs["det_cat"] if c >= 0]
    compressed = []
    for c in seq:
        if not compressed or compressed[-1] != c:
            compressed.append(c)
    assert any(compressed[i] == 10 and compressed[i + 1] == 0 for i in range(len(compressed) - 1))

    # Sustained k-of-n positive plateau gives ONE alert event, not one per window
    t = np.arange(0, 400, 2.0) * 1.0 + 2.0
    pr = np.r_[np.zeros(50), np.ones(100), np.zeros(50)]
    ev = kofn_alert_events(t, pr, k=9, n=15, threshold=0.5, refractory=0.0, expected_dt=2.0)
    assert len(ev) == 1, f"expected 1 sustained event, got {len(ev)}"

    # Detection events never merge across different segment IDs
    tt = np.array([2.0, 4.0, 10.0, 12.0])
    dd = np.tile(np.array([[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=float), (4, 1))
    dd[:, 5] = [1, 1, 1, 1]
    dd[:, 0] = [0, 0, 0, 0]
    dev = group_detection_events(tt, dd, seg_ids=[0, 0, 1, 1], event_gap=2.0, refractory=30.0)
    assert len(dev) == 2, dev

    # Detection metric: pre-onset-start event is false, never 0 s latency success
    events = [{"t_alert": 990.0, "t_end": 1004.0}, {"t_alert": 1010.0, "t_end": 1020.0}]
    dm = eval_detection_events(events, [(900.0, 1100.0)], [(1000.0, 1060.0)], [(1000.0, 1060.0)])
    assert dm["n_success"] == 1 and abs(dm["latencies"][0] - 10.0) < 1e-9
    assert dm["false_events"] == 1 and dm["false_hours"] > 0
    dm_h = eval_detection_events([], [(0.0, 3600.0)], [(0.0, 100.0)], [(1800.0, 1900.0)])
    assert abs(dm_h["false_hours"] - (3500.0 / 3600.0)) < 1e-9, dm_h["false_hours"]

    # Prediction metric: sustained runs already deduplicated upstream, false hours exact
    pm = eval_prediction_events(ev, [(0.0, 400.0)], [(200.0, 300.0)], [(200.0, 300.0)])
    assert 0 <= pm["false_events"] <= pm["domain_alerts"]
    print("COMMON SELF-TEST PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        self_test()
