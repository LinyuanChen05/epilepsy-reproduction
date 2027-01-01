#!/usr/bin/env python
"""Cache CHB-MIT EEG and build a seizure-prediction window index.

30 s windows / 5 s step. Pre-ictal: [onset - 30 min, onset - 5 min).
Inter-ictal: fully outside [onset - 4 h, offset + 4 h] of every seizure.
Pseudo-prospective holdout starts at (first test seizure onset - SOP):
inter-ictal blocks before it are split train/val (85/15), everything
after it is test. Ambiguous windows are dropped.
"""
import argparse
import json
import re
import warnings
from pathlib import Path

import mne
import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

FS = 128
WIN_SEC = 30
STEP_SEC = 5
SOP_SEC = 30 * 60
SPH_SEC = 5 * 60
EXCL_SEC = 4 * 3600

CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]


def parse_summary(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks = {}
    pattern = re.compile(r"File Name:\s*(\S+\.edf)(.*?)(?=^File Name:|\Z)", re.S | re.M)
    for match in pattern.finditer(text):
        name, body = match.group(1), match.group(2)
        starts = [int(x) for x in re.findall(
            r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)\s*seconds", body)]
        ends = [int(x) for x in re.findall(
            r"Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)\s*seconds", body)]
        if len(starts) != len(ends):
            raise ValueError(f"{name}: {len(starts)} starts vs {len(ends)} ends")
        blocks[name] = list(zip(starts, ends))
    return blocks


def select_channels(raw):
    indices, missing = [], []
    for name in CHANNELS:
        for candidate in (name, f"{name}-0", f"{name}-1"):
            if candidate in raw.ch_names:
                indices.append(raw.ch_names.index(candidate))
                break
        else:
            missing.append(name)
    if missing:
        raise RuntimeError(f"missing channels: {missing}")
    raw.pick(indices)


def preprocess(edf_path):
    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")
    select_channels(raw)
    raw.resample(FS, verbose="ERROR")
    raw.notch_filter([60.0], verbose="ERROR")
    raw.filter(0.5, 45.0, fir_design="firwin", verbose="ERROR")
    return (raw.get_data() * 1e6).astype(np.float32)


def process_patient(base, patient, out_root, limit, overwrite):
    patient_dir = base / patient
    summary = patient_dir / f"{patient}-summary.txt"
    if not summary.exists():
        raise FileNotFoundError(summary)
    seizures_by_file = parse_summary(summary)
    edfs = sorted(patient_dir.glob("*.edf"))
    if not edfs:
        raise FileNotFoundError(f"no EDF files in {patient_dir}")
    if limit:
        edfs = edfs[:limit]
    out_dir = out_root / patient
    out_dir.mkdir(parents=True, exist_ok=True)

    files, offset = [], 0.0
    for i, edf in enumerate(edfs, 1):
        cache = out_dir / f"{edf.stem}.npy"
        if cache.exists() and not overwrite:
            n_samples = int(np.load(cache, mmap_mode="r").shape[1])
        else:
            data = preprocess(edf)
            np.save(cache, data)
            n_samples = int(data.shape[1])
        duration = n_samples / FS
        seizures = [(max(0.0, float(s)), min(duration, float(e)))
                    for s, e in seizures_by_file.get(edf.name, [])]
        files.append({
            "file": edf.name,
            "offset": offset,
            "duration": duration,
            "seizures": seizures,
        })
        offset += duration
        print(f"[{patient}] {i:>2}/{len(edfs)}  {edf.name}  "
              f"{duration / 60:6.1f} min  sz={len(seizures)}", flush=True)

    meta = {
        "patient": patient,
        "fs": FS,
        "channels": CHANNELS,
        "win_sec": WIN_SEC,
        "step_sec": STEP_SEC,
        "sop_sec": SOP_SEC,
        "sph_sec": SPH_SEC,
        "excl_sec": EXCL_SEC,
        "files": files,
        "total_duration": offset,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def assign_seizure_splits(n):
    if n < 3:
        return None
    test_n = max(1, int(round(0.25 * n)))
    val_n = max(1, int(round(0.15 * n)))
    train_n = n - test_n - val_n
    if train_n < 1:
        return None
    return [0] * train_n + [1] * val_n + [2] * test_n


def interictal_zones(seizures, total):
    zones, previous = [], 0.0
    for start, end in seizures:
        if start - EXCL_SEC > previous:
            zones.append((previous, start - EXCL_SEC))
        previous = max(previous, end + EXCL_SEC)
    if total > previous:
        zones.append((previous, total))
    return zones


def block_split_lookup(zones, block_sec=600, seed=42,
                       proportions=(0.70, 0.15, 0.15)):
    blocks = []
    for start, end in zones:
        while start < end:
            block_end = min(start + block_sec, end)
            blocks.append((start, block_end))
            start = block_end

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(blocks))
    total = sum(end - start for start, end in blocks)
    first = proportions[0] * total
    first_two = (proportions[0] + proportions[1]) * total
    split_ids = {}
    elapsed = 0.0
    for index in order:
        start, end = blocks[index]
        if elapsed < first:
            split_ids[index] = 0
        elif elapsed < first_two:
            split_ids[index] = 1
        else:
            split_ids[index] = 2
        elapsed += end - start

    tagged = sorted((s, e, split_ids[i]) for i, (s, e) in enumerate(blocks))

    def lookup(t):
        for start, end, split_id in tagged:
            if start <= t < end:
                return split_id
        return 2

    return lookup, total


def build_index(meta, out_dir):
    files = meta["files"]
    seizures = sorted(
        (f["offset"] + s, f["offset"] + e)
        for f in files for s, e in f["seizures"]
    )
    split_ids = assign_seizure_splits(len(seizures))
    zones = interictal_zones(seizures, meta["total_duration"])

    holdout_start = None
    if split_ids is not None and 2 in split_ids:
        holdout_start = seizures[split_ids.index(2)][0] - SOP_SEC

    if holdout_start is None:
        split_lookup, interictal_total = block_split_lookup(zones)
    else:
        pre_zones = [(a, b) for a, b in zones if b <= holdout_start]
        post_zones = [(a, b) for a, b in zones if a >= holdout_start]
        pre_split, pre_total = block_split_lookup(
            pre_zones, proportions=(0.85, 0.15, 0.0))
        post_split, post_total = block_split_lookup(
            post_zones, proportions=(0.0, 0.0, 1.0))

        def split_lookup(t):
            if t < holdout_start:
                return pre_split(t) if pre_total > 0 else -1
            return 2 if post_total > 0 else -1

        interictal_total = pre_total + post_total

    rows = []
    for file_idx, f in enumerate(files):
        n_samples = int(round(f["duration"] * FS))
        win = WIN_SEC * FS
        step = STEP_SEC * FS
        for start in range(0, n_samples - win + 1, step):
            t = f["offset"] + start / FS
            end = t + WIN_SEC
            label, split_id = -1, -1
            if split_ids is not None:
                for i, (s, _) in enumerate(seizures):
                    if s - SOP_SEC <= t < s - SPH_SEC:
                        label, split_id = 1, split_ids[i]
                        break
            if label < 0:
                pure = True
                for s, e in seizures:
                    if end > s - EXCL_SEC and t < e + EXCL_SEC:
                        pure = False
                        break
                if pure:
                    label = 0
                    split_id = (split_lookup(t)
                                if split_ids is not None and interictal_total > 0 else -1)
            if label < 0:
                continue
            rows.append((file_idx, start, int(round(t)), label, split_id))

    windows = np.asarray(rows, dtype=np.int64).reshape(-1, 5)
    np.savez_compressed(out_dir / "index.npz", windows=windows)
    meta["n_windows"] = int(windows.shape[0])
    meta["n_positive"] = int((windows[:, 3] == 1).sum()) if len(windows) else 0
    meta["seizure_splits"] = None if split_ids is None else [int(x) for x in split_ids]
    meta["split_block_sec"] = 600
    meta["split_seed"] = 42
    meta["holdout_start"] = None if holdout_start is None else float(holdout_start)
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return windows, seizures, split_ids


def print_stats(meta, windows, seizures, split_ids):
    print("\n===== summary =====")
    print(f"duration: {meta['total_duration'] / 3600:.2f} h | "
          f"seizures: {len(seizures)} | windows: {len(windows)}")
    if meta.get("holdout_start") is not None:
        print(f"holdout start: {meta['holdout_start'] / 3600:.2f} h "
              f"(pseudo-prospective test)")
    if len(windows) == 0:
        print("no windows built")
        return
    n_pos = int((windows[:, 3] == 1).sum())
    n_neg = int((windows[:, 3] == 0).sum())
    print(f"positive: {n_pos} | negative: {n_neg}")
    names = {0: "train", 1: "val", 2: "test", -1: "unassigned"}
    for split_id in (0, 1, 2, -1):
        mask = windows[:, 4] == split_id
        if not mask.any():
            continue
        p = int(((windows[:, 3] == 1) & mask).sum())
        n = int(((windows[:, 3] == 0) & mask).sum())
        print(f"{names[split_id]:>10}: pos={p:>6}  neg={n:>6}")
        if split_id >= 0 and (p == 0 or n == 0):
            missing = "positive" if p == 0 else "negative"
            print(f"  WARNING: {names[split_id]} has no {missing} windows")
    if split_ids is not None:
        for split_id in (0, 1, 2):
            count = sum(1 for x in split_ids if x == split_id)
            print(f"seizures {names[split_id]}: {count}")


def plot_examples(meta, windows, out_dir, per_class=3):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"plot skipped: {exc}")
        return

    rng = np.random.default_rng(0)
    chosen = []
    for label, title in ((1, "pre-ictal"), (0, "inter-ictal")):
        subset = windows[windows[:, 3] == label]
        if len(subset) == 0:
            continue
        picks = rng.choice(len(subset), size=min(per_class, len(subset)), replace=False)
        chosen.extend((subset[i], title) for i in picks)
    if not chosen:
        return

    fig, axes = plt.subplots(len(chosen), 1, figsize=(10, 1.7 * len(chosen)), squeeze=False)
    split_names = {0: "train", 1: "val", 2: "test", -1: "none"}
    for ax, (row, title) in zip(axes[:, 0], chosen):
        file_idx, start, t, _, split_id = (int(x) for x in row)
        fname = meta["files"][file_idx]["file"]
        data = np.load(out_dir / f"{Path(fname).stem}.npy", mmap_mode="r")
        segment = np.asarray(data[0, start:start + WIN_SEC * FS], dtype=np.float32)
        segment = (segment - segment.mean()) / (segment.std() + 1e-6)
        ax.plot(np.arange(len(segment)) / FS, segment, linewidth=0.7)
        ax.set_title(
            f"{title} | {fname} | t={t / 3600:.2f} h | "
            f"split={split_names.get(split_id, '?')}",
            fontsize=8,
        )
        ax.set_xlim(0, WIN_SEC)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    out_path = out_dir / "examples.png"
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    print(f"examples saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--patients", default="chb01",
                        help="comma separated, e.g. chb01,chb02")
    parser.add_argument("--base", default=str(Path.home() / "chb-mit"))
    parser.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy"))
    parser.add_argument("--limit-files", type=int, default=None,
                        help="only process the first N EDFs (smoke test)")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    base = Path(args.base).expanduser()
    out_root = Path(args.out).expanduser()
    for patient in [p.strip() for p in args.patients.split(",") if p.strip()]:
        print(f"\n===== {patient} =====")
        try:
            meta = process_patient(base, patient, out_root,
                                   args.limit_files, args.overwrite)
            out_dir = out_root / patient
            windows, seizures, split_ids = build_index(meta, out_dir)
            print_stats(meta, windows, seizures, split_ids)
            if args.plot:
                plot_examples(meta, windows, out_dir)
        except Exception as exc:
            print(f"[{patient}] FAILED: {exc}")
    print("\ndone")


if __name__ == "__main__":
    main()
