#!/usr/bin/env python
"""Build 256 Hz caches, including --no-filter PDNet ablation (new script; original repro_data.py unchanged).

RepNet: 22 unique CHB-MIT channels, raw EEG, 256 Hz.
PDNet:  16 channels, 0.5-45 Hz 10th-order Butterworth, 256 Hz.
Windows are generated later from these caches; no 128 Hz resampling.
"""
import argparse
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import mne
import numpy as np

warnings.filterwarnings("ignore", category=RuntimeWarning)

FS = 256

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


def parse_summary(path):
    import re
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks = {}
    pattern = re.compile(r"File Name:\s*(\S+\.edf)(.*?)(?=^File Name:|\Z)",
                         re.S | re.M)
    for match in pattern.finditer(text):
        name, body = match.group(1), match.group(2)
        starts = [int(x) for x in re.findall(
            r"Seizure(?:\s+\d+)?\s+Start Time:\s*(\d+)\s*seconds", body)]
        ends = [int(x) for x in re.findall(
            r"Seizure(?:\s+\d+)?\s+End Time:\s*(\d+)\s*seconds", body)]
        if len(starts) != len(ends):
            raise ValueError(f"{name}: start/end count mismatch")
        blocks[name] = list(zip(starts, ends))
    return blocks


def pick_channels(raw, channels):
    names = raw.ch_names
    indices, missing = [], []
    for name in channels:
        for candidate in (name, f"{name}-0", f"{name}-1"):
            if candidate in names:
                indices.append(names.index(candidate))
                break
        else:
            missing.append(name)
    if missing:
        raise RuntimeError(f"missing channels: {missing}")
    raw.pick(indices)


def preprocess_edf(edf, channels, filter_eeg):
    raw = mne.io.read_raw_edf(str(edf), preload=True, verbose="ERROR")
    pick_channels(raw, channels)
    if filter_eeg:
        raw.filter(0.5, 45.0, method="iir",
                   iir_params={"order": 10, "ftype": "butter"},
                   verbose="ERROR")
    return (raw.get_data() * 1e6).astype(np.float32)


def process_one(task):
    edf_str, channels, filter_eeg, scale, outdir_str, overwrite = task
    edf = Path(edf_str)
    outdir = Path(outdir_str)
    cache = outdir / f"{edf.stem}.npy"
    try:
        if cache.exists() and not overwrite:
            try:
                n_samples = int(np.load(cache, mmap_mode="r").shape[1])
            except Exception:
                cache.unlink(missing_ok=True)
                n_samples = None
        else:
            n_samples = None
        if n_samples is None:
            data = preprocess_edf(edf, channels, filter_eeg)
            data_i16 = np.clip(data * scale, -32768, 32767).astype(np.int16)
            np.save(cache, data_i16)
            n_samples = int(data_i16.shape[1])
        return {"file": edf.name, "duration": n_samples / FS, "error": None}
    except Exception as exc:
        return {"file": edf.name, "duration": None, "error": repr(exc)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", choices=("repnet", "pdnet"), required=True)
    parser.add_argument("--patients", default="all",
                        help="comma separated names, or 'all' for every chbXX with a summary")
    parser.add_argument("--base", default=str(Path.home() / "chb-mit"))
    parser.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_repro_full"))
    parser.add_argument("--scale", type=float, default=10.0,
                        help="int16 counts per microvolt")
    parser.add_argument("--workers", type=int, default=16,
                        help="parallel EDF workers; 16 is a good default on this server")
    parser.add_argument("--limit-files", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-filter", action="store_true",
                        help="PDNet ablation: keep 16 channels/2 s windows but skip 0.5-45 Hz filtering")
    args = parser.parse_args()

    channels = REPNET_CHANNELS if args.paper == "repnet" else PDNET_CHANNELS
    filter_eeg = args.paper == "pdnet" and not args.no_filter
    base = Path(args.base).expanduser()
    out_root = Path(args.out).expanduser() / args.paper

    if args.patients.strip().lower() == "all":
        patient_names = sorted(
            p.name for p in base.iterdir()
            if p.is_dir() and (p / f"{p.name}-summary.txt").exists())
    else:
        patient_names = [p.strip() for p in args.patients.split(",") if p.strip()]

    for patient in patient_names:
        pdir = base / patient
        summary = pdir / f"{patient}-summary.txt"
        if not summary.exists():
            print(f"[{patient}] skip: no summary")
            continue
        seizures_by_file = parse_summary(summary)
        edfs = sorted(pdir.glob("*.edf"))
        if args.limit_files:
            edfs = edfs[:args.limit_files]
        outdir = out_root / patient
        outdir.mkdir(parents=True, exist_ok=True)

        files, offset = [], 0.0
        tasks = [(str(edf), channels, filter_eeg, args.scale,
                  str(outdir), args.overwrite) for edf in edfs]
        workers = max(1, min(args.workers, len(tasks))) if tasks else 1
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for i, result in enumerate(
                    executor.map(process_one, tasks, chunksize=1), 1):
                name = result["file"]
                duration = result["duration"]
                error = result["error"]
                if error is not None:
                    print(f"[{patient}] {i:>2}/{len(edfs)} {name} "
                          f"FAILED: {error}", flush=True)
                    continue
                sz = [(max(0.0, float(s)), min(duration, float(e)))
                      for s, e in seizures_by_file.get(name, [])]
                files.append({
                    "file": name,
                    "offset": offset,
                    "duration": duration,
                    "seizures": sz,
                })
                offset += duration
                print(f"[{patient}] {i:>2}/{len(edfs)} {name} "
                      f"{duration/60:6.1f} min sz={len(sz)}", flush=True)

        meta = {
            "paper": args.paper,
            "patient": patient,
            "fs": FS,
            "channels": channels,
            "filter": "0.5-45 Hz 10th-order Butterworth" if filter_eeg else "none",
            "dtype": "int16",
            "scale": args.scale,
            "files": files,
            "total_duration": offset,
        }
        (outdir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[{patient}] saved meta, {offset/3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
