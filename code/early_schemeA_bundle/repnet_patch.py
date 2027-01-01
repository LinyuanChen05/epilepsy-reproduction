#!/usr/bin/env python
"""Zero-fill the four missing temporal channels for RepNet files.

The 22-channel RepNet cache uses files that contain the 18 common bipolar
channels but lack P7-T7, T7-FT9, FT9-FT10 and FT10-T8.  For a full
18-patient reproduction those files are kept, with the four missing
channels zero-filled.  Existing complete caches are reused.
"""
import json
import math
import os
import sys
from pathlib import Path

import mne
import numpy as np

sys.path.insert(0, os.path.expanduser("~/code/epilepsy"))
from repro_data import parse_summary

FS = 256
SCALE = 10.0
CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
    "P7-T7", "T7-FT9", "FT9-FT10", "FT10-T8",
]
PATIENTS = ["chb13", "chb16", "chb17", "chb18", "chb19"]


def find_index(names, ch):
    for cand in (ch, f"{ch}-0", f"{ch}-1"):
        if cand in names:
            return names.index(cand)
    return None


def load_padded(edf):
    raw = mne.io.read_raw_edf(str(edf), preload=True, verbose="ERROR")
    names = raw.ch_names
    idx = [find_index(names, c) for c in CHANNELS]
    missing = [c for c, i in zip(CHANNELS, idx) if i is None]
    avail = [i for i in idx if i is not None]
    if not avail:
        raise RuntimeError("no requested channels present")
    data = raw.get_data(picks=avail) * 1e6
    out = np.zeros((len(CHANNELS), data.shape[1]), dtype=np.float32)
    j = 0
    for k, i in enumerate(idx):
        if i is not None:
            out[k] = data[j]
            j += 1
    return out, missing


def main():
    base = Path.home() / "chb-mit"
    root = Path.home() / "simulation" / "epilepsy_repro_full" / "repnet"
    for p in PATIENTS:
        pdir = base / p
        outdir = root / p
        outdir.mkdir(parents=True, exist_ok=True)
        seizures = parse_summary(pdir / f"{p}-summary.txt")
        files, offset = [], 0.0
        kept = patched = failed = 0
        for edf in sorted(pdir.glob("*.edf")):
            cache = outdir / f"{edf.stem}.npy"
            action = None
            padded = []
            try:
                if cache.exists():
                    try:
                        arr = np.load(cache, mmap_mode="r")
                        if arr.ndim == 2 and arr.shape[0] == len(CHANNELS):
                            n = int(arr.shape[1])
                            action = "kept"
                        else:
                            cache.unlink(missing_ok=True)
                    except Exception:
                        cache.unlink(missing_ok=True)
                if action is None:
                    data, padded = load_padded(edf)
                    data_i16 = np.clip(data * SCALE, -32768, 32767).astype(np.int16)
                    np.save(cache, data_i16)
                    n = int(data_i16.shape[1])
                    action = "patched"
                duration = n / FS
                sz = [(max(0.0, float(s)), min(duration, float(e)))
                      for s, e in seizures.get(edf.name, [])]
                entry = {"file": edf.name, "offset": offset,
                         "duration": duration, "seizures": sz}
                if padded:
                    entry["padded_channels"] = padded
                files.append(entry)
                offset += duration
                if action == "kept":
                    kept += 1
                else:
                    patched += 1
            except Exception as exc:
                failed += 1
                print(f"[{p}] {edf.name} FAILED: {exc!r}")
        meta = {
            "paper": "repnet", "patient": p, "fs": FS,
            "channels": CHANNELS, "filter": "none",
            "dtype": "int16", "scale": SCALE,
            "missing_policy": "zero-pad 4 temporal channels when absent",
            "files": files, "total_duration": offset,
        }
        (outdir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[{p}] files={len(files)} kept={kept} patched={patched} "
              f"failed={failed} hours={offset/3600:.2f}")


if __name__ == "__main__":
    main()
