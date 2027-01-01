#!/usr/bin/env python
"""Causal-MMCD single-EDF inference (new script; original repnet_infer.py unchanged).

The checkpoint is produced by repnet_train_final.py.  All 15 s windows
of the EDF are scored with MCD/MMCD; alarms are produced with the saved
k-of-n and threshold metadata.  This is an offline single-file inference
tool, not a real-time streaming service.
"""
import argparse
import json
from pathlib import Path

import mne
import numpy as np
import torch
import torch.nn.functional as F

from repro_data import REPNET_CHANNELS, pick_channels
from repnet_full import RepNet, postprocess


def infer(checkpoint, edf, device, threshold=None, causal_mmcd=True):
    ckpt = torch.load(checkpoint, map_location=device)
    model = RepNet(tuple(ckpt["widths"])).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.fuse()
    model.eval()

    raw = mne.io.read_raw_edf(str(edf), preload=True, verbose="ERROR")
    pick_channels(raw, REPNET_CHANNELS)
    # Training cache is uV * 10 in int16; /10 gives uV.  Here data is uV.
    data = (raw.get_data() * 1e6).astype(np.float32)
    fs = int(round(raw.info["sfreq"]))
    win = fs * int(ckpt.get("win_sec", 15))
    step = win
    starts = list(range(0, max(0, data.shape[1] - win + 1), step))
    if not starts:
        raise SystemExit("EDF is shorter than one 15 s window")

    T = int(ckpt.get("mcd_t", 5))
    D = int(ckpt.get("mmcd_d", 2))
    base, mcd = [], []
    with torch.no_grad():
        for start in starts:
            x = data[:, start:start + win].T
            xb = torch.from_numpy(x).unsqueeze(0).to(device)
            base.append(F.softmax(model(xb), dim=1)[:, 1].item())
    # MC Dropout: keep dropout active only for the stochastic passes.
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()
    with torch.no_grad():
        for start in starts:
            x = data[:, start:start + win].T
            xb = torch.from_numpy(x).unsqueeze(0).to(device)
            acc = 0.0
            for _ in range(T):
                acc = acc + F.softmax(model(xb), dim=1)[:, 1]
            mcd.append((acc / T).item())
    model.eval()
    base = np.asarray(base, dtype=np.float32)
    mcd = np.asarray(mcd, dtype=np.float32)
    mmcd = mcd.copy()
    if causal_mmcd:
        for i in range(len(mmcd)):
            lo = max(0, i - D + 1)
            mmcd[i] = mcd[lo:i + 1].mean()
    else:
        for i in range(0, len(mmcd), D):
            j = min(i + D, len(mmcd))
            mmcd[i:j] = mmcd[i:j].mean()

    times = np.asarray([(start + win) / fs for start in starts])
    thr = float(ckpt.get("pred_threshold", 0.1)
                if threshold is None else threshold)
    k = int(ckpt.get("k", 8))
    n = int(ckpt.get("n", 10))
    alarms = postprocess(times, mmcd, k=k, n=n, threshold=thr)
    return {
        "edf": str(edf),
        "patient": ckpt.get("patient"),
        "windows": len(starts),
        "threshold": thr,
        "k": k,
        "n": n,
        "alarms": [float(t) for t in alarms],
        "base": base.tolist(),
        "mcd": mcd.tolist(),
        "mmcd": mmcd.tolist(),
        "causal_mmcd": bool(causal_mmcd),
        "times": times.tolist(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--edf", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("repnet_infer_result.json"))
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--noncausal-mmcd", action="store_true",
                    help="legacy offline block averaging (not deployment-consistent)")
    ap.add_argument("--gpu", type=int, default=0)
    args = ap.parse_args()

    device = (torch.device(f"cuda:{args.gpu}")
              if torch.cuda.is_available() else torch.device("cpu"))
    result = infer(args.checkpoint, args.edf, device, args.threshold,
                   causal_mmcd=not args.noncausal_mmcd)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"patient={result['patient']} windows={result['windows']} "
          f"alarms={len(result['alarms'])} threshold={result['threshold']}")
    print("alarm_times_sec:", result["alarms"][:20])
    print("saved:", args.out)


if __name__ == "__main__":
    main()
