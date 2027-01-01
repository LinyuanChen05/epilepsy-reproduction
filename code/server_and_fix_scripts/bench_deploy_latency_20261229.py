#!/usr/bin/env python
"""Standalone inference latency / throughput / reparameterization benchmark.

Run on server AFTER GPU training jobs finish so timing is uncontended.
Loads formal PDNet and RepNet clean checkpoints (strict=True), measures RepNet
unfused vs clean fused inference on both GPU (CUDA sync) and CPU, verifies max
probability difference, and writes a compact review zip. New script; touches nothing else.
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from fix_common_20261229 import (
    PDNetFixed, RepNetFixed, safe_torch_load, count_parameters, count_macs,
    atomic_write_json, atomic_write_text, make_zip, publish_review,
)
from fix_repnet_loso_20261229 import fuse_model_clean_copy


def sync_if_cuda(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class _PredBranch(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.pred(self.model.shared(x))


class _DetBranch(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model.det(self.model.shared(x))


def bench_forward(model, x, device, warmup=30, iters=150):
    model.eval()
    times = []
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        sync_if_cuda(device)
        for _ in range(iters):
            t0 = time.perf_counter()
            _ = model(x)
            sync_if_cuda(device)
            times.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times, dtype=np.float64)
    b = int(x.shape[0])
    return {
        "batch": b, "warmup": int(warmup), "iters": int(iters),
        "median_ms_per_batch": float(np.median(arr)),
        "mean_ms_per_batch": float(arr.mean()),
        "p95_ms_per_batch": float(np.percentile(arr, 95)),
        "median_ms_per_window": float(np.median(arr) / b),
        "throughput_windows_per_s": float(1000.0 * b / np.median(arr)),
    }


def bench_pdnet(ckpt_path, gpu_idx, warmup, iters):
    device = torch.device(f"cuda:{gpu_idx}" if torch.cuda.is_available() else "cpu")
    ck = safe_torch_load(ckpt_path, map_location=device)
    if ck.get("model_kind") != "pdnet_fixed_resconv_v1":
        raise SystemExit(f"unexpected pdnet model_kind: {ck.get('model_kind')}")
    m = PDNetFixed(group_count=int(ck["group_count"]), dropout=float(ck["dropout"])).to(device)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval()
    probe = torch.randn(1, 16, 512, device=device)
    with torch.no_grad():
        f = m.shared(probe)
    macs = {
        "shared_macs": count_macs(m.shared, probe),
        "pred_head_macs": count_macs(m.pred, f),
        "det_head_macs": count_macs(m.det, f),
    }
    macs["shared_plus_pred_macs"] = macs["shared_macs"] + macs["pred_head_macs"]
    macs["shared_plus_det_macs"] = macs["shared_macs"] + macs["det_head_macs"]
    out = {"checkpoint": str(ckpt_path), "device": str(device), "params_total": count_parameters(m), "macs": macs}
    for dev_name, dev in (("gpu", device), ("cpu", torch.device("cpu"))):
        m.to(dev)
        mp = _PredBranch(m).to(dev).eval()
        md = _DetBranch(m).to(dev).eval()
        x1 = torch.randn(1, 16, 512, device=dev)
        xb = torch.randn(64, 16, 512, device=dev)
        it_cpu = min(iters, 30) if dev_name == "cpu" else iters
        wu_cpu = min(warmup, 10) if dev_name == "cpu" else warmup
        out[f"{dev_name}_branch_inference"] = {
            "pred_branch_batch1": bench_forward(mp, x1, dev, wu_cpu, it_cpu),
            "pred_branch_batch64": bench_forward(mp, xb, dev, wu_cpu, it_cpu),
            "det_branch_batch1": bench_forward(md, x1, dev, wu_cpu, it_cpu),
            "det_branch_batch64": bench_forward(md, xb, dev, wu_cpu, it_cpu),
        }
        m.to(device)
    return out


def bench_repnet(ckpt_path, gpu_idx, warmup, iters):
    device = torch.device(f"cuda:{gpu_idx}" if torch.cuda.is_available() else "cpu")
    ck = safe_torch_load(ckpt_path, map_location=device)
    if ck.get("model_kind") != "repnet_fixed_clean_v1":
        raise SystemExit(f"unexpected repnet model_kind: {ck.get('model_kind')}")
    widths = tuple(int(x) for x in ck["widths"])
    m = RepNetFixed(widths=widths, dropout=float(ck["dropout"])).to(device)
    m.load_state_dict(ck["state_dict"], strict=True)
    m.eval()
    mf = fuse_model_clean_copy(m)
    # Check clean branch removal on fused model.
    for bn in ("reparam1", "reparam2", "reparam3"):
        blk = getattr(mf, bn)
        assert blk.dw3 is None and blk.bn3 is None and blk.dw5 is None and blk.bn5 is None

    p1 = torch.randn(1, 3840, 22, device=device)
    p2 = torch.randn(64, 3840, 22, device=device)
    out = {
        "checkpoint": str(ckpt_path),
        "params_unfused": count_parameters(m), "params_fused": count_parameters(mf),
        "params_removed": count_parameters(m) - count_parameters(mf),
        "macs_unfused": count_macs(m, p1), "macs_fused": count_macs(mf, p1),
        "paper_table_vi_vii_reference": {"params_m": 0.163, "madds_g": 0.030},
    }
    for dev_name, dev in (("gpu", device), ("cpu", torch.device("cpu"))):
        mu = RepNetFixed(widths=widths, dropout=float(ck["dropout"])).to(dev)
        mu.load_state_dict(ck["state_dict"], strict=True)
        mu.eval()
        mfu = fuse_model_clean_copy(mu)
        r = {}
        for b in (1, 64):
            xb = torch.randn(b, 3840, 22, device=dev)
            with torch.no_grad():
                pu = torch.softmax(mu(xb), dim=1)
                pf = torch.softmax(mfu(xb), dim=1)
            max_diff = float((pu - pf).abs().max())
            wu_cpu = min(warmup, 10) if dev_name == "cpu" else warmup
            it_cpu = min(iters, 30) if dev_name == "cpu" else iters
            bu = bench_forward(mu, xb, dev, wu_cpu, it_cpu)
            bf = bench_forward(mfu, xb, dev, wu_cpu, it_cpu)
            r[f"batch{b}"] = {
                "max_prob_abs_diff_unfused_vs_fused": max_diff,
                "unfused": bu, "fused": bf,
                "fused_speedup_ratio_unfused_over_fused": (bu["median_ms_per_batch"] / bf["median_ms_per_batch"]
                                                           if bf["median_ms_per_batch"] > 0 else None),
            }
        out[f"{dev_name}_latency"] = r
    return out


def _self_test(gpu_idx=2):
    g = gpu_idx if (torch.cuda.is_available() and torch.cuda.device_count() > gpu_idx) else 0
    with tempfile.TemporaryDirectory(prefix="bench_st_") as td:
        mp = Path(td) / "pd.pt"
        mr = Path(td) / "rp.pt"
        mpd = PDNetFixed()
        torch.save({"model_kind": "pdnet_fixed_resconv_v1", "group_count": 16,
                    "dropout": 0.5, "state_dict": mpd.state_dict()}, mp)
        mrp = RepNetFixed()
        torch.save({"model_kind": "repnet_fixed_clean_v1", "widths": [16, 32, 64], "dropout": 0.1,
                    "state_dict": mrp.state_dict()}, mr)
        out = bench_pdnet(str(mp), g, warmup=1, iters=2)
        out2 = bench_repnet(str(mr), g, warmup=1, iters=2)
        json.dumps({"pd": out, "rp": out2})
        assert out2["params_fused"] < out2["params_unfused"]
    print("DEPLOY BENCH SELF-TEST PASSED")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdnet-ckpt", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "p05_pdnet" / "main_classbal_eq9" / "checkpoints" / "chb03_k000.pt"))
    ap.add_argument("--repnet-ckpt", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "repnet_r1_loso" / "main" / "checkpoints" / "chb03_k000.pt"))
    ap.add_argument("--gpu", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy_fix_20261229" / "deploy_bench"))
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        _self_test(args.gpu)
        return

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "note": "Run after training processes stopped for uncontended timing; analytical MACs separate from measured latency."}
    res["pdnet"] = bench_pdnet(args.pdnet_ckpt, args.gpu, args.warmup, args.iters)
    res["repnet"] = bench_repnet(args.repnet_ckpt, args.gpu, args.warmup, args.iters)
    atomic_write_json(out_dir / "deploy_bench_summary.json", res)
    md = ["# 正式检查点部署推理时延与重参数化基准", ""]
    rp = res["repnet"]
    md.append(f"RepNet 参数量 {rp['params_unfused']} -> {rp['params_fused']}，MACs {rp['macs_unfused']} -> {rp['macs_fused']}")
    for dev in ("gpu", "cpu"):
        for b in ("batch1", "batch64"):
            d = rp[f"{dev}_latency"][b]
            md.append(f"- RepNet {dev.upper()} {b}: 未融合 {d['unfused']['median_ms_per_batch']:.3f} ms -> 融合 {d['fused']['median_ms_per_batch']:.3f} ms/批，"
                      f"加速比 {d['fused_speedup_ratio_unfused_over_fused']:.3f}x，概率最大差 {d['max_prob_abs_diff_unfused_vs_fused']:.3e}")
    for dev in ("gpu", "cpu"):
        for br in ("pred_branch", "det_branch"):
            b64 = res["pdnet"][f"{dev}_branch_inference"][f"{br}_batch64"]
            b1 = res["pdnet"][f"{dev}_branch_inference"][f"{br}_batch1"]
            md.append(f"- PDNet {dev.upper()} {br}: batch1 {b1['median_ms_per_batch']:.3f} ms/窗，batch64 {b64['median_ms_per_batch']:.3f} ms/批（{b64['throughput_windows_per_s']:.0f} 窗/s）")
    atomic_write_text(out_dir / "deploy_bench_summary.md", "\n".join(md) + "\n")
    zp = out_dir / "deploy_bench_review.zip"
    make_zip(zp, [out_dir / "deploy_bench_summary.json", out_dir / "deploy_bench_summary.md"])
    publish_review(zp)
    print("\n".join(md))
    print("DEPLOY BENCH DONE ->", zp, flush=True)


if __name__ == "__main__":
    main()
