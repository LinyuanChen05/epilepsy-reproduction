#!/usr/bin/env python
"""Train a 1D-CNN baseline on pre-ictal vs inter-ictal CHB-MIT windows."""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import ConcatDataset, DataLoader, Dataset

FS = 128
WIN_SEC = 30


class WindowDataset(Dataset):
    def __init__(self, root, file_names, windows, indices, mean, std,
                 window_norm=False, augment=False):
        self.root = Path(root)
        self.file_names = file_names
        self.windows = windows[indices]
        self.mean = torch.from_numpy(mean.astype(np.float32)).view(-1, 1)
        self.std = torch.from_numpy(std.astype(np.float32)).view(-1, 1)
        self.window_norm = window_norm
        self.augment = augment
        self.cache = {}

    def __len__(self):
        return len(self.windows)

    def _load(self, file_idx):
        if file_idx not in self.cache:
            name = self.file_names[file_idx]
            self.cache[file_idx] = np.load(
                self.root / f"{Path(name).stem}.npy", mmap_mode="r")
        return self.cache[file_idx]

    def __getitem__(self, index):
        file_idx, start, _, label, _ = self.windows[index]
        seg = self._load(int(file_idx))[:, int(start):int(start) + WIN_SEC * FS]
        x = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32))
        if self.window_norm:
            x = (x - x.mean(dim=-1, keepdim=True)) / \
                x.std(dim=-1, keepdim=True).clamp_min(1e-6)
        else:
            x = (x - self.mean) / self.std
        x = torch.clamp(x, -10.0, 10.0)
        if self.augment:
            if torch.rand(()) < 0.5:
                x = x + torch.randn_like(x) * 0.1
            if torch.rand(()) < 0.3:
                n_drop = int(torch.randint(1, 3, (1,)).item())
                channels = torch.randperm(x.shape[0])[:n_drop]
                x[channels] = 0.0
            if torch.rand(()) < 0.5:
                x = x * (0.9 + 0.2 * torch.rand(()))
            x = torch.clamp(x, -10.0, 10.0)
        return x, torch.tensor(float(label))


class SimpleCNN(nn.Module):
    def __init__(self, n_ch=18):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_ch, 32, 7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(32, 64, 5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Conv1d(64, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(1)


class MCDropoutCNN(nn.Module):
    def __init__(self, n_ch=18, p=0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(n_ch, 32, 7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Dropout(p),
            nn.Conv1d(32, 64, 5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Dropout(p),
            nn.Conv1d(64, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Dropout(p),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        return self.classifier(self.features(x)).squeeze(1)


def compute_stats_for_indices(root, file_names, windows, indices,
                              max_windows=512, seed=0):
    if len(indices) == 0:
        raise RuntimeError("no windows for normalization stats")
    rng = np.random.default_rng(seed)
    if len(indices) > max_windows:
        indices = rng.choice(indices, size=max_windows, replace=False)

    cache = {}
    total = np.zeros(18, dtype=np.float64)
    total_sq = np.zeros(18, dtype=np.float64)
    count = 0
    for i in indices:
        file_idx, start = int(windows[i, 0]), int(windows[i, 1])
        if file_idx not in cache:
            cache[file_idx] = np.load(
                root / f"{Path(file_names[file_idx]).stem}.npy", mmap_mode="r")
        seg = cache[file_idx][:, start:start + WIN_SEC * FS].astype(np.float64)
        total += seg.sum(axis=1)
        total_sq += (seg * seg).sum(axis=1)
        count += seg.shape[1]
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean ** 2, 1e-8))
    return mean.astype(np.float32), std.astype(np.float32)


def compute_norm_stats(root, file_names, windows, max_windows=1024, seed=0):
    mask = (windows[:, 4] == 0) & (windows[:, 3] == 0)
    return compute_stats_for_indices(root, file_names, windows,
                                     np.where(mask)[0], max_windows, seed)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    ys, ps = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with torch.set_grad_enabled(training):
            logits = model(x)
            loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
        total_loss += loss.item() * len(y)
        ys.append(y.detach().cpu().numpy())
        ps.append(torch.sigmoid(logits.detach()).cpu().numpy())
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    auc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else float("nan")
    return total_loss / len(loader.dataset), auc, y, p


def binary_metrics(y, p, threshold=0.5):
    pred = (p >= threshold).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    return {
        "sens": tp / (tp + fn + 1e-9),
        "spec": tn / (tn + fp + 1e-9),
        "acc": (tp + tn) / (len(y) + 1e-9),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def choose_threshold(y, p):
    fpr, tpr, thresholds = roc_curve(y, p)
    best = int(np.argmax(tpr - fpr))
    threshold = float(thresholds[best])
    if not np.isfinite(threshold):
        threshold = 0.5
    return float(np.clip(threshold, 0.01, 0.99))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patient", default="chb01")
    parser.add_argument("--model", choices=("simplecnn", "mc"), default="simplecnn")
    parser.add_argument("--data", default=None)
    parser.add_argument("--extra-patients", default="",
                        help="comma-separated patient dirs for extra inter-ictal negatives")
    parser.add_argument("--extra-max", type=int, default=8000,
                        help="max extra negative windows across patients")
    parser.add_argument("--max-pos-weight", type=float, default=10.0,
                        help="cap for BCE pos_weight; <=0 disables the cap")
    parser.add_argument("--window-norm", action="store_true",
                        help="normalize each window per channel instead of train stats")
    parser.add_argument("--augment", action="store_true",
                        help="augment training windows (noise/channel dropout/amplitude)")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy" / "runs"))
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
        if os.environ.get("CUDA_VISIBLE_DEVICES") is None and torch.cuda.device_count() > 1:
            print("WARNING: CUDA_VISIBLE_DEVICES is not set; GPU 0 may be busy.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")
    if device.type == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)} | count: {torch.cuda.device_count()}")

    data_root = (Path(args.data).expanduser().parent if args.data
                 else Path.home() / "simulation" / "epilepsy")
    data_dir = data_root / args.patient
    extra_names = [p.strip() for p in args.extra_patients.split(",") if p.strip()]
    meta = json.loads((data_dir / "meta.json").read_text())
    windows = np.load(data_dir / "index.npz")["windows"]
    file_names = [f["file"] for f in meta["files"]]

    train_idx = np.where(windows[:, 4] == 0)[0]
    val_idx = np.where(windows[:, 4] == 1)[0]
    test_idx = np.where(windows[:, 4] == 2)[0]
    for name, indices in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
        if len(indices) == 0:
            raise RuntimeError(f"{name} split is empty")
        if len(np.unique(windows[indices, 3])) < 2:
            raise RuntimeError(f"{name} split has a single class")

    n_pos = int((windows[train_idx, 3] == 1).sum())
    n_neg = len(train_idx) - n_pos

    train_tag = f"{args.patient}_{args.model}"
    if extra_names:
        train_tag += "_extra"
    stamp = time.strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.out).expanduser() / f"{train_tag}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"run dir: {run_dir}")

    mean, std = compute_norm_stats(data_dir, file_names, windows, seed=args.seed)
    np.savez(run_dir / "norm_stats.npz", mean=mean, std=std)

    extra_sources, extra_counts = [], []
    if extra_names:
        per_patient = max(1, args.extra_max // len(extra_names))
        for k, name in enumerate(extra_names):
            extra_dir = data_root / name
            meta_path = extra_dir / "meta.json"
            index_path = extra_dir / "index.npz"
            if not (meta_path.exists() and index_path.exists()):
                print(f"[extra] skip {name}: missing meta/index")
                continue
            extra_meta = json.loads(meta_path.read_text())
            extra_windows = np.load(index_path)["windows"]
            neg_idx = np.where(extra_windows[:, 3] == 0)[0]
            if len(neg_idx) == 0:
                print(f"[extra] skip {name}: no inter-ictal windows")
                continue
            rng = np.random.default_rng(args.seed + 100 + k)
            if len(neg_idx) > per_patient:
                neg_idx = rng.choice(neg_idx, size=per_patient, replace=False)
            extra_files = [f["file"] for f in extra_meta["files"]]
            extra_mean, extra_std = compute_stats_for_indices(
                extra_dir, extra_files, extra_windows, neg_idx,
                max_windows=min(512, len(neg_idx)), seed=args.seed + 200 + k)
            extra_sources.append(WindowDataset(
                extra_dir, extra_files, extra_windows, neg_idx,
                extra_mean, extra_std,
                window_norm=args.window_norm, augment=args.augment))
            extra_counts.append(len(neg_idx))
            print(f"[extra] {name}: +{len(neg_idx)} inter-ictal windows")

    train_ds = WindowDataset(data_dir, file_names, windows, train_idx, mean, std,
                             window_norm=args.window_norm, augment=args.augment)
    if extra_sources:
        train_ds = ConcatDataset([train_ds] + extra_sources)
    val_ds = WindowDataset(data_dir, file_names, windows, val_idx, mean, std,
                           window_norm=args.window_norm)
    test_ds = WindowDataset(data_dir, file_names, windows, test_idx, mean, std,
                            window_norm=args.window_norm)
    print(f"flags: window_norm={args.window_norm} augment={args.augment}")

    n_neg_total = n_neg + int(sum(extra_counts))
    raw_pos_weight = n_neg_total / max(n_pos, 1)
    used_pos_weight = (min(raw_pos_weight, args.max_pos_weight)
                       if args.max_pos_weight > 0 else raw_pos_weight)
    pos_weight = torch.tensor([used_pos_weight],
                              dtype=torch.float32, device=device)
    print(f"train ({args.patient}) {len(train_idx)} + extra {sum(extra_counts)} = "
          f"{len(train_idx) + sum(extra_counts)} | val {len(val_idx)} | "
          f"test {len(test_idx)} | pos_weight {used_pos_weight:.2f} "
          f"(raw {raw_pos_weight:.2f})")
    loader_kwargs = {
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
    }
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size,
                             shuffle=False, **loader_kwargs)

    model_class = MCDropoutCNN if args.model == "mc" else SimpleCNN
    model = model_class(n_ch=len(meta["channels"])).to(device)
    print(f"model: {args.model}")
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5)

    history_path = run_dir / "history.csv"
    history_path.write_text(
        "epoch,train_loss,val_loss,val_auc,val_sens,val_spec,lr,seconds\n")

    best_path = run_dir / "best.pt"
    best_auc = -1.0
    best_epoch = -1
    bad_epochs = 0

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        train_loss, _, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_auc, y_val, p_val = run_epoch(
            model, val_loader, criterion, device, None)
        metrics = binary_metrics(y_val, p_val, 0.5)
        lr = optimizer.param_groups[0]["lr"]
        seconds = time.time() - start_time
        print(f"epoch {epoch:02d} | train_loss {train_loss:.4f} | "
              f"val_loss {val_loss:.4f} | val_auc {val_auc:.4f} | "
              f"sens {metrics['sens']:.3f} | spec {metrics['spec']:.3f} | "
              f"lr {lr:.1e} | {seconds:.1f}s", flush=True)
        with history_path.open("a") as f:
            f.write(f"{epoch},{train_loss:.6f},{val_loss:.6f},{val_auc:.6f},"
                    f"{metrics['sens']:.6f},{metrics['spec']:.6f},{lr:.8g},{seconds:.1f}\n")
        scheduler.step(val_auc)

        if val_auc > best_auc + 1e-4:
            best_auc = val_auc
            best_epoch = epoch
            bad_epochs = 0
            torch.save({
                "model": model.state_dict(),
                "args": vars(args),
                "epoch": epoch,
                "val_auc": val_auc,
                "mean": mean,
                "std": std,
                "model_type": args.model,
                "window_norm": args.window_norm,
                "augment": args.augment,
            }, best_path)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break

    torch.save({
        "model": model.state_dict(),
        "args": vars(args),
        "epoch": epoch,
        "val_auc": val_auc,
        "mean": mean,
        "std": std,
        "model_type": args.model,
        "window_norm": args.window_norm,
        "augment": args.augment,
    }, run_dir / "last.pt")

    checkpoint = torch.load(best_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    _, val_auc, y_val, p_val = run_epoch(model, val_loader, criterion, device, None)
    threshold = choose_threshold(y_val, p_val)
    test_loss, test_auc, y_test, p_test = run_epoch(
        model, test_loader, criterion, device, None)
    metrics_05 = binary_metrics(y_test, p_test, 0.5)
    metrics_best = binary_metrics(y_test, p_test, threshold)

    np.savez(run_dir / "test_predictions.npz",
             probs=p_test, labels=y_test, windows=windows[test_idx],
             threshold=threshold)
    np.savez(run_dir / "val_predictions.npz",
             probs=p_val, labels=y_val, windows=windows[val_idx])

    result = {
        "patient": args.patient,
        "model": args.model,
        "extra_patients": extra_names,
        "extra_counts": extra_counts,
        "window_norm": args.window_norm,
        "augment": args.augment,
        "run_dir": str(run_dir),
        "best_epoch": best_epoch,
        "best_val_auc": float(best_auc),
        "test_auc": float(test_auc),
        "threshold": threshold,
        "metrics_at_0.5": metrics_05,
        "metrics_at_best_threshold": metrics_best,
        "counts": {
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
            "positive_train": n_pos,
            "negative_train": n_neg,
        },
        "pos_weight": float(pos_weight),
        "pos_weight_raw": float(raw_pos_weight),
        "pos_weight_used": float(used_pos_weight),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "args": vars(args),
    }
    (run_dir / "result.json").write_text(json.dumps(result, indent=2))

    print("\n===== final =====")
    print(f"run dir: {run_dir}")
    print(f"best epoch: {best_epoch} | val AUC: {best_auc:.4f}")
    print(f"test AUC: {test_auc:.4f}")
    print(f"at 0.50: sens={metrics_05['sens']:.3f} spec={metrics_05['spec']:.3f} "
          f"acc={metrics_05['acc']:.3f}")
    print(f"at {threshold:.3f}: sens={metrics_best['sens']:.3f} "
          f"spec={metrics_best['spec']:.3f} acc={metrics_best['acc']:.3f}")


if __name__ == "__main__":
    main()
