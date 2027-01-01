#!/usr/bin/env python
"""Train per-target seizure detectors (5 s ictal vs inter-ictal).

Leave-one-patient-out: the target patient is never used for detector training.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

from train import SimpleCNN, binary_metrics, run_epoch, FS

DET_WIN_SEC = 5


class DetectDataset(Dataset):
    def __init__(self, sources, entries, window_sec=DET_WIN_SEC, augment=False):
        self.sources = sources
        self.entries = entries
        self.window = int(window_sec * FS)
        self.augment = augment
        self.cache = {}

    def __len__(self):
        return len(self.entries)

    def _load(self, patient, file_idx):
        key = (patient, file_idx)
        if key not in self.cache:
            source = self.sources[patient]
            name = source["files"][file_idx]
            self.cache[key] = np.load(
                Path(source["root"]) / f"{Path(name).stem}.npy", mmap_mode="r")
        return self.cache[key]

    def __getitem__(self, index):
        patient, file_idx, start, label = self.entries[index]
        arr = self._load(patient, int(file_idx))
        seg = np.asarray(arr[:, int(start):int(start) + self.window],
                         dtype=np.float32)
        x = torch.from_numpy(np.ascontiguousarray(seg))
        x = (x - x.mean(dim=-1, keepdim=True)) / \
            x.std(dim=-1, keepdim=True).clamp_min(1e-6)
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


def build_entries(patient_dirs, window_sec, neg_per_patient, max_pos_per_seizure,
                  pos_step_sec, seed):
    rng = np.random.default_rng(seed)
    sources, entries = {}, []
    for patient_dir in patient_dirs:
        meta = json.loads((patient_dir / "meta.json").read_text())
        windows = np.load(patient_dir / "index.npz")["windows"]
        files = [f["file"] for f in meta["files"]]
        patient = patient_dir.name
        sources[patient] = {"root": str(patient_dir), "files": files}

        for file_idx, f in enumerate(meta["files"]):
            for onset, offset in f["seizures"]:
                if offset - onset < window_sec + 1e-6:
                    continue
                starts = []
                t = onset
                while t + window_sec <= offset + 1e-6:
                    starts.append(t)
                    t += pos_step_sec
                if len(starts) > max_pos_per_seizure:
                    chosen = rng.choice(len(starts), size=max_pos_per_seizure,
                                        replace=False)
                    starts = [starts[i] for i in chosen]
                for t in starts:
                    entries.append((patient, file_idx,
                                    int(round(t * FS)), 1))

        neg_idx = np.where(windows[:, 3] == 0)[0]
        if len(neg_idx) > neg_per_patient:
            neg_idx = rng.choice(neg_idx, size=neg_per_patient, replace=False)
        max_offset = int((30 - window_sec) * FS)
        for i in neg_idx:
            file_idx, start = int(windows[i, 0]), int(windows[i, 1])
            offset = int(rng.integers(0, max_offset + 1)) if max_offset > 0 else 0
            entries.append((patient, file_idx, start + offset, 0))
    return sources, entries


def split_train_val(entries, val_frac, seed):
    rng = np.random.default_rng(seed)
    train, val = [], []
    for label in (0, 1):
        label_idx = [i for i, e in enumerate(entries) if e[3] == label]
        rng.shuffle(label_idx)
        n_val = max(1, int(len(label_idx) * val_frac))
        val_set = set(label_idx[:n_val])
        for i, entry in enumerate(entries):
            (val if i in val_set else train).append(entry)
    return train, val


def train_target(target, patient_dirs, out_dir, args, device):
    train_dirs = [p for p in patient_dirs if p.name != target]
    sources, entries = build_entries(
        train_dirs, args.window_sec, args.neg_per_patient,
        args.max_pos_per_seizure, args.pos_step_sec, args.seed)
    if not entries:
        print(f"[{target}] no detector data; skip")
        return

    train_entries, val_entries = split_train_val(entries, args.val_frac, args.seed)
    n_pos = sum(e[3] for e in train_entries)
    n_neg = len(train_entries) - n_pos
    n_val_pos = sum(e[3] for e in val_entries)
    print(f"\n===== detector {target} =====")
    print(f"train patients: {[p.name for p in train_dirs]}")
    print(f"train windows: {len(train_entries)} (pos {n_pos}, neg {n_neg}) | "
          f"val: {len(val_entries)} (pos {n_val_pos})")

    train_ds = DetectDataset(sources, train_entries, args.window_sec, augment=True)
    val_ds = DetectDataset(sources, val_entries, args.window_sec, augment=False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    model = SimpleCNN(n_ch=18).to(device)
    raw_weight = n_neg / max(n_pos, 1)
    weight = min(raw_weight, args.max_pos_weight) if args.max_pos_weight > 0 else raw_weight
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([weight], dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr,
                                 weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, min_lr=1e-5)
    print(f"pos_weight raw={raw_weight:.2f} used={weight:.2f}")

    best_auc = -1.0
    best_path = out_dir / f"detector_{target}_best.pt"
    last_path = out_dir / f"detector_{target}_last.pt"
    bad = 0
    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        train_loss, _, _, _ = run_epoch(model, train_loader, criterion,
                                        device, optimizer)
        val_loss, val_auc, y_val, p_val = run_epoch(
            model, val_loader, criterion, device, None)
        metrics = binary_metrics(y_val, p_val, 0.5)
        print(f"epoch {epoch:02d} | train_loss {train_loss:.4f} | "
              f"val_loss {val_loss:.4f} | val_auc {val_auc:.4f} | "
              f"sens {metrics['sens']:.3f} | spec {metrics['spec']:.3f} | "
              f"{time.time() - start_time:.1f}s", flush=True)
        scheduler.step(val_auc)
        checkpoint = {
            "model": model.state_dict(),
            "target": target,
            "model_type": "simplecnn",
            "window_sec": args.window_sec,
            "window_norm": True,
            "val_auc": val_auc,
            "args": vars(args),
        }
        torch.save(checkpoint, last_path)
        if val_auc > best_auc + 1e-4:
            best_auc = val_auc
            bad = 0
            torch.save(checkpoint, best_path)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break
    print(f"[{target}] best val AUC {best_auc:.4f} | saved {best_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", default="chb01,chb02,chb04,chb05")
    parser.add_argument("--data-root", default=str(Path.home() / "simulation" / "epilepsy"))
    parser.add_argument("--out", default=str(Path.home() / "simulation" / "epilepsy" / "detectors"))
    parser.add_argument("--window-sec", type=float, default=DET_WIN_SEC)
    parser.add_argument("--neg-per-patient", type=int, default=4000)
    parser.add_argument("--max-pos-per-seizure", type=int, default=40)
    parser.add_argument("--pos-step-sec", type=float, default=1.0)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-pos-weight", type=float, default=20.0)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_root = Path(args.data_root).expanduser()
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)

    patient_dirs = sorted(p for p in data_root.iterdir()
                          if p.is_dir() and (p / "meta.json").exists()
                          and (p / "index.npz").exists()
                          and p.name.startswith("chb"))
    print(f"detector patients: {[p.name for p in patient_dirs]}")
    print(f"device: {device}")

    for target in [t.strip() for t in args.targets.split(",") if t.strip()]:
        train_target(target, patient_dirs, out_dir, args, device)


if __name__ == "__main__":
    main()
