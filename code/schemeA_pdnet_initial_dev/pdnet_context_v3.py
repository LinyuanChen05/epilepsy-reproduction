"""Paired exploratory ablation for PDNet_Server_01. Run beside pdnet_prediction.py.

Read V2 checkpoints and splits. Train the same new head twice on the same
frozen features. The control repeats the current vector instead of using
history. No future windows or other EDFs are included in a sequence.
"""
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import pdnet_prediction as v2


BASE = Path.home() / "simulation/epilepsy_repro_full"
ARMS = ("V2", "current", "history")
DILATIONS = (1, 2, 4, 8)
WIDTH = 1 + 2 * sum(DILATIONS)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check(ok, why):
    if not ok:
        raise ValueError(str(why))


class ContextHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Conv1d(64, 16, 1), nn.GELU())
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Conv1d(16, 16, 3, dilation=d, groups=16),
                          nn.GELU(), nn.Conv1d(16, 16, 1))
            for d in DILATIONS])
        self.fc = nn.Sequential(nn.Dropout(0.25), nn.Linear(16, 2))

    def forward(self, x):
        h = self.project(x.transpose(1, 2))
        for block in self.blocks:
            residual = block(h)
            h = h[:, :, -residual.size(-1):] + residual
        return self.fc(h[:, :, -1])


@torch.no_grad()
def encode(net, rows, scale, cfg, device):
    ds = v2.Windows(rows, scale)
    chunks = []
    loader_cfg = SimpleNamespace(batch_size=cfg.batch_size, workers=0)
    for x, _, _ in v2.loader(ds, loader_cfg, device):
        h = net.shared(x.to(device, non_blocking=True))
        h = net.pred.act(net.pred.conv1(h))
        h = net.pred.act(net.pred.conv2(h))
        chunks.append(h.mean(dim=2))
    features = torch.cat(chunks, dim=0)
    check(bool(torch.isfinite(features).all()), "Nonfinite V2 features")
    index = torch.as_tensor(ds.starts // v2.WIN, device=device)
    labels = torch.as_tensor(ds.y, dtype=torch.long, device=device)
    return features, index, labels


def inputs(data, ids, arm):
    features, local, _ = data
    if arm == "current":
        return features[ids].unsqueeze(1).expand(-1, WIDTH, -1)
    # Replicate the first observation at the left boundary, never look across files.
    lag = torch.arange(WIDTH-1, -1, -1, device=ids.device)
    back = torch.minimum(local[ids, None], lag[None, :])
    return features[ids[:, None] - back]


@torch.no_grad()
def predict(head, data, arm, batch):
    head.eval()
    ids = torch.arange(len(data[0]), device=data[0].device)
    chunks = [head(inputs(data, ix, arm)).softmax(1)[:, 1] for ix in ids.split(batch)]
    scores = torch.cat(chunks).cpu().numpy()
    check(np.isfinite(scores).all(), "Nonfinite head output")
    return scores


def normalize(data, center, spread):
    x, index, y = data
    return ((x-center) / spread).clamp(-6, 6), index, y


def train_head(train, val, arm, seed, args):
    torch.manual_seed(seed)
    y = train[2]
    device = y.device
    head = ContextHead().to(device)
    pos, neg = [torch.where(y == c)[0] for c in (1, 0)]
    check(len(pos) and len(neg), "Both training classes required")
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    generator = torch.Generator(device=device).manual_seed(seed)
    target = val[2].cpu().numpy()
    best, curve = -1., []
    # Each epoch keeps every positive and samples three negatives per positive.
    # Both arms use identical sampled indices for a given epoch.
    for epoch in range(1, args.epochs+1):
        head.train()
        sub = torch.randint(len(neg), (3*len(pos),), device=device, generator=generator)
        ids = torch.cat([pos, neg[sub]])
        ids = ids[torch.randperm(len(ids), device=device, generator=generator)]
        for ix in ids.split(args.batch):
            logits = head(inputs(train, ix, arm))
            loss = v2.focal(logits, y[ix], logits.new_tensor([2/3, 2.]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 2., error_if_nonfinite=True)
            opt.step()
        p = predict(head, val, arm, args.batch)
        score = v2.auc(target, p)
        check(score is not None, "Validation AUC undefined")
        curve.append(score)
        if score > best:
            best, chosen, weights, vp = score, epoch, copy.deepcopy(head.state_dict()), p
        elif epoch - chosen >= 5:
            break
    head.load_state_dict(weights)
    return head, vp, dict(best_epoch=chosen, val_auc=curve)


def run_fold(args, cfg, path, rows, scale, device, dest):
    info = read(path / "metrics.json")
    patient, fold = path.parent.name, int(path.name[5:])
    check((info["patient"], info["fold"]) == (patient, fold) and
          info["protocol"] == vars(cfg), path)
    sets = [[rows[f] for f in info["files"][kind]] for kind in ("train", "validation", "test")]
    names = [r.path.name for subset in sets for r in subset]
    check(len(names) == len(set(names)) == len(rows), "EDF split mismatch")
    train_rows, val_rows, test_rows = sets
    checkpoint = torch.load(path / "model.pt", map_location="cpu", weights_only=True)
    check(checkpoint["patient"] == patient and checkpoint["fold"] == fold and
          checkpoint["scale"] == scale and checkpoint["protocol"] == vars(cfg)
          and checkpoint["channels"] == v2.CHANNELS, "Checkpoint mismatch")
    net = v2.PDNetPrediction()
    net.load_state_dict(checkpoint["state"])
    net.to(device).eval()
    train = encode(net, train_rows, scale, cfg, device)
    normal = train[0][train[2] == 0]
    center = normal.mean(0)
    spread = normal.std(0, unbiased=False).clamp_min(1e-4)
    del normal
    train = normalize(train, center, spread)
    val = normalize(encode(net, val_rows, scale, cfg, device), center, spread)
    chosen = {}
    for arm in ARMS[1:]:
        head, vp, curve = train_head(train, val, arm, info["seed"], args)
        threshold, validation = v2.calibrate(val_rows, vp, cfg)
        chosen[arm] = head, threshold, validation, curve
    del train, val
    # Test data is encoded only after both arms and thresholds are locked.
    test = encode(net, test_rows, scale, cfg, device)
    with torch.no_grad():
        original = net.pred.fc(test[0]).softmax(1)[:, 1].cpu().numpy()
    with np.load(path / "scores.npz", allow_pickle=False) as z:
        check(z["files"].tolist() == info["files"]["test"] and
              np.array_equal(z["labels"], test[2].cpu().numpy()) and
              np.allclose(original, z["pred"], atol=2e-4, rtol=1e-4),
              f"V2 replay differs: check cache and checkpoint in {path}")
    test = normalize(test, center, spread)
    dest.mkdir(parents=True, exist_ok=True)
    result = {"V2": info["test"]}
    models, saved = {}, {}
    for arm, (head, threshold, validation, curve) in chosen.items():
        p = predict(head, test, arm, args.batch)
        metrics = v2.evaluate(v2.prepare(test_rows, p, cfg), threshold, cfg)
        metrics["auc"] = v2.auc(test[2].cpu().numpy(), p)
        result[arm] = metrics
        saved[arm] = p
        models[arm] = dict(state=head.cpu().state_dict(), threshold=threshold)
        v2.write_json(dest / f"{arm}.json", dict(threshold=threshold, validation=validation,
                                                 test=metrics, curve=curve))
    torch.save(dict(heads=models, center=center.cpu(), spread=spread.cpu(),
                    encoder=str(path / "model.pt"), width=WIDTH, protocol=vars(cfg)),
               dest / "heads.pt")
    np.savez_compressed(dest / "scores.npz", **saved,
                        labels=test[2].cpu().numpy(), files=np.array(info["files"]["test"]),
                        local_sec=np.concatenate([r.times for r in test_rows]))
    v2.write_json(dest / "paired.json", result)
    return result


def report(completed, expected):
    print(f"Completed {len(completed)}/{expected} folds", flush=True)
    if not completed:
        return
    subsets = sorted({name for name, _ in completed})
    for name in subsets + [None]:
        rows = [r for p, r in completed if name is None or name == p]
        for arm in ARMS:
            ms = [r[arm] for r in rows]
            s = v2.summarize([dict(test=m) for m in ms])
            aucs = [m["auc"] for m in ms if m["auc"] is not None]
            auc = f"{np.mean(aucs):.4f}" if aucs else "--"
            far = f"{s['far_h']:.4f}" if s["far_h"] is not None else "--"
            lead = s["median_lead_sec"]
            print(f"{name or 'TOTAL':6} {arm:8} Sn={s['sensitivity']:.2%} "
                  f"{s['hits']}/{s['events']} FA={s['false_alarms']} FAR={far}/h "
                  f"foldAUC={auc} medianLeadSec={lead}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v2", type=Path, default=BASE / "pdnet_prediction_01/full")
    ap.add_argument("--root", type=Path, help="Override V2 EEG cache location")
    ap.add_argument("--out", type=Path, default=BASE / "pdnet_context_v3_01")
    ap.add_argument("--patients", default="chb01,chb03,chb10")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    old = read(args.v2 / "config.json")
    check(read(args.v2 / "summary.json")["complete"], "Incomplete V2")
    cfg = SimpleNamespace(**old["protocol"])
    root = args.root or Path(old["root"])
    manifest = args.out / "v3_config.json"
    if args.summary:
        settings = read(manifest)
        check(settings["v2"] == str(args.v2.resolve()), "Wrong V2 directory")
        names = settings["patients"]
    else:
        names = old["patients"] if args.patients == "all" else list(dict.fromkeys(args.patients.split(",")))
        check(set(names) <= set(old["patients"]) and args.epochs > 0 and args.batch > 0,
              "Check patients, epochs and batch")
        settings = dict(patients=names, root=str(root.resolve()), v2=str(args.v2.resolve()),
                        epochs=args.epochs, batch=args.batch, protocol=old["protocol"], version=1)
        args.out.mkdir(exist_ok=True, parents=True)
        if manifest.exists():
            check(read(manifest) == settings, "Use a new --out for different settings")
        else:
            check(not any(args.out.iterdir()), "Choose an empty --out")
            v2.write_json(manifest, settings)
    device = torch.device("cpu" if args.cpu or args.summary else "cuda:0")
    if not args.summary and not args.cpu:
        check(torch.cuda.is_available(), "CUDA unavailable. Check CUDA_VISIBLE_DEVICES or use --cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    paths = {p: sorted((args.v2 / p).glob("fold_*/metrics.json")) for p in names}
    expected = sum(map(len, paths.values()))
    completed = []
    for name in names:
        check(len(paths[name]) == read(args.v2 / "summary.json")["by_patient"][name]["folds"],
              "Missing V2 folds")
        rows = None
        for file in paths[name]:
            dest = args.out / name / file.parent.name
            marker = dest / "paired.json"
            if marker.is_file():
                result = read(marker)
            elif args.summary:
                continue
            else:
                if rows is None:
                    records, scale = v2.load_records(root / name, cfg)
                    rows = {r.path.name: r for r in records}
                print(f"{name} {file.parent.name} | {device}", flush=True)
                result = run_fold(args, cfg, file.parent, rows, scale, device, dest)
                print("hits:", {k: m["hits"] for k, m in result.items()}, flush=True)
            completed.append((name, result))
    report(completed, expected)


if __name__ == "__main__":
    main()
