"""Paired V4 pilot. Put next to PDNet_Server_01/pdnet_prediction.py.

Fine-tune the same V2 fold twice, with and without a soft within-EDF
ordering loss. Earlier segments are *not* labeled interictal. Offline only.
"""
import argparse
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import pdnet_prediction as v2

BASE = Path.home() / "simulation/epilepsy_repro_full"
ARMS = ("V2", "control", "rank")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def require(ok, label):
    if not ok:
        raise ValueError(str(label))


def pair_indices(ds, rows, cfg):
    """Match equal-length non-overlapping windows by within-file time.

    A positive is paired with that same phase one or two SOPs earlier.
    Excluded, ictal, postictal, positive and interictal windows cannot serve
    as earlier comparisons. Windows with no valid pair retain focal loss.
    """
    shift = cfg.sop_sec // v2.STEP
    require(shift > 0 and shift*v2.STEP == cfg.sop_sec, "Expected an even SOP")
    pos = np.flatnonzero(ds.y == 1)
    earlier = np.full((len(pos), 2), -1, dtype=np.int64)
    for j in range(2):
        ix = pos - (j+1)*shift
        safe = np.maximum(ix, 0)
        valid = (ix >= 0) & (ds.ids[safe] == ds.ids[pos]) & (ds.y[safe] == -1)
        earlier[valid, j] = ix[valid]
    require(len(ds) == sum(len(r.y) for r in rows), "Need complete training timeline")
    return pos, earlier


def sample_epoch(pos, earlier, neg, rng, batch):
    order = rng.permutation(len(pos))
    for start in range(0, len(order), batch):
        ix = order[start:start+batch]
        a = earlier[ix]
        col = rng.integers(0, 2, len(ix))
        b = a[np.arange(len(ix)), col]
        b = np.where(b >= 0, b, a.max(axis=1))
        # Both arms receive precisely the same arrays and random sampling.
        yield pos[ix], rng.choice(neg, 2*len(ix)), b


def rank_penalty(logits, paired):
    # Heads emit two logits. Pairwise softplus favors a larger late log-odds.
    delta = logits[:, 1] - logits[:, 0]
    m = len(paired)
    return (F.softplus(delta[3*m:] - delta[:m]) * paired).sum() / paired.sum().clamp_min(1)


def fit(rows, valid, scale, cfg, ck, seed, weight, args, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = v2.PDNetPrediction()
    net.load_state_dict(ck["state"])
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-3)
    data = v2.Windows(rows, scale)
    pos, earlier = pair_indices(data, rows, cfg)
    neg = np.flatnonzero(data.y == 0)
    require(len(pos) and len(neg), "Missing class")
    val = v2.Windows(valid, scale)
    dl = v2.loader(val, SimpleNamespace(batch_size=cfg.batch_size, workers=0), device)
    best, curve = -1., []
    for epoch in range(1, args.epochs+1):
        net.train()
        for p, n, b in sample_epoch(pos, earlier, neg, rng, args.batch_pos):
            ix = np.r_[p, n, np.where(b >= 0, b, p)]
            x = torch.stack([data[i][0] for i in ix]).to(device)
            x = x + cfg.noise * torch.randn_like(x)
            y = torch.as_tensor(data.y[ix[:3*len(p)]], dtype=torch.long, device=device)
            logits = net(x)
            # Late vs interictal is supervised. Earlier preictal contributes only
            # to ordering, never to the negative class.
            cls = v2.focal(logits[:len(y)], y, logits.new_tensor([.75, 1.5]))
            pair = rank_penalty(logits, torch.as_tensor(b >= 0, device=device))
            loss = cls + weight*pair
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            opt.step()
        vp = v2.predict(net, dl, device)
        auc = v2.auc(val.y, vp)
        require(auc is not None, "Missing validation classes")
        curve.append(auc)
        if auc > best:
            best, best_epoch = auc, epoch
            state, best_p = copy.deepcopy(net.state_dict()), vp
    net.load_state_dict(state)
    threshold, vm = v2.calibrate(valid, best_p, cfg)
    info = dict(threshold=threshold, validation=vm, val_auc=curve, best_epoch=best_epoch,
                positive_windows=len(pos), pairable=int((earlier >= 0).any(axis=1).sum()),
                rank_weight=weight)
    return net, info


def temporal(rows, probs, cfg):
    """Within-event discrimination against the adjacent preceding interval.
    Primary timing metric: equal event-weighted mean of local AUCs. No cutoffs
    are learned here. The event denominator for sensitivity never changes.
    """
    pieces = np.split(probs, np.cumsum([len(r.y) for r in rows])[:-1])
    result = []
    for r, p in zip(rows, pieces):
        t = r.times
        for onset, _ in r.events:
            stop = onset - cfg.sph_sec
            mid = stop - cfg.sop_sec
            start = mid - cfg.sop_sec
            if start < 0:
                continue
            a = (t-v2.STEP >= start) & (t < mid)
            b = (t-v2.STEP >= mid) & (t < stop)
            if not (a.any() and b.any() and (r.y[a] == -1).all() and (r.y[b] == 1).all()):
                continue
            local = v2.auc(b[a | b].astype(int), p[a | b])
            result.append(dict(file=r.path.name, onset=onset, local_auc=local,
                               difference=float(p[b].mean()-p[a].mean())))
    return result


def fold_run(old, directory, data, scale, protocol, args, device):
    info = read(old / "metrics.json")
    ck = torch.load(old / "model.pt", map_location="cpu", weights_only=True)
    require(ck["protocol"] == info["protocol"] == protocol and
            ck["patient"] == info["patient"] == old.parent.name and
            ck["fold"] == info["fold"] == int(old.name[5:]) and
            ck["scale"] == scale and ck["channels"] == v2.CHANNELS and
            ck["threshold"] == info["threshold"], old)
    cfg = SimpleNamespace(**protocol)
    train, val, test = [[data[name] for name in info["files"][key]]
                        for key in ("train", "validation", "test")]
    paths = [r.path for r in train + val + test]
    require(len(set(paths)) == len(paths) == len(data), "Invalid split")
    # Same validation group as V2. No test probabilities used in fitting.
    models = {arm: fit(train, val, scale, cfg, ck, info["seed"], w, args, device)
              for arm, w in (("control", 0.), ("rank", args.weight))}
    ds = v2.Windows(test, scale)
    dl = v2.loader(ds, SimpleNamespace(batch_size=cfg.batch_size, workers=0), device)
    with np.load(old / "scores.npz", allow_pickle=False) as z:
        require(z["files"].tolist() == info["files"]["test"] and
                np.array_equal(z["labels"], ds.y) and np.array_equal(z["file_index"], ds.ids)
                and np.array_equal(z["local_sec"], np.concatenate([r.times for r in test])),
                "V2 data mismatch")
        pred = {"V2": z["pred"]}
    replay = v2.evaluate(v2.prepare(test, pred["V2"], cfg), info["threshold"], cfg)
    require(replay["alarms"] == info["test"]["alarms"] and
            replay["details"] == info["test"]["details"] and
            replay["false_alarms"] == info["test"]["false_alarms"], "V2 replay mismatch")
    directory.mkdir(exist_ok=True, parents=True)
    output = {"V2": dict(test=info["test"], timing=temporal(test, pred["V2"], cfg))}
    for arm, (model, meta) in models.items():
        p = v2.predict(model, dl, device)
        pred[arm] = p
        metrics = v2.evaluate(v2.prepare(test, p, cfg), meta["threshold"], cfg)
        metrics["auc"] = v2.auc(ds.y, p)
        output[arm] = dict(test=metrics, timing=temporal(test, p, cfg), **meta)
        torch.save(dict(state=model.cpu().state_dict(), patient=info["patient"], fold=info["fold"],
                        fs=v2.FS, channels=v2.CHANNELS, scale=scale, threshold=meta["threshold"],
                        k=cfg.k, n=cfg.n, protocol=protocol, arm=arm, rank_weight=meta["rank_weight"]),
                   directory / (arm + ".pt"))
    np.savez_compressed(directory / "test_scores.npz", **pred, labels=ds.y, file_index=ds.ids,
                        local_sec=np.concatenate([r.times for r in test]), files=info["files"]["test"])
    v2.write_json(directory / "result.json", output)
    return output


def avg(values):
    valid = [x for x in values if x is not None]
    return f"{np.mean(valid):.4f}" if valid else "--"


def report(rows, expected):
    print(f"Completed {len(rows)}/{expected} folds", flush=True)
    if not rows:
        return
    for name in sorted({a for a, _ in rows})+[None]:
        group = [r for p, r in rows if name is None or name == p]
        for arm in ARMS:
            ms = [r[arm] for r in group]
            s = v2.summarize(ms)
            ta = [t["local_auc"] for m in ms for t in m["timing"]]
            far = f"{s['far_h']:.4f}" if s["far_h"] is not None else "--"
            print(f"{name or 'TOTAL':6s} {arm:7s} Sn={s['sensitivity']:.2%} "
                  f"{s['hits']}/{s['events']} FA={s['false_alarms']} FAR={far}/h "
                  f"foldAUC={avg(m['test']['auc'] for m in ms)} "
                  f"localAUC={avg(ta)} (n={len(ta)}) medianLeadSec={s['median_lead_sec']}")
    base = [r for _, r in rows]
    gains = [x["local_auc"] - y["local_auc"] for r in base
             for x, y in zip(r["rank"]["timing"], r["control"]["timing"])]
    print(f"rank vs control: localAUC wins={sum(d>0 for d in gains)}/{len(gains)}, "
          f"mean difference={avg(gains)}; folds with no train pairs="
          f"{sum(r['rank']['pairable']==0 for r in base)}/{len(rows)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v2", type=Path, default=BASE / "pdnet_prediction_01/full")
    ap.add_argument("--root", type=Path)
    ap.add_argument("--out", type=Path, default=BASE / "pdnet_v4_rank_01")
    ap.add_argument("--patients", default="chb01,chb03,chb10")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=0.0001)
    ap.add_argument("--batch-pos", type=int, default=24)
    ap.add_argument("--weight", type=float, default=.1)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    manifest = args.out / "v4_config.json"
    if args.summary:
        settings = read(manifest)
        paths = [args.out / p for p in settings["folds"]]
        report([(p.parent.name, read(p / "result.json")) for p in paths
                if (p / "result.json").is_file()], len(paths))
        return
    require(min(args.epochs, args.lr, args.weight, args.batch_pos)>0, "Invalid arguments")
    device = torch.device("cpu" if args.cpu else "cuda:0")
    if not args.cpu:
        require(torch.cuda.is_available(), "CUDA unavailable, check GPU or use --cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    old = read(args.v2 / "config.json")
    summary = read(args.v2 / "summary.json")
    require(summary["complete"], "Requires complete V2 run")
    root = args.root or Path(old["root"])
    patients = old["patients"] if args.patients == "all" else list(dict.fromkeys(args.patients.split(",")))
    require(patients and set(patients) <= set(old["patients"]), "Unknown patient")
    paths = []
    for name in patients:
        folds = sorted((args.v2 / name).glob("fold_*/metrics.json"))
        require(len(folds) == summary["by_patient"][name]["folds"] > 0, f"Missing folds: {name}")
        paths.extend(f"{name}/{p.parent.name}" for p in folds)
    settings = dict(version=1, v2=str(args.v2.resolve()), root=str(root.resolve()), folds=paths,
                    protocol=old["protocol"], epochs=args.epochs, batch_pos=args.batch_pos,
                    lr=args.lr, weight=args.weight)
    args.out.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        require(read(manifest) == settings, "Settings changed, use a fresh --out")
    else:
        require(not any(args.out.iterdir()), "Choose an empty --out")
        v2.write_json(manifest, settings)
    completed, last = [], None
    for rel in paths:
        dest = args.out / rel
        name = dest.parent.name
        if (dest / "result.json").exists():
            result = read(dest / "result.json")
        else:
            if name != last:
                records, scale = v2.load_records(root / name, SimpleNamespace(**old["protocol"]))
                data = {r.path.name: r for r in records}
                last = name
            print(f"Training {rel} | {device}", flush=True)
            result = fold_run(args.v2 / rel, dest, data, scale, old["protocol"], args, device)
            print("hits", {a: result[a]["test"]["hits"] for a in ARMS},
                  "paired training windows", result["rank"]["pairable"], flush=True)
        completed.append((name, result))
    report(completed, len(paths))


if __name__ == "__main__":
    main()
