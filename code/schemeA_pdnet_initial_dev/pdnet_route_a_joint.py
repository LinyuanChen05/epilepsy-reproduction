"""Route A joint PDNet pilot. Requires pdnet_prediction.py and pdnet_route_a_sop.py.
Uses the V2 file partitions. No label-based gating during inference.
"""
import argparse
import copy
import math
from pathlib import Path
from statistics import mean
from types import SimpleNamespace
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import pdnet_prediction as v2
import pdnet_route_a_sop as sop


def conv(a, b, k):
    return nn.Conv1d(a, b, k, padding=k//2, bias=False)


def act():
    return nn.LeakyReLU(.01)


class Residual(nn.Module):
    def __init__(self, a, m, b):
        super().__init__()
        self.stack = nn.Sequential(conv(a,m,1), act(), conv(m,m,5), act(), conv(m,b,1))
        self.skip = conv(a,b,1)

    def forward(self, x):
        return F.leaky_relu(self.stack(x) + self.skip(x), .01)


class PDNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Sequential(conv(1,8,5), act(), nn.MaxPool1d(2),
                                  conv(8,2,1), act(), conv(2,16,5), act(), nn.MaxPool1d(2),
                                  conv(16,4,1), act(), conv(4,16,5), act())
        self.pred = nn.Sequential(conv(256,8,1), act(), conv(8,64,5), act(),
                                  nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(.5),
                                  nn.Linear(64,2,bias=False))
        self.det = nn.Sequential(Residual(256,16,32), Residual(32,32,48), Residual(48,48,64),
                                 nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(.5),
                                 nn.Linear(64,11,bias=False))

    def features(self, x):
        # One identical set of weights for each lead; preserve lead-major order.
        return self.stem(x.reshape(-1,1,512)).reshape(len(x),256,128)

    def forward(self, x):
        f = self.features(x)
        return self.pred(f), self.det(f)


def architecture():
    net = PDNet().eval()
    stats = []
    def count(module, inputs, out):
        stats.append((module.weight.numel(), out.numel()*module.weight[0].numel()))
    for m in net.modules():
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            m.register_forward_hook(count)
    with torch.no_grad():
        x = net.features(torch.zeros(1,16,512))
        shared = list(stats)
        stats.clear()
        net.pred(x)
        p = tuple(map(sum, zip(*(shared + stats))))
        stats.clear()
        net.det(x)
        d = tuple(map(sum, zip(*(shared + stats))))
    print(f"Prediction (parameters, MACs)={p}, detection={d}", flush=True)
    sop.check(p == (5336,2424960) and d == (44568,7373504), "Architecture mismatch")


def states(r):
    # Timestamp at the middle of a two-second segment. Split intervening
    # interictal time evenly: first half class 10, second half class 0.
    t = r.times - 1
    y = np.zeros(len(t), dtype=np.int64)
    for j, (a,b) in enumerate(r.events):
        right = r.events[j+1][0]-300 if j+1 < len(r.events) else None
        y[(t >= b+300) & (t < ((b+300+right)/2 if right is not None else np.inf))] = 10
        for lo, hi, c in ((a-300,a,1), (a,b,4), (b,b+300,7)):
            mask = (t >= lo) & (t < hi)
            y[mask] = c + np.minimum(2, (3*(t[mask]-lo)/(hi-lo)).astype(int))
    return y


def balanced_indices(classes, rng):
    pos = np.flatnonzero((classes>=4) & (classes<=6))
    neg = np.flatnonzero((classes<4) | (classes>6))
    sop.check(0 < len(pos) <= len(neg), "Need both ictal and nonictal training segments")
    return np.r_[pos, rng.choice(neg, size=len(pos), replace=False)]


def gaussian_focal(logits, cls):
    dist = (torch.arange(11,device=cls.device)[None,:]-cls[:,None]).abs()
    target = torch.exp(-.5*torch.minimum(dist,11-dist).float().square())
    prob = logits.sigmoid()
    # Stable nonnegative form of Eq. 9. Only the center is a positive.
    return torch.where(dist==0, (1-prob).pow(3)*F.softplus(-logits),
                       (1-target).pow(1.5)*prob.pow(3)*F.softplus(logits)).mean()


def loader(rows, scale, args, device):
    return v2.loader(v2.Windows(rows,scale), args, device)


@torch.no_grad()
def infer(net, dl, device, detect=False):
    net.eval()
    pred, det = [], []
    for x,_,_ in dl:
        f = net.features(x.to(device, non_blocking=True))
        pred.append(net.pred(f).softmax(1)[:,1].cpu().numpy())
        if detect:
            det.append(net.det(f).argmax(1).cpu().numpy())
    p = np.concatenate(pred)
    sop.check(np.isfinite(p).all(), "Nonfinite probability")
    return p, np.concatenate(det) if detect else None


def train(train_rows, val_rows, scale, args, device, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ds = v2.Windows(train_rows,scale)
    cats = np.concatenate([states(r) for r in train_rows])
    neg, pos = np.bincount(ds.y[ds.y>=0],minlength=2)
    sop.check(min(neg,pos)>0, "No labeled positive or negative")
    prevalence = float(pos/(neg+pos))
    alpha = prevalence if args.alpha=="paper" else 1.-prevalence
    weights = torch.tensor([1.-alpha,alpha],device=device,dtype=torch.float32)
    net = PDNet().to(device)
    opt = torch.optim.Adam(net.parameters(),lr=.001)
    ensemble = torch.zeros((len(ds),2),device=device)
    classes = torch.as_tensor(cats,device=device)
    val = loader(val_rows,scale,args,device)
    pred_idx = np.flatnonzero(ds.y>=-1)
    curve, best = [], -1.
    print(f"alpha={alpha:.6f} labeled +{pos} -{neg} unlabeled={len(pred_idx)-pos-neg}",flush=True)
    for epoch in range(1,args.epochs+1):
        net.train()
        det_idx = balanced_indices(cats,rng)
        # Union sampler: each prediction segment appears once per epoch.
        # Only the detection loss uses the balanced subset.
        selected = np.union1d(pred_idx,det_idx)
        rng.shuffle(selected)
        keep = torch.zeros(len(ds),dtype=torch.bool,device=device)
        keep[torch.as_tensor(det_idx,device=device)] = True
        dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, sampler=selected.tolist(),
                pin_memory=device.type=="cuda", num_workers=args.workers)
        ramp = 0. if epoch==1 else math.exp(-5*(1-min(1.,epoch/10))**2)
        epoch_sum = torch.zeros(3,device=device)
        for x,y,ix in dl:
            x, y, ix = (a.to(device,non_blocking=True) for a in (x,y,ix))
            h = net.features(x+.05*torch.randn_like(x))
            logits = net.pred(h)
            fl = v2.focal(logits,y.clamp_min(-1),weights)
            prob = logits.softmax(1)
            old = ensemble[ix]
            mse = logits.new_zeros(())
            if epoch > 1:
                mask = y==-1 if args.scope=="unlabeled" else y>=-1
                target = v2.history_target(old,epoch-1)
                mse = ((prob-target).square().sum(1)*mask).sum()/mask.sum().clamp_min(1)
            ensemble[ix] = .6*old + .4*prob.detach()
            use = keep[ix]
            gfl = logits.new_zeros(())
            if use.any():
                gfl = gaussian_focal(net.det(h[use]),classes[ix[use]])
            loss = fl + ramp*mse + gfl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            epoch_sum += torch.stack((fl.detach(),mse.detach(),gfl.detach()))
        vp,_ = infer(net,val,device)
        score = v2.auc(val.dataset.y,vp)
        sop.check(score is not None and torch.isfinite(epoch_sum).all(), "Invalid loss or validation AUC")
        curve.append(dict(epoch=epoch,val_auc=score,mean_batch_losses=(epoch_sum/len(dl)).tolist(),
                          det_per_class=len(det_idx)//2))
        print(f"  {epoch}/{args.epochs} valAUC={score:.4f} det pos=neg={len(det_idx)//2}",flush=True)
        if score>best:
            best, best_p, state, chosen = score,vp,copy.deepcopy(net.state_dict()),epoch
        elif epoch-chosen>=args.patience:
            break
    net.load_state_dict(state)
    return net,best_p,dict(alpha=alpha,best_epoch=chosen,curve=curve)


def gated(times, triggers, detected, width):
    """Offline causal switch. Prediction runs while idle. A seizure-confirming
    window holds the gate until the first negative window after confirmation.
    The current alarm may open the detector for the same completed segment.
    """
    result = np.zeros(len(times),dtype=bool)
    end = -1.
    running = confirmed = False
    ticks = 0
    active = np.zeros(len(times),dtype=bool)
    active[np.searchsorted(times,triggers)] = True
    for i,t in enumerate(times):
        if running and not confirmed and t>end:
            running = False
        if not running and active[i]:
            running,end = True,t+width
        if running:
            ticks += 1
            if detected[i]:
                confirmed = result[i] = True
            elif confirmed:
                running = confirmed = False
    return result,ticks


def detection(rows, cls, alarms=None, width=None):
    latency, duration, active, fa, n_events, offset = [],0.,0,0,0,0
    for r in rows:
        t = r.times
        section = cls[offset:offset+len(t)]
        offset += len(t)
        detected = (section>=4)&(section<=6)
        if alarms is not None:
            detected, ticks = gated(t,alarms[r.path.name],detected,width)
            active += ticks
        else:
            active += len(t)
        # One alert per contiguous ictal run. Score only an actual rising edge.
        start = t[detected & ~np.r_[False,detected[:-1]]]
        ictal = np.zeros(len(t),dtype=bool)
        matched = np.zeros(len(start),dtype=bool)
        for a,b in r.events:
            n_events += 1
            mask = (start>=a)&(start<b)
            matched |= mask
            ictal |= (t>=a)&(t<b)
            if mask.any():
                latency.append(float(start[mask][0]-a))
        fa += int((~matched).sum())
        duration += int((~ictal).sum())/1800
    return dict(events=n_events,hits=len(latency),fa=fa,hours=duration,latency=latency,
                active=active,total=offset)


def run_fold(old, dest, records, scale, cfg, args, device):
    saved = sop.read(old/"metrics.json")
    patient,i = old.parent.name,int(old.name[5:])
    sop.check(saved["patient"]==patient and saved["fold"]==i and saved["protocol"]==vars(cfg),old)
    splits = saved["files"]
    names = [f for part in ("train","validation","test") for f in splits[part]]
    sop.check(len(names)==len(set(names)) and set(names)==set(records), "EDF overlap or changed data")
    tr,va,te = [[records[f] for f in splits[part]] for part in ("train","validation","test")]
    seed = saved.get("seed",cfg.seed + 1000*sum(map(ord,patient)) + i)
    net,vp,fit = train(tr,va,scale,args,device,seed)
    fit["seed"] = seed
    th,vm = v2.calibrate(va,vp,cfg)
    # Select APT solely from the training records with events, never validation/test.
    train_events = [r for r in tr if r.events]
    tp,_ = infer(net,loader(train_events,scale,args,device),device)
    locked = {}
    for arm,value in (("fixed050",.5),("validation",th)):
        ta = sop.alarm_sets(v2,train_events,tp,value)
        apt,examples = sop.calibrate_sop(train_events,ta)
        locked[arm] = value,apt,examples
    dl = loader(te,scale,args,device)
    p,cls = infer(net,dl,device,True)
    with np.load(old/"scores.npz",allow_pickle=False) as z:
        sop.check(z["files"].tolist()==splits["test"] and np.array_equal(z["labels"],dl.dataset.y)
                  and np.array_equal(z["local_sec"],np.concatenate([r.times for r in te])),
                  "Test cache changed since V2")
    result = dict(patient=patient,fold=i,files=splits,fit=fit,validation=vm,
                  auc=v2.auc(dl.dataset.y,p),detection=detection(te,cls))
    for arm,(value,apt,examples) in locked.items():
        alarms = sop.alarm_sets(v2,te,p,value)
        info,events = sop.compare(patient,i,arm,value,apt,te,alarms,len(examples),
                                  sum(e["lead"] is not None for e in examples))
        sop.check([(e["file"],e["onset_sec"]) for e in events] ==
                  [(e["file"],e["onset_sec"]) for e in saved["test"]["details"]],"Event mismatch")
        result[arm] = dict(info=info,events=events,training=examples,alarms=alarms,
                           two_stage=detection(te,cls,alarms,info["sop_sec"]))
    dest.mkdir(exist_ok=True,parents=True)
    torch.save(dict(state=net.cpu().state_dict(),patient=patient,fold=i,scale=scale,
                    fs=v2.FS,channels=v2.CHANNELS,alpha=fit["alpha"],protocol=vars(cfg),
                    arms={a:result[a]["info"] for a in locked}),dest/"model.pt")
    np.savez_compressed(dest/"scores.npz",pred=p,det_class=cls,labels=dl.dataset.y,
                        files=splits["test"],file_index=dl.dataset.ids,
                        local_sec=np.concatenate([r.times for r in te]))
    v2.write_json(dest/"result.json",result)
    return result


def det_summary(items):
    n = sum(x["events"] for x in items)
    hits = sum(x["hits"] for x in items)
    fa = sum(x["fa"] for x in items)
    hours = sum(x["hours"] for x in items)
    delays = [d for x in items for d in x["latency"]]
    return dict(hits=hits,events=n,sn=hits/n,fa=fa,far_h=fa/hours if hours else None,
                mean_latency_sec=mean(delays) if delays else None,
                detector_fraction=sum(x["active"] for x in items)/sum(x["total"] for x in items))


def report(results,total):
    print(f"Completed {len(results)}/{total} folds",flush=True)
    if not results:
        return
    out = dict(complete=len(results)==total,folds=len(results))
    aucs = [r["auc"] for r in results if r["auc"] is not None]
    out["mean_fold_auc"] = mean(aucs) if aucs else None
    print("Mean test fold AUC:",out["mean_fold_auc"])
    for arm in ("fixed050","validation"):
        infos = [r[arm]["info"] for r in results]
        events = [e for r in results for e in r[arm]["events"]]
        print(f"\nPrediction | {arm}")
        for pat in sorted({f["patient"] for f in infos}):
            subset = [f for f in infos if f["patient"]==pat]
            print(f"{pat}: adaptive {sum(f['adaptive'] for f in subset)}/{sum(f['events'] for f in subset)}"
                  f" FA={sum(f['fa'] for f in subset)}")
        out[arm] = sop.summarize(infos,events)
        out[arm]["two_stage"] = det_summary([r[arm]["two_stage"] for r in results])
        print("Two-stage:",out[arm]["two_stage"])
    out["detection"] = det_summary([r["detection"] for r in results])
    print("Detection alone:",out["detection"])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--v2",type=Path,default=sop.BASE/"pdnet_prediction_01/full")
    ap.add_argument("--root",type=Path)
    ap.add_argument("--out",type=Path)
    ap.add_argument("--patients",default="chb01,chb03,chb10")
    ap.add_argument("--alpha",choices=("paper","inverse"),default="paper")
    ap.add_argument("--scope",choices=("unlabeled","all"),default="unlabeled")
    ap.add_argument("--epochs",type=int,default=30)
    ap.add_argument("--patience",type=int,default=6)
    ap.add_argument("--batch-size",type=int,default=256)
    ap.add_argument("--workers",type=int,default=0)
    ap.add_argument("--max-folds",type=int,default=0,help="Per patient, 0 = all")
    ap.add_argument("--summary",action="store_true")
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--cpu",action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(min(4,torch.get_num_threads()))
    architecture()
    if args.check:
        return
    out = args.out or sop.BASE/("pdnet_route_a_joint_01/"+args.alpha)
    manifest = out/"experiment.json"
    if args.summary:
        todo = sop.read(manifest)["folds"]
        report([sop.read(out/p/"result.json") for p in todo if (out/p/"result.json").is_file()],len(todo))
        return
    sop.check(min(args.batch_size,args.epochs,args.patience)>0 and min(args.max_folds,args.workers)>=0,
              "Invalid training settings")
    device = torch.device("cpu" if args.cpu else "cuda:0")
    sop.check(args.cpu or torch.cuda.is_available(),"CUDA unavailable; check GPU selection")
    meta,baseline = sop.read(args.v2/"config.json"),sop.read(args.v2/"summary.json")
    cfg = SimpleNamespace(**meta["protocol"])
    sop.check(baseline["complete"] and (cfg.sop_sec,cfg.sph_sec,cfg.k,cfg.n)==(300,0,9,15),
              "Expected a complete V2 5-min 9/15 run")
    root = args.root or Path(meta["root"])
    names = meta["patients"] if args.patients=="all" else list(dict.fromkeys(args.patients.split(",")))
    sop.check(names and set(names)<=set(meta["patients"]),"Invalid patient set")
    todo = []
    for patient in names:
        files = sorted((args.v2/patient).glob("fold_*/metrics.json"))
        sop.check(len(files)==baseline["by_patient"][patient]["folds"]>0,"Missing V2 partitions")
        seen = set()
        for path in files:
            tests = sop.read(path)["files"]["test"]
            sop.check(not seen.intersection(tests),"Repeated outer test file")
            seen.update(tests)
        todo.extend(patient+"/"+p.parent.name for p in files[:args.max_folds or None])
    config = dict(version=1,folds=todo,alpha=args.alpha,scope=args.scope,epochs=args.epochs,
                  patience=args.patience,batch_size=args.batch_size,root=str(root.resolve()),
                  v2=str(args.v2.resolve()),protocol=vars(cfg))
    out.mkdir(exist_ok=True,parents=True)
    if manifest.exists():
        sop.check(sop.read(manifest)==config,"Settings changed: choose a new --out")
    else:
        sop.check(not any(out.iterdir()),"Choose an empty --out")
        v2.write_json(manifest,config)
    print(f"Output: {out} | {args.alpha} | {args.scope} | {device}",flush=True)
    last,results = None,[]
    for rel in todo:
        folder = out/rel
        patient = folder.parent.name
        if (folder/"result.json").exists():
            result = sop.read(folder/"result.json")
        else:
            if patient!=last:
                rec,scale = v2.load_records(root/patient,cfg)
                records = {r.path.name:r for r in rec}
                last = patient
            print(rel,flush=True)
            result = run_fold(args.v2/rel,folder,records,scale,cfg,args,device)
        results.append(result)
        print(f"{len(results)}/{len(todo)} {rel} Sn hits (0.5/val) "
              f"{result['fixed050']['info']['adaptive']}/{result['validation']['info']['adaptive']}",
              flush=True)
    v2.write_json(out/"summary.json",report(results,len(todo)))


if __name__=="__main__":
    main()
