"""Second prospectively gated experiment, reusing first-round training and inference."""
import json
import hashlib
import time
from unittest.mock import patch

import numpy as np
import torch
import d3_run as d
from d3_choose import apply,select
import own_model as m

ROOT=m.BASE/"texture_round"
RUN=ROOT/"runs"
RUN.mkdir(exist_ok=True,parents=True)
P=json.loads((m.BASE/"texture_protocol.json").read_text())
m.DIMS["texture"]=3072


def feature(k,split,location=None):
    if k!="texture":return d.feature(k,split,location)
    with patch.object(m,"OUT",location or ROOT),patch.object(m,"RUN",RUN):
        return m.features(k,split)


def read_csv(path):
    import csv
    with path.open(newline="") as f:return list(csv.DictReader(f))


def train():
    prev=json.loads((d.RUN/"selection.json").read_text());prev_choice=prev["primary"]
    labels=m.rows("train");valid=m.rows("valid")
    y=m.targets(labels);yv=np.array([float(r["Score"]) for r in valid])
    categories=sorted({r["Artistic Categories"] for r in labels})
    styles=torch.tensor([categories.index(r["Artistic Categories"]) for r in labels],device="cuda")
    mean=y.nanmean(0);sd=(y-mean).square().nanmean(0).sqrt().clamp_min(.01)
    hashes={n:d.sha(m.BASE/n) for n in ("texture_protocol.json","texture_run.py","texture_extract.py","d3_run.py","d3_choose.py","own_model.py","train.csv","valid.csv")}
    signature=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    m.atomic(RUN/"environment.json",dict(source=hashes,signature=signature,gpu=torch.cuda.get_device_name()))
    xt={};xv={}
    for name,keys in P["variants"].items():
        for k in keys:
            if k not in xt:xt[k]=feature(k,"train");xv[k]=feature(k,"valid")
        with patch.object(d,"RUN",RUN),patch.object(d,"ROOT",ROOT),patch.object(d,"P",P):
            for seed in P["seeds"]:
                d.train_head(name,seed,[xt[k] for k in keys],[xv[k] for k in keys],y,yv,styles,len(categories),mean,sd,signature)
    pool={k:np.mean([np.load(RUN/f"{k}-{s}-valid.npy") for s in P["seeds"]],axis=0).astype(float) for k in P["variants"]}
    pool["both"]=np.mean(list(pool.values()),axis=0)
    prevval=read_csv(d.RUN/"valid_predictions.csv")
    assert [r["filename"] for r in prevval]==[r["filename"] for r in valid]
    w=prev_choice["weight"]
    anchor=np.array([(1-w)*float(r["prior"])+w*float(r[prev_choice["architecture"]]) for r in prevval])
    lock,trials=select(anchor,pool,yv,P)
    lock.update(eligible=bool(lock["feasible"] and lock["primary"]["cross_plcc"]>prev_choice["cross_plcc"]),
                old_selection=d.sha(d.RUN/"selection.json"),weights={f.name:d.sha(f) for f in RUN.glob("*.pt")},source_signature=signature)
    d.write_csv(RUN/"valid_predictions.csv",dict(filename=[r["filename"] for r in valid],truth=yv,anchor=anchor,**pool))
    m.atomic(RUN/"validation_trials.json",trials)
    m.atomic(RUN/"selection.json",lock)
    print("LOCK",lock["eligible"],lock["primary"],flush=True)


def infer(lock,f):
    assert d.sha(d.RUN/"selection.json")==lock["old_selection"]
    previous=d.infer(json.loads((d.RUN/"selection.json").read_text()),f)
    choice=lock["primary"];preds=[]
    for name,keys in P["variants"].items():
        if choice["architecture"] not in (name,"both"):continue
        seeds=[]
        for s in P["seeds"]:
            path=RUN/f"{name}-{s}.pt"
            assert d.sha(path)==lock["weights"][path.name]
            state=torch.load(path,map_location="cuda",weights_only=True)
            net=m.Scorer(keys,state["num_styles"]).cuda()
            net.load_state_dict(state["model"])
            seeds.append(m.predict(net,[f[k] for k in keys],state["mean"],state["sd"])[:,0])
        preds.append(np.mean(seeds,axis=0).astype(float))
    fresh=np.mean(preds,axis=0);w=choice["weight"]
    raw=(1-w)*previous["raw"]+w*fresh
    return dict(prior=previous["prior"],round1=previous["primary"],anchor=previous["raw"],texture_heads=fresh,
                raw=raw,primary=apply(raw,choice["curve"]))


def evaluate():
    lock=json.loads((RUN/"selection.json").read_text())
    if not lock["eligible"]:
        m.atomic(RUN/"complete.json",dict(evaluated=False,selection=d.sha(RUN/"selection.json")));return
    from texture_extract import extract
    extract(["test"])
    assert d.sha(RUN/"stats-texture.pt")==lock["weights"]["stats-texture.pt"]
    scored=infer(lock,{k:feature(k,"test") for k in P["variants"]["full"]})
    rows=m.rows("test");assert len(rows)==1002
    d.write_csv(RUN/"test_predictions.csv",dict(filename=[r["filename"] for r in rows],**scored))
    m.atomic(RUN/"scored.json",dict(selection=d.sha(RUN/"selection.json"),predictions=d.sha(RUN/"test_predictions.csv")))


if __name__=="__main__":
    if not (RUN/"selection.json").exists():train()
    torch.cuda.empty_cache()
    if not (RUN/"scored.json").exists():evaluate()
