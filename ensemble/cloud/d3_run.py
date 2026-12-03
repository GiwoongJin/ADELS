"""Train image scoring heads, seal validation choices, then evaluate the locked test."""
import copy
import csv
import hashlib
import json
import math
import os
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F
import own_model as m
from own_eval import score_features as old_scores
from d3_choose import metrics,apply,select

ROOT=m.BASE/"dinov3_study"
RUN=ROOT/"runs"
RUN.mkdir(exist_ok=True,parents=True)
P=json.loads((m.BASE/"d3_protocol.json").read_text())
m.DIMS["v3"]=1280


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def feature(key,split,location=None):
    with ExitStack() as ctx:
        if key=="v3":
            ctx.enter_context(patch.object(m,"RUN",RUN))
            ctx.enter_context(patch.object(m,"OUT",location or ROOT))
        elif location:
            ctx.enter_context(patch.object(m,"OUT",location))
            ctx.enter_context(patch.object(m,"BASE",location))
        return m.features(key,split)


def write_csv(path,columns):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",newline="") as f:
        w=csv.writer(f);w.writerow(columns);w.writerows(zip(*columns.values(),strict=True))
    os.replace(tmp,path)


def train_head(name,seed,xt,xv,y,yv,styles,nclass,mean,sd,signature):
    tag=f"{name}-{seed}"
    weights=RUN/f"{tag}.pt"
    log=RUN/f"{tag}.json"
    if log.exists():
        assert json.loads(log.read_text())["signature"]==signature
        return
    keys=P["variants"][name]
    torch.manual_seed(seed)
    net=m.Scorer(keys,nclass).cuda()
    ema=copy.deepcopy(net).requires_grad_(False)
    opt=torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.04)
    history=[];best=-2.
    rolling=ROOT/"rolling.pt"
    if rolling.exists():
        s=torch.load(rolling,map_location="cpu",weights_only=True)
        if s["tag"]==tag:
            assert signature==s["signature"]
            net.load_state_dict(s["net"]);ema.load_state_dict(s["ema"]);opt.load_state_dict(s["opt"])
            history=s["history"];best=s["best"]
        del s
    steps=math.ceil(len(y)/128)
    for epoch in range(len(history),P["epochs"]):
        net.train();torch.manual_seed(seed+epoch+1)
        for i,ids in enumerate(torch.randperm(len(y),device="cuda").split(128)):
            t=epoch*steps+i
            opt.param_groups[0]["lr"]=.0005*min(1.,(t+1)/steps)*(.06+.94*(1+math.cos(math.pi*t/(steps*P["epochs"])))/2)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                head=net([v[ids] for v in xt])
            pred=m.scores(head,mean,sd)[:,0];target=y[ids,0]
            corr=F.cosine_similarity(pred-pred.mean(),target-target.mean(),dim=0)
            loss=m.loss_for(head,y[ids],styles[ids],mean,sd,False)+.38*(1-corr)+.25*((pred-target)/sd[0]).square().mean()
            assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.);opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()),list(net.parameters()),max(.018,1/(t+1)))
        val=m.predict(ema,xv,mean,sd)[:,0]
        scores=metrics(val,yv)
        objective=(scores["srocc"]+scores["plcc"])/2
        history.append(scores)
        if objective>best:
            best=objective
            m.atomic(weights,dict(model=ema.state_dict(),keys=keys,num_styles=nclass,mean=mean,sd=sd,
                                  epoch=epoch+1,signature=signature),"pt")
            np.save(RUN/(tag+"-valid.npy"),val)
        m.atomic(rolling,dict(tag=tag,signature=signature,net=net.state_dict(),ema=ema.state_dict(),
                              opt=opt.state_dict(),history=history,best=best),"pt")
    m.atomic(log,dict(signature=signature,best=best,history=history))
    print(tag,best,flush=True)


def training():
    table=m.rows("train");val=m.rows("valid")
    y=m.targets(table);v=np.array([float(r["Score"]) for r in val])
    assert len(y)==8019 and len(v)==1002
    cats=sorted({r["Artistic Categories"] for r in table})
    styles=torch.tensor([cats.index(r["Artistic Categories"]) for r in table],device="cuda")
    mean=y.nanmean(0);sd=(y-mean).square().nanmean(0).sqrt().clamp_min(.01)
    manifest={n:sha(m.BASE/n) for n in ("d3_run.py","d3_choose.py","d3_extract.py","d3_protocol.json",
                "own_model.py","own_eval.py","extract_hr.py","giant_features.py","train.csv","valid.csv")}
    sig=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    m.atomic(RUN/"environment.json",dict(source=manifest,signature=sig,gpu=torch.cuda.get_device_name(),
              torch=str(torch.__version__),cuda=torch.version.cuda))
    train={};valid={}
    for name,keys in P["variants"].items():
        for k in keys:
            if k not in train:train[k]=feature(k,"train");valid[k]=feature(k,"valid")
        for seed in P["seeds"]:
            train_head(name,seed,[train[k] for k in keys],[valid[k] for k in keys],y,v,styles,len(cats),mean,sd,sig)
    pool={n:np.mean([np.load(RUN/f"{n}-{s}-valid.npy") for s in P["seeds"]],axis=0).astype(float) for n in P["variants"]}
    pool["both"]=np.mean(list(pool.values()),axis=0)
    previous=np.mean([np.load(m.OUT/f"four_control-{s}-val.npy")[:,0] for s in P["seeds"]],axis=0).astype(float)
    lock,grid=select(previous,pool,v,P)
    weights={p.name:sha(p) for p in RUN.glob("*.pt")}
    lock.update(weights=weights,old_selection=sha(m.RUN/"selection.json"),source_signature=sig)
    write_csv(RUN/"valid_predictions.csv",dict(filename=[r["filename"] for r in val],truth=v,prior=previous,**pool))
    m.atomic(RUN/"validation_trials.json",grid)
    m.atomic(RUN/"selection.json",lock)
    print("LOCK",json.dumps(lock["primary"]),lock["feasible"],flush=True)


def infer(lock,f):
    old=json.loads((m.RUN/"selection.json").read_text());assert sha(m.RUN/"selection.json")==lock["old_selection"]
    names=P["variants"]["five"][:-1]
    prior=np.mean(old_scores(old,[f[k] for k in names]),axis=0)[:,0].astype(float)
    choice=lock["primary"];preds={}
    for name,keys in P["variants"].items():
        if choice["architecture"] not in (name,"both"):continue
        vals=[]
        for s in P["seeds"]:
            path=RUN/f"{name}-{s}.pt";assert sha(path)==lock["weights"][path.name]
            state=torch.load(path,map_location="cuda",weights_only=True)
            net=m.Scorer(keys,state["num_styles"]).cuda()
            net.load_state_dict(state["model"])
            vals.append(m.predict(net,[f[k] for k in keys],state["mean"],state["sd"])[:,0])
        preds[name]=np.mean(vals,axis=0).astype(float)
    fresh=np.mean(list(preds.values()),axis=0)
    raw=prior*(1-choice["weight"])+choice["weight"]*fresh
    return dict(prior=prior,dinov3_heads=fresh,raw=raw,primary=apply(raw,choice["curve"]),control=apply(prior,lock["control"]["curve"]))


def evaluate():
    lock=json.loads((RUN/"selection.json").read_text())
    from d3_extract import extract
    extract(["test"])
    profile=json.loads((m.RUN/"selection.json").read_text())
    for key,h in profile["normalization_hash"].items():assert sha(m.RUN/f"stats-{key}.pt")==h
    assert sha(RUN/"stats-v3.pt")==lock["weights"]["stats-v3.pt"]
    f={k:feature(k,"test") for k in P["variants"]["five"]}
    pred=infer(lock,f)
    table=m.rows("test");names=[r["filename"] for r in table]
    assert len(set(names))==len(names)==1002
    write_csv(RUN/"test_predictions.csv",dict(filename=names,**pred))
    m.atomic(RUN/"scored.json",dict(selection=sha(RUN/"selection.json"),predictions=sha(RUN/"test_predictions.csv")))


if __name__=="__main__":
    if not (RUN/"selection.json").exists():training()
    torch.cuda.empty_cache()
    if not (RUN/"scored.json").exists():evaluate()
