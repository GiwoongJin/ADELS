"""Joint ordinal and regression training from official expert annotations only."""
import copy
import csv
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr
from torch import nn
from torch.nn import functional as F

BASE=Path("/content/apdd_neural")
OUT=BASE/"independent"
RUN=OUT/"runs"
RUN.mkdir(exist_ok=True,parents=True)
P=json.loads((BASE/"own_protocol.json").read_text())
DIMS={"sig":1024,"dino":1024,"giant":1536,"pe":1536}


def atomic(path,obj,kind="json"):
    temp=path.with_suffix(".tmp")
    if kind=="pt":torch.save(obj,temp)
    else:temp.write_text(json.dumps(obj,indent=2,allow_nan=False))
    os.replace(temp,path)


def rows(split):
    with (BASE/f"{split}.csv").open(encoding="latin1",newline="") as f:
        return list(csv.DictReader(f))


def targets(table):
    cols=list(table[0])[2:]
    return torch.tensor([[float(r[c]) if r[c].strip() else np.nan for c in cols] for r in table],device="cuda")


def features(key,split):
    loc=BASE/"challenge" if key in ("sig","dino") else OUT
    src=loc/f"{key}-{split}.npy"
    while not src.exists():time.sleep(5)
    x=torch.from_numpy(np.load(src)).cuda()
    path=RUN/f"stats-{key}.pt"
    if not path.exists():
        assert split=="train"
        # Accumulate in chunks to keep the L4 free for the next encoder.
        su=torch.zeros_like(x[0],dtype=torch.float32);sq=torch.zeros_like(su)
        for part in x.split(128):
            v=part.float();su+=v.sum(0);sq+=v.square().sum(0)
        avg=su/len(x);std=(sq/len(x)-avg.square()).clamp_min(0).sqrt()
        atomic(path,{"mean":avg.cpu(),"sd":std.maximum(.15*std.mean(1,keepdim=True)).clamp_min(.0001).cpu()},"pt")
    s=torch.load(path,map_location="cuda",weights_only=True)
    for chunk in x.split(128):chunk.copy_(((chunk.float()-s["mean"])/s["sd"]).clamp(-8,8))
    return x


class Reader(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.summary=nn.Linear(d,64)
        self.spatial=nn.Linear(d,64)
        self.gates=nn.Linear(64,4)
        self.read=nn.Sequential(nn.LayerNorm(18*64),nn.Linear(18*64,144),nn.GELU(),nn.Dropout(.18))

    def forward(self,x):
        h=F.gelu(self.summary(x[:,:9]))
        grid=F.gelu(self.spatial(x[:,9:]))
        quadrants=grid.reshape(-1,2,2,2,2,64).mean((2,4)).reshape(-1,4,64)
        attended=self.gates(grid).transpose(1,2).softmax(-1)@grid
        spread=grid.float().std(1,correction=0).to(grid.dtype)[:,None]
        return self.read(torch.cat([h,quadrants,attended,spread],1).flatten(1))


class Scorer(nn.Module):
    def __init__(self,keys,num_styles):
        super().__init__()
        self.readers=nn.ModuleList(Reader(DIMS[k]) for k in keys)
        self.mixer=nn.Sequential(nn.LayerNorm(144*len(keys)),nn.Dropout(.22),nn.Linear(144*len(keys),256),nn.GELU())
        self.attr=nn.Linear(256,11)
        self.level=nn.Linear(256,10)
        self.style=nn.Linear(256,num_styles)
        self.experts=nn.Linear(256,num_styles)

    def forward(self,x):
        h=self.mixer(torch.cat([r(v) for r,v in zip(self.readers,x)],1))
        styles=self.style(h).float()
        raw=self.attr(h).float()
        offset=(styles.softmax(-1)*self.experts(h).float()).sum(1)
        return torch.cat([(raw[:,0]+.35*offset)[:,None],raw[:,1:]],1),self.level(h).float(),styles


def scores(out,mean,sd):
    reg,logits,_=out
    a=reg*sd+mean
    expected=logits.softmax(1)@torch.arange(1,11,device=logits.device,dtype=torch.float32)
    return torch.cat([(.72*a[:,0]+.28*expected)[:,None],a[:,1:]],1)


def loss_for(out,y,styles,mean,sd,use_rank):
    reg,logits,sty=out
    std=(y-mean)/sd
    mask=std.isfinite()
    elt=F.smooth_l1_loss(reg,std.nan_to_num(),reduction="none")
    dim=(mask*elt).sum(0)/mask.sum(0).clamp_min(1)
    # Adjacent-bin interpolation uses the score itself, so the target mean equals the MOS.
    bins=torch.arange(1,11,device=y.device)
    distribution=(1-(y[:,0,None]-bins).abs()).clamp_min(0)
    ce=-(distribution*logits.log_softmax(1)).sum(1).mean()
    pred=scores(out,mean,sd)[:,0]; gt=y[:,0]
    corr=F.cosine_similarity(pred-pred.mean(),gt-gt.mean(),dim=0)
    loss=.66*dim[0]+.34*dim[1:].mean()+.22*ce+.20*(1-corr)+.055*F.cross_entropy(sty,styles)
    if use_rank:
        dy=gt[:,None]-gt[None,:]; dp=pred[:,None]-pred[None,:]
        close=(dy>=.25)&(dy<=1.5)
        w=close.float()*(1+2*(styles[:,None]==styles[None,:]).float())
        loss+=.24*(F.softplus(-dp/.65)*w).sum()/w.sum().clamp_min(1)
    return loss


@torch.inference_mode()
def predict(model,x,mean,sd):
    model.eval()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        return torch.cat([scores(model([v[i:i+128] for v in x]),mean,sd)
                          for i in range(0,len(x[0]),128)]).cpu().numpy()


def fit(name,seed,keys,xt,xv,y,yv,styles,nstyles,mean,sd,signature):
    tag=f"{name}-{seed}"
    history=RUN/f"{tag}.json";bestfile=RUN/f"{tag}.pt"
    if history.exists():return
    torch.manual_seed(seed)
    model=Scorer(keys,nstyles).cuda()
    ema=copy.deepcopy(model).requires_grad_(False)
    opt=torch.optim.AdamW(model.parameters(),lr=.00052,weight_decay=.04)
    record=[];best=-2.;resume=RUN/"rolling.pt"
    if resume.exists():
        state=torch.load(resume,map_location="cpu",weights_only=True)
        if state["tag"]==tag:
            assert state["signature"]==signature
            model.load_state_dict(state["model"]);ema.load_state_dict(state["ema"]);opt.load_state_dict(state["opt"])
            record=state["history"];best=state["best"]
    batch=P["batch"]; steps=math.ceil(len(y)/batch)
    for epoch in range(len(record),P["epochs"]):
        torch.manual_seed(seed+epoch+1)
        model.train()
        for j,idx in enumerate(torch.randperm(len(y),device="cuda").split(batch)):
            progress=(epoch+j/steps)/P["epochs"]
            lr=.00052*min(1.,(epoch*steps+j+1)/steps)*(.04+.96*(1+math.cos(math.pi*progress))*.5)
            opt.param_groups[0]["lr"]=lr;opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                out=model([t[idx] for t in xt])
            loss=loss_for(out,y[idx],styles[idx],mean,sd,P["variants"][name]["ranking"])
            assert torch.isfinite(loss)
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),1.);opt.step()
            with torch.no_grad():
                decay=min(.982,1-1/(epoch*steps+j+1))
                torch._foreach_lerp_(list(ema.parameters()),list(model.parameters()),1-decay)
        p=predict(ema,xv,mean,sd)
        rho=float(spearmanr(yv,p[:,0]).statistic)
        assert math.isfinite(rho);record.append(rho)
        if rho>best:
            best=rho
            atomic(bestfile,dict(model=ema.state_dict(),mean=mean,sd=sd,epoch=epoch+1,signature=signature,
                                 num_styles=nstyles,keys=keys),"pt")
            np.save(OUT/f"{tag}-val.npy",p)
        atomic(resume,dict(tag=tag,signature=signature,model=model.state_dict(),ema=ema.state_dict(),opt=opt.state_dict(),
                           history=record,best=best),"pt")
    atomic(history,dict(best=best,history=record))
    print(tag,best,flush=True)


def train():
    table=rows("train");y=targets(table)
    assert len(y)==8019 and y[:,0].isfinite().all() and y[:,0].min()>=1 and y[:,0].max()<=10
    labels=sorted({r["Artistic Categories"] for r in table})
    styles=torch.tensor([labels.index(r["Artistic Categories"]) for r in table],device="cuda")
    yv=targets(rows("valid"))[:,0].cpu().numpy()
    mean=y.nanmean(0);sd=(y-mean).square().nanmean(0).sqrt().clamp_min(.01)
    files=["own_model.py","own_protocol.json","giant_features.py","extract_hr.py","train.csv","valid.csv"]
    hashes={f:hashlib.sha256((BASE/f).read_bytes()).hexdigest() for f in files}
    sig=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    atomic(RUN/"environment.json",dict(hashes=hashes,signature=sig,styles=labels,gpu=torch.cuda.get_device_name(),
                                      torch=str(torch.__version__),cuda=torch.version.cuda))
    x={s:{} for s in ("train","valid")}
    for name,config in P["variants"].items():
        keys=config["keys"]
        for k in keys:
            for s in x:
                if k not in x[s]:x[s][k]=features(k,s)
        for seed in P["seeds"]:
            fit(name,seed,keys,[x["train"][k] for k in keys],[x["valid"][k] for k in keys],
                y,yv,styles,len(labels),mean,sd,sig)
    atomic(RUN/"fit-complete.json",dict(signature=sig))


if __name__=="__main__":train()
