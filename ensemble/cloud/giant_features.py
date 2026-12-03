"""Whole-painting features from two general-purpose encoders with pinned weights."""
import json
import math
import os
import sys
from pathlib import Path

from extract_hr import BASE, Paintings
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset

OUT=BASE/"independent"
OUT.mkdir(exist_ok=True)
MODELS={
    "giant":("google/siglip2-giant-opt-patch16-384","a713301b217d38485fb2204c808367d10bc3cc40",384),
    "pe":("timm/vit_pe_core_gigantic_patch14_448.fb","fb096c09d13bd2e3827aed4dbdffb8a6b8e0c10b",448)
}


def load(key):
    repo,revision,_=MODELS[key]
    if key=="giant":
        from transformers import SiglipVisionModel
        return SiglipVisionModel.from_pretrained(repo,revision=revision,torch_dtype=torch.bfloat16,
            attn_implementation="sdpa").eval().requires_grad_(False).cuda()
    import timm
    return timm.create_model("hf-hub:"+repo+"@"+revision,pretrained=True).eval().requires_grad_(False).bfloat16().cuda()


@torch.inference_mode()
def represent(model,key,x):
    if key=="giant":
        out=model(x,output_hidden_states=True)
        stages=[out.hidden_states[i] for i in (10,20,30,40)]
        final,pool=out.last_hidden_state,out.pooler_output
    else:
        final,stages=model.forward_intermediates(x,indices=[11,24,36,49],output_fmt="NLC")
        pool=model.forward_head(final,pre_logits=True)
        final=final[:,model.num_prefix_tokens:]
    h=final.float()
    side=math.isqrt(h.shape[1])
    assert side*side==h.shape[1]
    vec=[]
    for stage in stages:
        stage=stage.float()
        vec.extend([stage.mean(1),stage.std(1,correction=0)])
    grid=F.adaptive_avg_pool2d(h.transpose(1,2).reshape(len(x),1536,side,side),(4,4))
    pooled=F.pad(pool.float(),(0,1536-pool.shape[-1]))
    return torch.cat([torch.stack(vec+[pooled],1),grid.flatten(2).transpose(1,2)],1)


def extract(key,splits):
    model=load(key)
    for split in splits:
        dest=OUT/f"{key}-{split}.npy"
        if dest.exists():continue
        ds=Paintings(split,MODELS[key][2])
        progress=dest.with_suffix(".progress")
        start=int(progress.read_text()) if progress.exists() else 0
        temp=dest.with_suffix(".partial")
        data=np.lib.format.open_memmap(temp,mode="r+" if start else "w+",dtype=np.float16,shape=(len(ds),25,1536))
        batches=DataLoader(Subset(ds,range(start,len(ds))),batch_size=8,num_workers=3,pin_memory=True)
        for i,x in enumerate(batches):
            x=(x.cuda().float()/127.5-1).bfloat16()
            v=represent(model,key,x).half().cpu().numpy()
            assert np.isfinite(v).all()
            data[start:start+len(v)]=v
            start+=len(v)
            if i%64==0 or start==len(ds):
                data.flush()
                marker=progress.with_suffix(".tmp")
                marker.write_text(str(start));os.replace(marker,progress)
                print(key,split,start,len(ds),flush=True)
        del data
        os.replace(temp,dest)


if __name__=="__main__":
    for key in MODELS:
        extract(key,sys.argv[1:] or ["train","valid"])
