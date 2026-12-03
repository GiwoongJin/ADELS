"""Pinned DINOv3-H+ features from the entire letterboxed artwork, in split order."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from extract_hr import BASE, Paintings
import timm

ROOT = BASE / "dinov3_study"
ROOT.mkdir(exist_ok=True)
REPO = "timm/vit_huge_plus_patch16_dinov3.lvd1689m"
REV = "dd0addc09788111fa893d24799a44744ba022eee"


@torch.inference_mode()
def extract(splits, dest=ROOT):
    todo=[s for s in splits if not (dest/f"v3-{s}.npy").exists()]
    if not todo: return
    model=timm.create_model(f"hf-hub:{REPO}@{REV}",pretrained=True,img_size=448).eval().requires_grad_(False).bfloat16().cuda()
    assert model.num_features==1280
    layers=[(len(model.blocks)*i)//4-1 for i in (1,2,3,4)]
    mean=torch.tensor(model.pretrained_cfg["mean"],device="cuda").view(1,3,1,1)
    std=torch.tensor(model.pretrained_cfg["std"],device="cuda").view(1,3,1,1)
    print(REPO,REV,len(model.blocks),layers,flush=True)
    for split in todo:
        data=Paintings(split,448)
        path=dest/f"v3-{split}.npy"
        marker=path.with_suffix(".progress")
        start=int(marker.read_text()) if marker.exists() else 0
        part=path.with_suffix(".partial")
        out=np.lib.format.open_memmap(part,mode="r+" if start else "w+",dtype="float16",shape=(len(data),25,1280))
        batches=DataLoader(Subset(data,range(start,len(data))),batch_size=12,num_workers=3,pin_memory=True)
        for i,batch in enumerate(batches):
            x=((batch.cuda(non_blocking=True).float()/255-mean)/std).bfloat16()
            last,stages=model.forward_intermediates(x,indices=layers,output_fmt="NCHW")
            raw=[v.flatten(2).float() for v in stages]
            stats=[a for v in raw for a in (v.mean(2),v.std(2,correction=0))]
            grid=last[:,model.num_prefix_tokens:].transpose(1,2).reshape(len(x),1280,28,28).float()
            cells=F.adaptive_avg_pool2d(grid,(4,4)).flatten(2).transpose(1,2)
            values=torch.cat([torch.stack([*stats,last[:,0].float()],1),cells],1).half().cpu().numpy()
            assert np.isfinite(values).all()
            out[start:start+len(x)]=values
            start+=len(x)
            if i%48==0 or start==len(data):
                out.flush()
                tmp=marker.with_suffix(".tmp");tmp.write_text(str(start));os.replace(tmp,marker)
                print(split,start,len(data),flush=True)
        del out
        os.replace(part,path)


if __name__=="__main__":extract(sys.argv[1:] or ["train","valid"])
