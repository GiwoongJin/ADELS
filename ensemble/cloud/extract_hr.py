"""Whole-frame, multi-depth visual features on the official ordered split."""
import csv
import hashlib
import io
import json
import math
import os
import sys
import zipfile
from pathlib import Path

sys.path.insert(0,"/content/apdd_libraries")
import numpy as np
import torch
from PIL import Image,ImageOps
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader,Subset
from transformers import Dinov2Model,SiglipVisionModel

BASE=Path("/content/apdd_neural")
OUT=BASE/"challenge"
OUT.mkdir(exist_ok=True)
ENCODERS={
    "sig":("google/siglip2-large-patch16-384","1b426889ea62b5a72bf9839009a1b184bfc9c178",384),
    "dino":("facebook/dinov2-large","47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",448),
}


def rows(split):
    with (BASE/f"{split}.csv").open(encoding="latin1",newline="") as f:
        return list(csv.DictReader(f))


class Paintings(Dataset):
    def __init__(self,split,size):
        self.names=[r["filename"].strip() for r in rows(split)]
        self.size=size
        self.archive=None

    def __len__(self):
        return len(self.names)

    def __getitem__(self,i):
        if self.archive is None:
            self.archive=zipfile.ZipFile(BASE/"APDDv2-images.zip")
        with Image.open(io.BytesIO(self.archive.read(self.names[i]))) as src:
            im=ImageOps.exif_transpose(src).convert("RGB")
            frame=ImageOps.contain(im,(self.size,self.size),Image.Resampling.BICUBIC)
            canvas=Image.new("RGB",(self.size,self.size),(124,116,104))
            canvas.paste(frame,((self.size-frame.width)//2,(self.size-frame.height)//2))
        return torch.from_numpy(np.asarray(canvas).copy()).permute(2,0,1)


@torch.inference_mode()
def extract(key,splits):
    repo,rev,size=ENCODERS[key]
    cls=SiglipVisionModel if key=="sig" else Dinov2Model
    model=cls.from_pretrained(repo,revision=rev,attn_implementation="sdpa").eval().requires_grad_(False).cuda().bfloat16()
    mean,std=([.5]*3,[.5]*3) if key=="sig" else ([.485,.456,.406],[.229,.224,.225])
    mean=torch.tensor(mean,device="cuda").view(1,3,1,1)
    std=torch.tensor(std,device="cuda").view(1,3,1,1)
    for split in splits:
        ds=Paintings(split,size)
        path=OUT/f"{key}-{split}.npy"
        if path.exists():
            continue
        progress=path.with_suffix(".json")
        start=json.loads(progress.read_text()) if progress.exists() else 0
        part=path.with_suffix(".partial")
        out=np.lib.format.open_memmap(part,mode="r+" if start else "w+",dtype="float16",shape=(len(ds),25,1024))
        it=DataLoader(Subset(ds,range(start,len(ds))),batch_size=12,num_workers=3,pin_memory=True)
        for idx,batch in enumerate(it):
            x=((batch.cuda(non_blocking=True).float()/255.-mean)/std).bfloat16()
            o=model(x,output_hidden_states=True)
            vectors=[]
            for layer in (6,12,18,24):
                h=o.hidden_states[layer][:,int(key=="dino"):].float()
                vectors.extend([h.mean(1),h.std(1,correction=0)])
            h=o.last_hidden_state[:,int(key=="dino"):].float()
            grid=math.isqrt(h.shape[1])
            assert grid*grid==h.shape[1]
            cells=F.adaptive_avg_pool2d(h.transpose(1,2).reshape(len(x),1024,grid,grid),(4,4)).flatten(2).transpose(1,2)
            pool=o.pooler_output
            feat=torch.cat([torch.stack(vectors,1),pool.float()[:,None],cells],1)
            mat=feat.cpu().numpy().astype(np.float16)
            assert np.isfinite(mat).all()
            out[start:start+len(x)]=mat
            start+=len(x)
            if idx%40==0 or start==len(ds):
                out.flush()
                tmp=progress.with_suffix(".tmp")
                tmp.write_text(json.dumps(start)); os.replace(tmp,progress)
                print(key,split,start,len(ds),flush=True)
        del out
        os.replace(part,path)


if __name__=="__main__":
    assert torch.cuda.is_available()
    for key in ("sig","dino"):
        extract(key,sys.argv[1:] or ["train","valid"])
