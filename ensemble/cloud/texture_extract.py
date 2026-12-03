"""Full-frame ConvNeXt features pooled inside the actual painted region at four scales."""
import io
import os
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
import timm
from PIL import Image,ImageOps
from torch.nn import functional as F
from torch.utils.data import DataLoader,Subset
import extract_hr

ROOT=extract_hr.BASE/"texture_round"
ROOT.mkdir(exist_ok=True)
REPO="timm/convnext_xxlarge.clip_laion2b_soup"
REV="f25f8c3fd36fa4dc604e47abbd204d815e50a0b9"


class Frames(extract_hr.Paintings):
    def __getitem__(self,i):
        if self.archive is None:self.archive=zipfile.ZipFile(extract_hr.BASE/"APDDv2-images.zip")
        with Image.open(io.BytesIO(self.archive.read(self.names[i]))) as src:
            rgb=ImageOps.exif_transpose(src).convert("RGB")
            f=ImageOps.contain(rgb,(self.size,self.size),Image.Resampling.BICUBIC)
            left=(self.size-f.width)//2;top=(self.size-f.height)//2
            canvas=Image.new("RGB",(self.size,self.size),(124,116,104))
            canvas.paste(f,(left,top))
        return torch.from_numpy(np.asarray(canvas).copy()).permute(2,0,1),torch.tensor([left,top,left+f.width,top+f.height])


@torch.inference_mode()
def extract(splits, dest=ROOT):
    todo=[s for s in splits if not (dest/f"texture-{s}.npy").exists()]
    if not todo:return
    model=timm.create_model(f"hf-hub:{REPO}@{REV}",pretrained=True).eval().requires_grad_(False).cuda().bfloat16().to(memory_format=torch.channels_last)
    mean=torch.tensor(model.pretrained_cfg["mean"],device="cuda").view(1,3,1,1)
    sd=torch.tensor(model.pretrained_cfg["std"],device="cuda").view(1,3,1,1)
    assert model.num_features==3072
    print(REPO,REV,flush=True)
    for s in todo:
        ds=Frames(s,384);path=dest/f"texture-{s}.npy"
        marker=path.with_suffix(".progress")
        pos=int(marker.read_text()) if marker.exists() else 0
        tmp=path.with_suffix(".partial")
        out=np.lib.format.open_memmap(tmp,mode="r+" if pos else "w+",dtype="float16",shape=(len(ds),25,3072))
        for b,(x,boxes) in enumerate(DataLoader(Subset(ds,range(pos,len(ds))),batch_size=12,num_workers=3,pin_memory=True)):
            h=model.stem(((x.cuda().float()/255-mean)/sd).bfloat16().contiguous(memory_format=torch.channels_last))
            vectors=[];cells=[]
            for j,stage in enumerate(model.stages):
                h=stage(h);side=h.shape[-1];v=[]
                for i,(l,t,r,bt) in enumerate(boxes.tolist()):
                    left=min(side-1,int(l*side/384+.5));top=min(side-1,int(t*side/384+.5))
                    right=max(left+1,int(r*side/384+.5));bottom=max(top+1,int(bt*side/384+.5))
                    region=h[i,:,top:bottom,left:right].float()
                    std,avg=torch.std_mean(region,dim=(1,2),correction=0)
                    v.append(F.pad(torch.stack([avg,std]),(0,3072-len(avg))))
                    if j==3:cells.append(F.adaptive_avg_pool2d(region,(4,4)).flatten(1).T)
                vectors.append(torch.stack(v))
            val=torch.cat([*vectors,vectors[-1][:,:1],torch.stack(cells)],dim=1).half().cpu().numpy()
            assert np.isfinite(val).all()
            out[pos:pos+len(val)]=val;pos+=len(val)
            if b%40==0 or pos==len(ds):
                out.flush();mt=marker.with_suffix(".tmp");mt.write_text(str(pos));os.replace(mt,marker)
                print(s,pos,len(ds),flush=True)
        del out
        os.replace(tmp,path)


if __name__=="__main__":extract(sys.argv[1:] or ["train","valid"])
