"""Score raw artwork files with the locked second-round model."""
import argparse
import json
import tempfile
import time
import zipfile
from pathlib import Path
from unittest.mock import patch

import torch
import d3_extract,extract_hr,giant_features,texture_extract
from texture_run import d,m,feature,infer,RUN,P,read_csv


def score(paths,out):
    lock=json.loads((RUN/"selection.json").read_text())
    assert lock["eligible"] and d.sha(RUN/"stats-texture.pt")==lock["weights"]["stats-texture.pt"]
    with tempfile.TemporaryDirectory(dir="/content") as temp:
        loc=Path(temp);(loc/"challenge").mkdir()
        names=[f"art-{i:06d}{p.suffix}" for i,p in enumerate(paths)]
        with zipfile.ZipFile(loc/"APDDv2-images.zip","w") as z:
            for name,p in zip(names,paths,strict=True):z.write(p,name)
        d.write_csv(loc/"new.csv",dict(filename=names))
        with patch.object(extract_hr,"BASE",loc),patch.object(extract_hr,"OUT",loc/"challenge"),patch.object(giant_features,"OUT",loc):
            for key in P["variants"]["full"]:
                if key=="texture":texture_extract.extract(["new"],loc)
                elif key=="v3":d3_extract.extract(["new"],loc)
                elif key in ("sig","dino"):extract_hr.extract(key,["new"])
                else:giant_features.extract(key,["new"])
                torch.cuda.empty_cache()
        f={k:feature(k,"new",loc) for k in P["variants"]["full"]}
        pad=(-len(paths))%128
        if pad:f={k:torch.cat([v,v[-1:].expand(pad,-1,-1)]) for k,v in f.items()}
        preds=infer(lock,f)
        d.write_csv(out,dict(image=list(map(str,paths)),**{k:v[:len(paths)] for k,v in preds.items()}))


def replay():
    while not (RUN/"selection.json").is_file():time.sleep(5)
    if not json.loads((RUN/"selection.json").read_text())["eligible"]:return
    while not (RUN/"scored.json").is_file():time.sleep(5)
    refs=read_csv(RUN/"test_predictions.csv")[:24]
    with tempfile.TemporaryDirectory(dir="/content") as temp:
        loc=Path(temp);paths=[]
        with zipfile.ZipFile(m.BASE/"APDDv2-images.zip") as z:
            for row in refs:
                p=loc/row["filename"];p.write_bytes(z.read(row["filename"]));paths.append(p)
        score(paths,loc/"pred.csv")
        got=read_csv(loc/"pred.csv");assert [Path(r["image"]).name for r in got]==[r["filename"] for r in refs]
        diff={k:max(abs(float(a[k])-float(b[k])) for a,b in zip(refs,got,strict=True)) for k in refs[0] if k!="filename"}
        m.atomic(RUN/"raw_replay.json",dict(n=len(got),max_abs=diff))
        print("raw replay",diff,flush=True)
    m.atomic(RUN/"complete.json",dict(evaluated=True,selection=d.sha(RUN/"selection.json"),predictions=d.sha(RUN/"test_predictions.csv"),replay=d.sha(RUN/"raw_replay.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("images",nargs="*",type=Path);parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.images:
        if not args.output:parser.error("--output required")
        score(args.images,args.output)
    else:replay()
