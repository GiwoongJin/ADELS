"""Apply the locked scorer to arbitrary artwork files or replay the first 24 test rows."""
import argparse
import csv
import json
import os
import tempfile
import time
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import extract_hr
import giant_features
import d3_extract
from d3_run import m,P,RUN,sha,feature,infer,write_csv


def score(paths,output):
    lock=json.loads((RUN/"selection.json").read_text())
    assert sha(RUN/"stats-v3.pt")==lock["weights"]["stats-v3.pt"]
    with tempfile.TemporaryDirectory(dir="/content") as temp:
        loc=Path(temp);(loc/"challenge").mkdir()
        names=[f"art-{i:07d}{p.suffix}" for i,p in enumerate(paths)]
        with zipfile.ZipFile(loc/"APDDv2-images.zip","w") as z:
            for n,p in zip(names,paths,strict=True):z.write(p,n)
        write_csv(loc/"new.csv",dict(filename=names))
        with patch.object(extract_hr,"BASE",loc),patch.object(extract_hr,"OUT",loc/"challenge"),patch.object(giant_features,"OUT",loc):
            for k in P["variants"]["five"]:
                if k=="v3":d3_extract.extract(["new"],loc)
                elif k in ("sig","dino"):extract_hr.extract(k,["new"])
                else:giant_features.extract(k,["new"])
                torch.cuda.empty_cache()
        f={k:feature(k,"new",loc) for k in P["variants"]["five"]}
        pad=(-len(names))%128
        if pad:f={k:torch.cat([v,v[-1:].expand(pad,-1,-1)]) for k,v in f.items()}
        vals={k:v[:len(names)] for k,v in infer(lock,f).items()}
        write_csv(output,dict(image=list(map(str,paths)),**vals))


def replay():
    while not (RUN/"scored.json").exists():time.sleep(5)
    with (RUN/"test_predictions.csv").open() as f:target=list(csv.DictReader(f))[:24]
    with tempfile.TemporaryDirectory(dir="/content") as temp:
        p=Path(temp);paths=[]
        with zipfile.ZipFile(m.BASE/"APDDv2-images.zip") as z:
            for row in target:
                t=p/row["filename"];t.write_bytes(z.read(row["filename"]));paths.append(t)
        score(paths,p/"out.csv")
        with (p/"out.csv").open() as f:actual=list(csv.DictReader(f))
        assert [Path(r["image"]).name for r in actual]==[r["filename"] for r in target]
        diff={k:max(abs(float(a[k])-float(b[k])) for a,b in zip(target,actual,strict=True)) for k in target[0] if k!="filename"}
        m.atomic(RUN/"raw_replay.json",dict(n=len(actual),max_abs=diff))
        print("raw-file replay",diff,flush=True)
    m.atomic(RUN/"complete.json",dict(selection=sha(RUN/"selection.json"),predictions=sha(RUN/"test_predictions.csv"),replay=sha(RUN/"raw_replay.json")))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("images",nargs="*",type=Path)
    parser.add_argument("--output",type=Path);args=parser.parse_args()
    if args.images:
        if not args.output:parser.error("--output is required for images")
        score(args.images,args.output)
    else:replay()
