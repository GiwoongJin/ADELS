"""Lock one architecture before any test scoring, then use its own trained heads."""
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr,pearsonr
from own_model import BASE,OUT,RUN,P,Scorer,atomic,features,predict,rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def freeze():
    lock=RUN/"selection.json"
    if lock.exists():return json.loads(lock.read_text())
    table=rows("valid");y=np.array([float(r["Score"]) for r in table])
    scores={};combined={};checks={}
    for name in P["variants"]:
        candidates=[]
        for seed in P["seeds"]:
            tag=f"{name}-{seed}"
            pred=np.load(OUT/f"{tag}-val.npy")[:,0]
            assert np.isfinite(pred).all() and len(pred)==len(y)==1002
            assert abs(spearmanr(pred,y).statistic-json.loads((RUN/f"{tag}.json").read_text())["best"])<1e-10
            checks[tag]=digest(RUN/f"{tag}.pt")
            candidates.append(pred)
        combined[name]=np.mean(candidates,axis=0)
        scores[name]={"srocc":float(spearmanr(y,combined[name]).statistic),
                      "plcc":float(pearsonr(y,combined[name]).statistic),
                      "single_seeds":[float(spearmanr(y,p).statistic) for p in candidates]}
    winner=max(scores,key=lambda k:scores[k]["srocc"])
    stats={k:digest(RUN/f"stats-{k}.pt") for k in P["variants"][winner]["keys"]}
    obj=dict(winner=winner,valid=scores,weight_hash=checks,normalization_hash=stats,
             protocol_hash=digest(BASE/"own_protocol.json"),test_access="selection precedes test scoring")
    atomic(lock,obj)
    with (RUN/"valid_predictions.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["filename","Score",*combined]);w.writerows(zip([r["filename"] for r in table],y,*combined.values()))
    print("locked",winner,scores[winner],flush=True)
    return obj


def score_features(lock,feats):
    winner=lock["winner"]
    result=[]
    for seed in P["seeds"]:
        tag=f"{winner}-{seed}"
        path=RUN/f"{tag}.pt"
        assert digest(path)==lock["weight_hash"][tag]
        state=torch.load(path,map_location="cuda",weights_only=True)
        assert state["keys"]==P["variants"][winner]["keys"]
        net=Scorer(state["keys"],state["num_styles"]).cuda()
        net.load_state_dict(state["model"])
        result.append(predict(net,feats,state["mean"],state["sd"]))
    return result


def evaluate():
    lock=json.loads((RUN/"selection.json").read_text())
    assert lock["protocol_hash"]==digest(BASE/"own_protocol.json")
    keys=P["variants"][lock["winner"]]["keys"]
    for k in keys:
        if k in ("pe","giant") and not (OUT/f"{k}-test.npy").exists():
            from giant_features import extract
            extract(k,["test"]);torch.cuda.empty_cache()
        if k in ("sig","dino") and not (BASE/"challenge"/f"{k}-test.npy").exists():
            from extract_hr import extract
            extract(k,["test"]);torch.cuda.empty_cache()
        assert digest(RUN/f"stats-{k}.pt")==lock["normalization_hash"][k]
    table=rows("test");names=[r["filename"] for r in table]
    per_seed=score_features(lock,[features(k,"test") for k in keys])
    all_targets=np.mean(per_seed,axis=0)
    assert len(set(names))==len(names)==1002 and np.isfinite(all_targets).all()
    with (RUN/"test_predictions.csv").open("w",newline="") as f:
        w=csv.writer(f);w.writerow(["filename",*list(table[0])[2:],*[f"seed_{s}" for s in P["seeds"]]])
        w.writerows(zip(names,*all_targets.T,*[v[:,0] for v in per_seed]))
    atomic(RUN/"complete.json",dict(winner=lock["winner"],n=len(names),lock_hash=digest(RUN/"selection.json")))


if __name__=="__main__":
    while not (RUN/"fit-complete.json").exists():time.sleep(5)
    freeze()
    evaluate()
