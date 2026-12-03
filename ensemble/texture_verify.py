"""Check second-round choices, saved weights, test IDs and paired uncertainty on CPU."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

HERE=Path(__file__).resolve().parent
if not (HERE/"d3_verify.py").exists():sys.path.insert(0,str(HERE.parent))
from d3_verify import read,col,sha
from d3_choose import metrics,select,apply


def verify():
    bundle=(HERE/"cloud").is_dir()
    base=HERE/"cloud" if bundle else HERE
    run=base/"texture_round/runs" if bundle else HERE/"saved/runs"
    prev=base/"dinov3_study/runs" if bundle else HERE.parent/"saved/runs"
    apdd=HERE.parent.parent/"apdd_study"
    labels=base if bundle else apdd/"upstream/csvfiles"
    maskfile=HERE/"audit/test_overlap.csv" if bundle else apdd/"results/test_overlap.csv"
    prot=json.loads((base/"texture_protocol.json").read_text())
    receipt=json.loads((run/"complete.json").read_text());lock=json.loads((run/"selection.json").read_text())
    assert receipt["selection"]==sha(run/"selection.json") and sha(prev/"selection.json")==lock["old_selection"]
    env=json.loads((run/"environment.json").read_text())
    for key,h in env["source"].items():
        path=next(p for p in (base/key,labels/key,HERE.parent/key,HERE.parent.parent/"independent_study"/key) if p.exists())
        assert sha(path)==h,key
    assert hashlib.sha256(json.dumps(env["source"],sort_keys=True).encode()).hexdigest()==lock["source_signature"]
    for file,h in lock["weights"].items():assert sha(run/file)==h
    valid=read(run/"valid_predictions.csv");oldv=read(prev/"valid_predictions.csv")
    raw=read(labels/"valid.csv","latin1")
    ids=lambda t:[r["filename"] for r in t]
    assert ids(raw)==ids(valid)==ids(oldv) and len(valid)==1002
    y=col(raw,"Score");np.testing.assert_array_equal(y,col(valid,"truth"))
    parent=json.loads((prev/"selection.json").read_text())["primary"];w=parent["weight"]
    anchor=(1-w)*col(oldv,"prior")+w*col(oldv,parent["architecture"])
    np.testing.assert_allclose(anchor,col(valid,"anchor"),rtol=0,atol=1e-13)
    pool={n:col(valid,n) for n in (*prot["variants"],"both")}
    for n in prot["variants"]:
        preds=[]
        for s in prot["seeds"]:
            history=json.loads((run/f"{n}-{s}.json").read_text())
            assert len(history["history"])==prot["epochs"]
            v=np.load(run/f"{n}-{s}-valid.npy");preds.append(v)
            np.testing.assert_allclose(sum(metrics(v,y).values())/2,history["best"],rtol=0,atol=1e-9)
        np.testing.assert_array_equal(np.mean(preds,axis=0),pool[n])
    np.testing.assert_array_equal(np.mean([pool[n] for n in prot["variants"]],axis=0),pool["both"])
    choices,_=select(anchor,pool,y,prot);a,b=choices["primary"],lock["primary"]
    assert all(a[k]==b[k] for k in ("architecture","weight","penalty"))
    np.testing.assert_allclose(a["curve"],b["curve"],atol=1e-7,rtol=0)
    assert lock["eligible"]==(choices["feasible"] and a["cross_plcc"]>parent["cross_plcc"])
    result=dict(eligible=lock["eligible"],parent_validation=parent,selection=b)
    if lock["eligible"]:
        assert receipt["predictions"]==sha(run/"test_predictions.csv") and receipt["replay"]==sha(run/"raw_replay.json")
        assert sha(labels/"test.csv")=="0a0305cbcf6a55abffb28c5db161fbf19c8fa42a58117ea5e91c0af119a6efb1"
        pred=read(run/"test_predictions.csv");old=read(prev/"test_predictions.csv");test=read(labels/"test.csv","latin1");mask=read(maskfile)
        assert ids(test)==ids(pred)==ids(old)==ids(mask) and len(set(ids(test)))==1002
        values={k:col(pred,k) for k in ("primary","raw","texture_heads","anchor","round1","prior")}
        for k,pk in (("round1","primary"),("anchor","raw"),("prior","prior")):
            np.testing.assert_allclose(values[k],col(old,pk),rtol=0,atol=1e-10)
        np.testing.assert_allclose((1-b["weight"])*values["anchor"]+b["weight"]*values["texture_heads"],values["raw"],rtol=0,atol=2e-12)
        np.testing.assert_allclose(apply(values["raw"],b["curve"]),values["primary"],rtol=0,atol=2e-12)
        np.testing.assert_array_equal(rankdata(values["raw"]),rankdata(values["primary"]))
        y=col(test,"Score");clean=col(mask,"clean").astype(bool);assert sum(clean)==920
        for cohort,idx in (("official",np.ones(len(y),bool)),("clean",clean)):
            result[cohort]={k:dict(n=int(sum(idx)),**metrics(v[idx],y[idx]),mae=float(np.abs(v[idx]-y[idx]).mean())) for k,v in values.items()}
        groups=np.array([r["Artistic Categories"] for r in test])
        strata=[np.flatnonzero(groups==k) for k in np.unique(groups)]
        sample=np.stack([y,values["primary"],values["round1"],values["prior"]]);rng=np.random.default_rng(42);boots=[]
        for _ in range(5000):
            idx=np.concatenate([rng.choice(s,len(s),replace=True) for s in strata]);draw=sample[:,idx]
            changes=[]
            for t in (rankdata(draw,axis=1),draw):
                cor=np.corrcoef(t)[0,1:]
                changes.extend((cor[0]-cor[1],cor[0]-cor[2]))
            boots.append(changes)
        result["paired_ci95"]=dict(zip(("srocc_vs_round1","srocc_vs_prior","plcc_vs_round1","plcc_vs_prior"),np.quantile(boots,[.025,.975],axis=0).T.tolist()))
        result["raw_file_replay"]=json.loads((run/"raw_replay.json").read_text())
        main=result["official"]["primary"]
        result["meets"]=dict(keeps_original_rank=bool(main["srocc"]>=prot["targets"]["prior_test_srocc"]),
            beats_psd_plcc=bool(main["plcc"]>.908),clears_rounding=bool(main["plcc"]>=.9085))
    else:
        assert not (run/"test_predictions.csv").exists()
    (HERE/"texture_results.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)
    return result


if __name__=="__main__":verify()
