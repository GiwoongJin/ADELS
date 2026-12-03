"""Reconstruct selection and official test metrics from local files on CPU."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from d3_choose import apply,metrics,select

HERE=Path(__file__).resolve().parent


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def read(p,encoding="utf-8-sig"):
    with p.open(encoding=encoding,newline="") as f:return list(csv.DictReader(f))


def col(t,k):
    return np.array([float(r[k]) for r in t])


def verify():
    bundled=(HERE/"cloud").exists()
    cloud=HERE/"cloud" if bundled else HERE
    run=cloud/"dinov3_study/runs" if bundled else HERE/"saved/runs"
    earlier=cloud/"independent/runs" if bundled else HERE.parent/"independent_study/saved/runs"
    labels=cloud if bundled else HERE.parent/"apdd_study/upstream/csvfiles"
    maskpath=HERE/"audit/test_overlap.csv" if bundled else HERE.parent/"apdd_study/results/test_overlap.csv"
    assert sha(labels/"test.csv")=="0a0305cbcf6a55abffb28c5db161fbf19c8fa42a58117ea5e91c0af119a6efb1"
    policy=json.loads((cloud/"d3_protocol.json").read_text())
    receipt=json.loads((run/"complete.json").read_text())
    lock=json.loads((run/"selection.json").read_text())
    for k,file in (("selection","selection.json"),("predictions","test_predictions.csv"),("replay","raw_replay.json")):
        assert receipt[k]==sha(run/file)
    env=json.loads((run/"environment.json").read_text())
    for file,checksum in env["source"].items():
        source=next(p for p in (cloud/file,labels/file,HERE.parent/"independent_study"/file,HERE.parent/"artquant_challenge"/file) if p.exists())
        assert sha(source)==checksum,file
    assert hashlib.sha256(json.dumps(env["source"],sort_keys=True).encode()).hexdigest()==lock["source_signature"]
    assert sha(earlier/"selection.json")==lock["old_selection"]
    for k,v in lock["weights"].items():assert sha(run/k)==v
    oldlock=json.loads((earlier/"selection.json").read_text())
    for key in oldlock["normalization_hash"]:
        assert sha(earlier/f"stats-{key}.pt")==oldlock["normalization_hash"][key]
    for s in policy["seeds"]:
        assert sha(earlier/f"four_control-{s}.pt")==oldlock["weight_hash"][f"four_control-{s}"]
    valid=read(run/"valid_predictions.csv");official=read(labels/"valid.csv","latin1")
    names=lambda t:[r["filename"] for r in t]
    assert names(valid)==names(official) and len(set(names(valid)))==1002
    y=col(official,"Score");np.testing.assert_array_equal(y,col(valid,"truth"))
    pool={k:col(valid,k) for k in (*policy["variants"],"both")}
    for k in policy["variants"]:
        saved=[]
        for s in policy["seeds"]:
            log=json.loads((run/f"{k}-{s}.json").read_text())
            assert len(log["history"])==policy["epochs"]
            v=np.load(run/f"{k}-{s}-valid.npy")
            met=metrics(v,y)
            np.testing.assert_allclose((met["srocc"]+met["plcc"])/2,log["best"],atol=1e-9,rtol=0)
            saved.append(v)
        np.testing.assert_array_equal(np.mean(saved,axis=0),pool[k])
    oldvalfile=earlier/"valid_predictions.csv"
    oldv=read(oldvalfile)
    assert names(valid)==names(oldv)
    np.testing.assert_allclose(col(valid,"prior"),col(oldv,"four_control"),atol=6e-7,rtol=0)
    choices,_=select(col(valid,"prior"),pool,y,policy)
    for key in ("primary","control"):
        a,b=choices[key],lock[key]
        assert (a["architecture"],a["weight"],a["penalty"])==(b["architecture"],b["weight"],b["penalty"])
        np.testing.assert_allclose(a["curve"],b["curve"],atol=1e-7,rtol=0)
    assert choices["feasible"]==lock["feasible"]
    pred=read(run/"test_predictions.csv");test=read(labels/"test.csv","latin1");mask=read(maskpath)
    prev=read(earlier/"test_predictions.csv")
    assert len(set(names(test)))==1002 and names(test)==names(pred)==names(mask)==names(prev)
    y=col(test,"Score")
    values={k:col(pred,k) for k in ("prior","dinov3_heads","raw","primary","control")}
    assert all(np.isfinite(v).all() for v in values.values())
    np.testing.assert_allclose(values["prior"],col(prev,"Score"),rtol=0,atol=6e-7)
    a=lock["primary"]["weight"]
    np.testing.assert_allclose(values["raw"],a*values["dinov3_heads"]+(1-a)*values["prior"],atol=1e-12)
    for name,src in (("primary","raw"),("control","prior")):
        np.testing.assert_allclose(values[name],apply(values[src],lock[name]["curve"]),atol=1e-12)
        np.testing.assert_array_equal(rankdata(values[name]),rankdata(values[src]))
    result={"primary_selection":lock["primary"],"control_selection":lock["control"],"eligible":lock["feasible"]}
    clean=col(mask,"clean").astype(bool);assert sum(clean)==920
    for cohort,idx in (("official",np.ones(len(y),bool)),("clean",clean)):
        result[cohort]={k:dict(n=int(sum(idx)),**metrics(v[idx],y[idx]),mae=float(np.abs(v[idx]-y[idx]).mean())) for k,v in values.items()}
    grouping=np.array([r["Artistic Categories"] for r in test])
    strata=[np.flatnonzero(grouping==s) for s in np.unique(grouping)]
    rng=np.random.default_rng(42);sample=np.stack([y,values["primary"],values["prior"]])
    ds=[]
    for _ in range(5000):
        ix=np.concatenate([rng.choice(s,len(s),replace=True) for s in strata])
        batch=sample[:,ix]
        ds.append([float(np.corrcoef(mat)[0,1]-np.corrcoef(mat)[0,2]) for mat in (rankdata(batch,axis=1),batch)])
    result["paired_ci95_vs_prior"]=dict(zip(["srocc","plcc"],np.quantile(ds,[.025,.975],axis=0).T.tolist()))
    scores=result["official"]["primary"];target=policy["targets"]
    result["meets"]={"keeps_rank":bool(scores["srocc"]>=target["prior_test_srocc"]),
        "beats_displayed_psd":bool(scores["plcc"]>target["published_psd_plcc"]),
        "clears_rounding":bool(scores["plcc"]>=target["clear_published_rounding"])}
    result["raw_file_replay"]=json.loads((run/"raw_replay.json").read_text())
    (HERE/"verified_results.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
    return result


if __name__=="__main__":verify()
