"""Calibration and architecture selection. All fitted parameters use development labels."""
import numpy as np
from scipy.optimize import lsq_linear
from scipy.stats import spearmanr, pearsonr


def metrics(pred,target):
    return {"srocc":float(spearmanr(pred,target).statistic),"plcc":float(pearsonr(pred,target).statistic)}


def basis(x):
    x=np.asarray(x,dtype=np.float64)
    segments=np.clip(x[:,None]-np.arange(1,10),0,1)
    segments[:,0]+=np.minimum(x-1,0)
    segments[:,-1]+=np.maximum(x-10,0)
    return np.column_stack([np.ones(len(x)),segments])


def calibration(x,y,penalty):
    if penalty is None:return [1.]*10
    X=basis(x)
    ridge=np.sqrt(penalty)*np.eye(10)[1:]
    fit=lsq_linear(np.vstack([X,ridge]),np.r_[y,ridge@np.ones(10)],
                   bounds=(np.r_[-np.inf,np.full(9,.15)],np.full(10,np.inf)))
    assert fit.success
    return fit.x.tolist()


def apply(x,curve):
    return basis(x)@np.asarray(curve)


def select(prior,pool,y,P):
    prior=np.asarray(prior,dtype=float)
    y=np.asarray(y,dtype=float)
    idx=np.random.default_rng(1801).permutation(len(y))
    folds=np.array_split(idx,5)
    limit=metrics(prior,y)["srocc"]
    trials=[]
    for name,model in {"prior_control":prior,**pool}.items():
        for weight in ([0.] if name=="prior_control" else P["weights_new"]):
            x=(1.-weight)*prior+weight*np.asarray(model,dtype=float)
            rho=metrics(x,y)["srocc"]
            for penalty in P["calibration_penalty"]:
                cross=x.copy()
                if penalty is not None:
                    for hold in folds:
                        keep=np.ones(len(y),bool);keep[hold]=False
                        cross[hold]=apply(x[hold],calibration(x[keep],y[keep],penalty))
                trials.append(dict(architecture=name,weight=weight,penalty=penalty,rank=rho,
                                   cross_plcc=float(pearsonr(cross,y).statistic)))
    controls=[c for c in trials if c["architecture"]=="prior_control"]
    candidates=[c for c in trials if c["architecture"]!="prior_control"]
    feasible=[c for c in candidates if c["rank"]>=limit]
    chosen=max(feasible,key=lambda c:c["cross_plcc"]) if feasible else max(candidates,key=lambda c:(c["rank"],c["cross_plcc"]))
    control=max(controls,key=lambda c:c["cross_plcc"])
    def lock(c,x):
        return dict(c,curve=calibration(x,y,c["penalty"]))
    x=(1-chosen["weight"])*prior+chosen["weight"]*pool[chosen["architecture"]]
    return dict(primary=lock(chosen,x),control=lock(control,prior),baseline_rank=limit,feasible=bool(feasible)),trials
