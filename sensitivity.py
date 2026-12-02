"""200 kernel settings -> apdd valid srocc + vab tb1 (appendix B)
python sensitivity.py --images APDDv2-images.zip --train train.csv --valid valid.csv --vab shard0 shard1
encodes ~10k images once (cached to sens_features.npz), grid part takes ~7 min on cpu
"""
import argparse
import csv
import hashlib
import itertools
import zipfile
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import spearmanr

import scorer


def read_csv(p):
    with open(p, encoding="latin1", newline="") as f:
        return list(csv.DictReader(f))


def encode(args):
    net = scorer.session(scorer.HERE / "dinov2-base.onnx")
    out = {}
    with zipfile.ZipFile(args.images) as z:
        for split, path in (("train", args.train), ("valid", args.valid)):
            rows = read_csv(path)
            names = [r["filename"].strip() for r in rows]
            out[split] = np.concatenate([scorer.describe(net, [z.read(n) for n in names[i:i + 256]]) for i in range(0, len(names), 256)])
            out[split + "_y"] = np.array([float(r["Score"]) for r in rows])
    import pyarrow.parquet as pq
    feats, tid, lab, sha, best, worst = [], [], [], [], [], []
    for shard in sorted(args.vab):
        for r in pq.read_table(shard, columns=["task_id", "labels", "images", "ground_truth_best", "ground_truth_worst"]).to_pylist():
            payloads = [im["bytes"] for im in r["images"]]
            feats.append(scorer.describe(net, payloads))
            for label, p in zip(r["labels"], payloads):
                tid.append(r["task_id"]); lab.append(label); sha.append(hashlib.sha256(p).hexdigest())
                best.append(r["ground_truth_best"]); worst.append(r["ground_truth_worst"])
    out.update(vab=np.concatenate(feats), vab_task=tid, vab_label=lab, vab_sha=sha, vab_best=best, vab_worst=worst)
    return out


def tb1(pred, d):
    tasks = {}
    for i, t in enumerate(d["vab_task"]):
        tasks.setdefault(str(t), []).append(i)
    hits = 0
    for idx in tasks.values():
        ranked = sorted(idx, key=lambda i: (pred[i], str(d["vab_sha"][i])))
        hits += d["vab_label"][ranked[-1]] == d["vab_best"][ranked[-1]] and d["vab_label"][ranked[0]] == d["vab_worst"][ranked[0]]
    return int(hits)


def desc(raw, center, quad):
    final = raw[:, :4608]
    if quad:
        f = np.concatenate([final[:, :1536] / np.float32(np.sqrt(2)) * np.float32(np.sqrt(.75)), .25 * final[:, 1536:]], axis=1)
    else:
        f = final[:, :1536] / np.float32(np.sqrt(2))
    s = scorer.unit(raw[:, 4608:].reshape(-1, 4, 768) - center).reshape(len(raw), -1) / 2
    return f.astype(float), s.astype(float)


def grid(d, out_csv):
    center = d["train"][:, 4608:].reshape(-1, 4, 768).mean(axis=0, dtype=float).astype(np.float32)
    y, ybar, res = d["train_y"], d["train_y"].mean(), []
    for quad, w in itertools.product([True, False], [0.0, 0.25, 0.5, 0.75]):
        D = {s: desc(d[s], center, quad) for s in ("train", "valid", "vab")}
        U = {s: (1 - w) * (D[s][0] @ D["train"][0].T) + w * (D[s][1] @ D["train"][1].T) for s in D}
        for g in [0.5, 1, 2, 4, 8]:
            K = {s: np.exp(-2 * g * np.maximum(1 - U[s], 0)) for s in D}
            for lam in [0.01, 0.03, 0.1, 0.3, 1.0]:
                A = K["train"].copy()
                A.flat[::len(A) + 1] += lam
                c = cho_solve(cho_factor(A, lower=True), y - ybar)
                res.append(dict(quadrants=quad, intermediate_weight=w, gamma=g, ridge=lam,
                                valid_srocc=spearmanr(K["valid"] @ c + ybar, d["valid_y"]).statistic,
                                vab_tb1=tb1(K["vab"] @ c + ybar, d)))
        print("done", len(res), "/ 200", flush=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=res[0].keys()); w.writeheader(); w.writerows(res)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path)
    ap.add_argument("--train", type=Path)
    ap.add_argument("--valid", type=Path)
    ap.add_argument("--vab", type=Path, nargs=2)
    ap.add_argument("--cache", type=Path, default=Path("sens_features.npz"))
    ap.add_argument("--out", type=Path, default=Path("sensitivity.csv"))
    a = ap.parse_args()
    if not a.cache.exists():
        np.savez(a.cache, **encode(a))
    data = dict(np.load(a.cache))
    r = grid(data, a.out)
    vab = np.array([x["vab_tb1"] for x in r])
    rel = next(x for x in r if x["quadrants"] and x["intermediate_weight"] == 0.5 and x["gamma"] == 2 and x["ridge"] == 0.1)
    by_valid = sorted(r, key=lambda x: -x["valid_srocc"])
    print("vab tb1 range", vab.min(), "-", vab.max(), "median", np.median(vab))
    print("released setting", rel["vab_tb1"], "rank", 1 + (vab > rel["vab_tb1"]).sum())
    print("best by apdd valid", by_valid[0]["vab_tb1"], "| top10 by valid", min(x["vab_tb1"] for x in by_valid[:10]), "-", max(x["vab_tb1"] for x in by_valid[:10]))
    fo = [x["vab_tb1"] for x in r if x["intermediate_weight"] == 0]
    print("no intermediate stats", min(fo), "-", max(fo))
