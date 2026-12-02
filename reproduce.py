"""numbers in the report, from predictions/
python reproduce.py --apdd test.csv --vab shard0 shard1
(apdd csv rev 41e006b, vab parquet rev dbbf96f)
"""
import argparse
import csv
import hashlib
import itertools
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.stats import binomtest, rankdata

HERE = Path(__file__).resolve().parent
ATTRS = ["Theme and logic", "Creativity", "Layout and composition", "Space and perspective", "The sense of order",
         "Light and shadow", "Color", "Details and texture", "The overall", "Mood"]
ARMS = ["kernel_full", "kernel_no_intermediate", "kernel_no_quadrants", "kernel_linear"]


def rows(path, enc="utf-8-sig"):
    with open(path, encoding=enc, newline="") as f:
        return list(csv.DictReader(f))


def corr(y, x):
    # srocc, plcc
    t = np.column_stack((y, x))
    def c(a):
        a = a - a.mean(0)
        a = a / np.linalg.norm(a, axis=0)
        return a[:, 0] @ a[:, 1:]
    return np.array([c(rankdata(t, axis=0)), c(t)])


def apdd(path, out):
    off = rows(path, "latin1")
    pred = {r["filename"]: r for r in rows(HERE / "predictions/apdd_test.csv")}
    p = [pred[r["filename"].strip()] for r in off]
    y = np.array([float(r["Score"]) for r in off])
    col = lambda k: np.array([float(r[k]) for r in p])  # noqa: E731

    names = ["ensemble_total", "kernel_full", "artquant_checkpoint", "artclip_checkpoint"]
    c = corr(y, np.column_stack([col(n) for n in names]))
    for i, n in enumerate(names):
        out[f"APDDv2 {n} SROCC/PLCC"] = (c[0, i], c[1, i])

    clean = np.array([r["overlap_screen_clean"] == "1" for r in p])
    s = corr(y[clean], np.column_stack([col("ensemble_total")[clean], col("artquant_checkpoint")[clean]]))
    out["Overlap-screened n"] = clean.sum()
    out["  ensemble SROCC/PLCC"] = (s[0, 0], s[1, 0])
    out["  ArtQuant SROCC/PLCC"] = (s[0, 1], s[1, 1])

    # vs artquant, resample by image hash
    groups = {}
    for i, r in enumerate(p):
        groups.setdefault(r["sha256"], []).append(i)
    groups = list(groups.values())
    pair = np.column_stack([col("ensemble_total"), col("artquant_checkpoint")])
    rng, d = np.random.default_rng(4217), []
    for _ in range(10000):
        ix = np.concatenate([groups[g] for g in rng.integers(len(groups), size=len(groups))])
        r = corr(y[ix], pair[ix])
        d.append(r[:, 0] - r[:, 1])
    lo, hi = np.percentile(d, [1.25, 98.75], axis=0)
    out["Ensemble - ArtQuant SROCC (interval)"] = (c[0, 0] - c[0, 2], lo[0], hi[0])
    out["Ensemble - ArtQuant PLCC (interval)"] = (c[1, 0] - c[1, 2], lo[1], hi[1])

    for a in ATTRS:
        m = np.array([bool(r[a].strip()) for r in off])
        t = np.array([float(r[a]) for r in off if r[a].strip()])
        k = "ensemble_" + a.lower().replace("the sense of order", "sense of order").replace(" ", "_")
        v = corr(t, col(k)[m][:, None])[:, 0]
        out[f"{a} (n={m.sum()}) SROCC/PLCC"] = (v[0], v[1])

    # ablations
    genre = np.array([r["Artistic Categories"] for r in off])
    strata = [np.flatnonzero(genre == g) for g in np.unique(genre)]
    mat = np.stack([y] + [col(a) for a in ARMS])
    cr = lambda m: np.stack([np.corrcoef(rankdata(m, axis=1))[0, 1:], np.corrcoef(m)[0, 1:]], axis=1)  # noqa: E731
    rng, draws = np.random.default_rng(4217), []
    for _ in range(10000):
        cc = cr(mat[:, np.concatenate([rng.choice(g, len(g)) for g in strata])])
        draws.append(cc[0, 0] - cc[1, 0])
    cc = cr(mat)
    for i, a in enumerate(ARMS):
        out[f"{a} APDDv2 SROCC/PLCC"] = (cc[i, 0], cc[i, 1])
    out["Full - no intermediate SROCC (interval)"] = (cc[0, 0] - cc[1, 0], *np.percentile(draws, [2.5, 97.5]))


def vab(shards, out):
    sc = {(r["task_id"], r["option"]): r for r in rows(HERE / "predictions/vab.csv")}
    tasks = []
    for shard in sorted(shards):
        for b in pq.ParquetFile(shard).iter_batches(batch_size=8, columns=[
                "task_id", "domain", "labels", "images", "ground_truth_best", "ground_truth_worst"]):
            for r in b.to_pylist():
                lab, keys = r["labels"], [(r["task_id"], x) for x in r["labels"]]
                h = [hashlib.sha256(im["bytes"]).hexdigest() for im in r["images"]]
                assert all(sc[k]["sha256"] == x for k, x in zip(keys, h)), r["task_id"]
                t = dict(domain=r["domain"], k=len(lab))
                for s in ARMS + ["artclip_checkpoint"]:
                    v = [float(sc[k][s]) for k in keys]
                    def hit(order):
                        o = sorted(order, key=lambda i: (v[i], h[i]))
                        return lab[o[-1]] == r["ground_truth_best"], lab[o[0]] == r["ground_truth_worst"]
                    best, worst = hit(range(len(lab)))
                    t[s] = (best, worst, best and worst,
                            all(all(hit(q)) for q in itertools.permutations(range(len(lab)))))
                tasks.append(t)
    assert len(tasks) == 400
    dom = np.array([t["domain"] for t in tasks])
    k = np.array([t["k"] for t in tasks])
    chance = np.where(k == 2, 0.5, 1 / (k * (k - 1)))
    out["VAB random TB-1 % (all / 3+ candidates)"] = (100 * chance.mean(), 100 * chance[k >= 3].mean())
    for s in ("kernel_full", "artclip_checkpoint"):
        a = np.array([t[s] for t in tasks])
        out[f"{s} Top-1/Bot-1/TB-1 %"] = tuple(100 * a[:, :3].mean(0))
        out[f"{s} TB-1 tasks (every candidate order)"] = (a[:, 2].sum(), a[:, 3].sum())
        out[f"{s} TB-1 % fine art/illustration/photography"] = tuple(100 * a[dom == d, 2].mean() for d in np.unique(dom))
    a = np.array([t["kernel_full"][2] for t in tasks])
    out["kernel_full TB-1 tasks (2 / 3+ candidates)"] = (a[k == 2].sum(), a[k >= 3].sum())

    delta = a.astype(int) - np.array([t["artclip_checkpoint"][2] for t in tasks], dtype=int)
    g, l = (delta == 1).sum(), (delta == -1).sum()
    rng, sim = np.random.default_rng(20261128), np.zeros(20000)
    for d in sorted(set(dom)):
        loc = delta[dom == d]
        for i in range(0, 20000, 1000):
            sim[i:i + 1000] += rng.choice(loc, (1000, len(loc))).sum(1)
    out["Kernel vs ArtCLIP gained/lost"] = (g, l)
    out["  points (interval)"] = ((g - l) / 4, *np.percentile(sim / 4, [2.5, 97.5]))
    out["  exact McNemar p"] = binomtest(g, g + l).pvalue

    o = np.array([[t[s][2] for s in ARMS] for t in tasks], dtype=int)
    diff = o[:, :1] - o[:, 1:]
    rng, draws = np.random.default_rng(4217), np.zeros((20000, 3))
    for grp in [np.flatnonzero(dom == d) for d in np.unique(dom)]:
        for s in range(0, 20000, 500):
            draws[s:s + 500] += diff[rng.choice(grp, (500, len(grp)))].sum(axis=1) / 4
    ps = [binomtest((diff[:, j] == 1).sum(), (diff[:, j] != 0).sum()).pvalue for j in range(3)]
    holm, run = [0.0] * 3, 0.0
    for rank, j in enumerate(np.argsort(ps)):
        run = max(run, min(1.0, (3 - rank) * ps[j]))
        holm[j] = run
    for j, s in enumerate(ARMS[1:]):
        out[f"{s} VAB TB-1 tasks, full gained/lost"] = (o[:, j + 1].sum(), (diff[:, j] == 1).sum(), (diff[:, j] == -1).sum())
        out[f"  full - {s} points (interval), Holm p"] = (diff[:, j].sum() / 4, *np.percentile(draws[:, j], [2.5, 97.5]), holm[j])


def fmt(v):
    if isinstance(v, (int, np.integer)):
        return str(v)
    return str(Decimal(repr(float(v))).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apdd", type=Path, required=True)
    ap.add_argument("--vab", type=Path, nargs=2, required=True)
    args = ap.parse_args()
    out = {}
    apdd(args.apdd, out)
    vab(args.vab, out)
    for key, v in out.items():
        print(f"{key:52s} {', '.join(fmt(x) for x in (v if isinstance(v, tuple) else (v,)))}")
