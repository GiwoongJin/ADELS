"""overlap screen for the apdd test split -> predictions/apdd_test_overlap.csv
python overlap_screen.py --images APDDv2-images.zip --csv-dir csvfiles [--reference ref.csv] [--out out.csv]

a test image is flagged against a reference set when its bytes have the same sha256,
or when its 64-bit dct perceptual hash is within hamming distance 4 of a reference hash.
--reference takes a csv with sha256 and phash columns (the source_* columns in the
released file were computed against a private set that is not distributed).
"""
import argparse
import csv
import hashlib
import io
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy.fft import dctn


def split_rows(csv_dir, name):
    with open(Path(csv_dir) / f"{name}.csv", encoding="latin1", newline="") as f:
        return list(csv.DictReader(f))


def phash(data):
    with Image.open(io.BytesIO(data)) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        thumb = image.convert("L").resize((32, 32), Image.Resampling.LANCZOS)
        low = dctn(np.array(thumb, dtype=float), type=2)[:8, :8]
        return np.packbits(low > np.median(low)).tobytes().hex()


def near_flags(test_sha, test_ph, ref_sha, ref_ph):
    exact = set(ref_sha)
    buckets = defaultdict(set)
    for ph in map(lambda v: int(v, 16), ref_ph):
        for shift in range(0, 64, 13):
            buckets[shift, (ph >> shift) & 8191].add(ph)
    flags = []
    for sha, ph in zip(test_sha, test_ph):
        h = int(ph, 16)
        near = any((h ^ other).bit_count() <= 4 for shift in range(0, 64, 13)
                   for other in buckets.get((shift, (h >> shift) & 8191), ()))
        flags.append((sha in exact, near))
    return np.array(flags)


def hashes(images_zip, names):
    sha, ph = [], []
    with zipfile.ZipFile(images_zip) as z:
        for name in names:
            data = z.read(name)
            sha.append(hashlib.sha256(data).hexdigest())
            ph.append(phash(data))
    return sha, ph


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--csv-dir", type=Path, required=True)
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--out", type=Path, default=Path("apdd_test_overlap.csv"))
    a = ap.parse_args()

    names = {s: [r["filename"].strip() for r in split_rows(a.csv_dir, s)] for s in ("train", "valid", "test")}
    h = {s: hashes(a.images, names[s]) for s in names}
    cols = {"train": near_flags(*h["test"], *h["train"]), "valid": near_flags(*h["test"], *h["valid"])}
    if a.reference:
        with open(a.reference, encoding="utf-8-sig", newline="") as f:
            ref = list(csv.DictReader(f))
        cols["source"] = near_flags(*h["test"], [r["sha256"] for r in ref], [r["phash"] for r in ref])
    clean = ~np.any([c.any(axis=1) for c in cols.values()], axis=0)

    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename"] + [f"{k}_{t}" for k in cols for t in ("sha", "phash")] + ["clean"])
        for i, name in enumerate(names["test"]):
            w.writerow([name] + [int(cols[k][i, j]) for k in cols for j in (0, 1)] + [int(clean[i])])

    for k, c in cols.items():
        print(f"{k} -> test: sha {c[:, 0].sum()}, phash {c[:, 1].sum()}")
    sha_any = np.any([c[:, 0] for c in cols.values()], axis=0).sum()
    print(f"flagged by sha: {sha_any}, by sha or phash: {(~clean).sum()}, clean: {clean.sum()} of {len(clean)}")
