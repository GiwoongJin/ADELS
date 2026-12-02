"""dinov2-b kernel scorer (trained on apdd total score)
usage: scorer.py imgs... | --vab shard0 shard1 | --fit images.zip train.csv
needs dinov2-base.onnx + kernel_head.npz in same folder
"""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
MODEL_SHA256 = "320d1012a6fc65b101fc85ca30ee7a47b2e4f6a2e8bd78fb9d7036def0e30cb0"
BATCH = 8
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def decode(data):
    # letterbox to 224
    with Image.open(io.BytesIO(data)) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        fitted = ImageOps.contain(image, (224, 224), Image.Resampling.BICUBIC)
        canvas = Image.new("RGB", (224, 224), (124, 116, 104))
        canvas.paste(fitted, ((224 - fitted.width) // 2, (224 - fitted.height) // 2))
        return np.asarray(canvas)


def session(path):
    # also output block 4, 8
    with open(path, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("Unexpected dinov2-base.onnx")
    model = onnx.load(path)
    for layer in (3, 7):
        model.graph.output.append(helper.make_tensor_value_info(
            f"/encoder/layer.{layer}/Add_1_output_0", TensorProto.FLOAT, ["batch_size", 257, 768]))
    options = ort.SessionOptions()
    options.log_severity_level = 3
    for key, value in [("batch_size", BATCH), ("num_channels", 3), ("height", 224), ("width", 224)]:
        options.add_free_dimension_override_by_name(key, value)
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    return ort.InferenceSession(model.SerializeToString(), options, providers=providers)


def describe(net, payloads):
    # cls, mean, quadrants + block4/8 mean,std
    out = []
    for start in range(0, len(payloads), BATCH):
        images = [decode(p) for p in payloads[start:start + BATCH]]
        n = len(images)
        batch = images + [images[-1]] * (BATCH - n)
        pixels = ((np.stack(batch).astype(np.float32) / 255 - MEAN) / STD).transpose(0, 3, 1, 2)
        final, block4, block8 = net.run(None, {"pixel_values": np.ascontiguousarray(pixels)})
        patches = final[:n, 1:]
        quadrants = patches.reshape(n, 2, 8, 2, 8, 768).mean(axis=(2, 4)).reshape(n, 4, 768)
        parts = [unit(final[:n, 0]), unit(patches.mean(axis=1)), unit(quadrants).reshape(n, -1)]
        for tokens in (block4, block8):
            parts += [tokens[:n, 1:].mean(axis=1), tokens[:n, 1:].std(axis=1)]
        out.append(np.concatenate(parts, axis=1))
    return np.concatenate(out)


def transform(raw, center):
    final = raw[:, :4608]
    f = np.concatenate([final[:, :1536] / np.float32(np.sqrt(2)) * np.float32(np.sqrt(0.75)), 0.25 * final[:, 1536:]], axis=1)
    s = unit(raw[:, 4608:].reshape(-1, 4, 768) - center).reshape(len(raw), -1) / 2
    return f, s


def kernel(query, reference):
    u = 0.5 * (query[0] @ reference[0].T) + 0.5 * (query[1] @ reference[1].T)
    return np.exp(-4 * np.maximum(1 - u.astype(float), 0))


def fit(raw, y):
    # krr, ridge 0.1
    from scipy.linalg import cho_factor, cho_solve
    y = np.asarray(y, dtype=float)
    center = raw[:, 4608:].reshape(-1, 4, 768).mean(axis=0, dtype=float).astype(np.float32)
    ref = transform(raw, center)
    gram = kernel(ref, ref)
    gram.flat[::len(y) + 1] += 0.1
    return dict(support=raw, center=center, coef=cho_solve(cho_factor(gram, lower=True), y - y.mean()), offset=y.mean())


def train(images_zip, train_csv, out, model=HERE / "dinov2-base.onnx"):
    # zip must have the original apdd file names
    import zipfile
    with open(train_csv, encoding="latin1", newline="") as f:
        rows = list(csv.DictReader(f))
    names = [r["filename"].strip() for r in rows]
    net, blocks = session(model), []
    with zipfile.ZipFile(images_zip) as z:
        for start in range(0, len(names), 256):
            blocks.append(describe(net, [z.read(n) for n in names[start:start + 256]]))
            print(f"encoded {min(start + 256, len(names))}/{len(names)}", file=sys.stderr, flush=True)
    np.savez(out, **fit(np.concatenate(blocks), [float(r["Score"]) for r in rows]), train_names=names)


class Scorer:
    def __init__(self, model=HERE / "dinov2-base.onnx", head=HERE / "kernel_head.npz"):
        self.net = session(model)
        with np.load(head) as h:
            self.center, self.coef, self.offset = h["center"], h["coef"], float(h["offset"])
            self.reference = transform(h["support"], self.center)

    def __call__(self, payloads):
        return kernel(transform(describe(self.net, payloads), self.center), self.reference) @ self.coef + self.offset


def score_vab(scorer, shards):
    import pyarrow.parquet as pq
    hits = []
    cols = ["task_id", "labels", "images", "ground_truth_best", "ground_truth_worst"]
    for shard in sorted(shards):
        for record in pq.read_table(shard, columns=cols).to_pylist():
            payloads = [im["bytes"] for im in record["images"]]
            ranked = sorted(zip(scorer(payloads), [hashlib.sha256(p).hexdigest() for p in payloads],
                                range(len(payloads)), record["labels"]))
            hits.append((ranked[-1][3] == record["ground_truth_best"], ranked[0][3] == record["ground_truth_worst"]))
    return dict(tasks=len(hits), top1=sum(b for b, _ in hits), bot1=sum(w for _, w in hits), tb1=sum(b and w for b, w in hits))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", type=Path, nargs="*")
    parser.add_argument("--vab", type=Path, nargs=2, metavar="SHARD")
    parser.add_argument("--fit", type=Path, nargs=2, metavar=("IMAGES_ZIP", "TRAIN_CSV"))
    parser.add_argument("--out", type=Path, default=HERE / "kernel_head.npz")
    args = parser.parse_args()
    if args.fit:
        train(*args.fit, args.out)
        sys.exit()
    scorer = Scorer()
    if args.vab:
        print(json.dumps(score_vab(scorer, args.vab)))
    else:
        writer = csv.writer(sys.stdout, lineterminator="\n")
        writer.writerow(["image", "score"])
        for path, value in zip(args.images, scorer([p.read_bytes() for p in args.images])):
            writer.writerow([path, f"{value:.6f}"])
