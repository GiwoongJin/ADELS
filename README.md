# ADELS: frozen vision encoders for aesthetic assessment (APDDv2, Visual Aesthetic Benchmark)

Code, weights and predictions for "Frozen Vision Encoders for Aesthetic Assessment: Results on APDDv2 and the Visual Aesthetic Benchmark" (Giwoong Jin, 2026).

The main scorer is a frozen DINOv2-B/14 encoder with a kernel ridge regression head, fit only on the total aesthetic scores of the APDDv2 training split (8,019 paintings). The report also includes a 6-encoder ensemble on APDDv2. The Visual Aesthetic Benchmark (VAB) is used for evaluation only; no VAB labels were used.

Weights are also on Hugging Face: https://huggingface.co/GiwoongJin/ADELS

## Results

### APDDv2, official test split (total aesthetic score, n = 1,002)

| model | SROCC | PLCC |
|---|---|---|
| DINOv2-B kernel scorer | 0.835 | 0.866 |
| 6-encoder ensemble | 0.884 | 0.909 |
| ArtQuant checkpoint, same split | 0.869 | 0.893 |
| ArtCLIP checkpoint, same split | 0.812 | 0.839 |

### Visual Aesthetic Benchmark (400 tasks, no VAB training)

| model | Top-1 | Bot-1 | TB-1 |
|---|---|---|---|
| DINOv2-B kernel scorer | 51.8 | 55.8 | 42.5 (170/400) |

The scorer rates each image independently and deterministically, so its choices do not depend on candidate order: its ap@1 and pass^3 values are the same number. Reference values from the VAB paper ([arXiv:2605.12684](https://arxiv.org/abs/2605.12684), Tables 4 and 5): human experts 68.9 TB-1 (ap@1); highest MLLM TB-1 26.5 (Claude-Sonnet-4.6, pass^3) and 42.8 (Doubao-Seed-2.0-Pro, ap@1); highest reward model 38.2 (Q-Align); random 27.5 (ap@1) / 5.3 (pass^3).

The rows in both tables are recomputed from `predictions/` by `reproduce.py`; the VAB reference values are quoted from the paper.

## Setup

Weights are in the [v1.0.0 release](https://github.com/GiwoongJin/ADELS/releases/tag/v1.0.0) (checksums in `SHA256SUMS.txt`) and on [Hugging Face](https://huggingface.co/GiwoongJin/ADELS). Put `dinov2-base.onnx` and `kernel_head.npz` next to `scorer.py`.

```
pip install -r requirements.txt
```

## Usage

```
# score images
python scorer.py some.jpg other.png

# score the VAB tasks
python scorer.py --vab test-00000-of-00002.parquet test-00001-of-00002.parquet

# refit the kernel head on APDDv2 train
python scorer.py --fit APDDv2-images.zip train.csv

# recompute the reported numbers from predictions/
python reproduce.py --apdd test.csv --vab test-00000-of-00002.parquet test-00001-of-00002.parquet

# appendix B sensitivity grid (slow)
python sensitivity.py --images APDDv2-images.zip --train train.csv --valid valid.csv --vab test-00000-of-00002.parquet test-00001-of-00002.parquet
```

## Data

- APDDv2 CSVs (`train.csv`, `valid.csv`, `test.csv`): [BestiVictory/APDDv2](https://github.com/BestiVictory/APDDv2), `csvfiles/` (rev 41e006b). Paper: [arXiv:2411.08545](https://arxiv.org/abs/2411.08545).
- VAB parquet shards: [BakeLab/Visual-Aesthetic-Benchmark](https://huggingface.co/datasets/BakeLab/Visual-Aesthetic-Benchmark) (rev dbbf96f, gated).
- Ensemble heads: `apdd_ensemble_bundle.zip` in the release. Its scripts still use Colab paths.

## License

Code: MIT. The DINOv2 ONNX weights are Apache 2.0 (Meta).
