<p align="center"><img src="assets/adels-logo.png" alt="A DELS logo" width="420"></p>

# ADELS

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24779682.svg)](https://doi.org/10.5281/zenodo.24779682)

Code, trained components and per-item predictions for two aesthetic scorers built on frozen vision encoders, evaluated on the APDDv2 test split and the Visual Aesthetic Benchmark (VAB).

- **Kernel scorer**: a frozen DINOv2-B/14 with kernel ridge regression, fitted to the total scores of the 8,019 APDDv2 training images. This is the scorer used on VAB.
- **Ensemble**: heads trained on features from six frozen encoders, reported on APDDv2. Code, protocols and run records are in [`ensemble/`](ensemble/README.md).

The kernel scorer's weights are also on Hugging Face: https://huggingface.co/GiwoongJin/ADELS

## Results

### APDDv2 test split (total score, 1,002 images)

| method | SROCC | PLCC |
|---|---|---|
| ArtCLIP, reported ([Jin et al., 2024](https://arxiv.org/abs/2411.08545)) | 0.81 | 0.84 |
| ArtQuant, reported ([Liu et al., 2026](https://arxiv.org/abs/2512.23413)) | 0.871 | 0.894 |
| PSD Student, reported ([Doan et al., 2026](https://doi.org/10.1007/978-981-92-8104-6_5)) | 0.876 | 0.906 |
| PSD Teacher-WA, reported ([Doan et al., 2026](https://doi.org/10.1007/978-981-92-8104-6_5)) | 0.880 | 0.908 |
| ArtCLIP, public checkpoint recomputed on the same files | 0.812 | 0.839 |
| ArtQuant, public checkpoint recomputed on the same files | 0.869 | 0.893 |
| kernel scorer, DINOv2-B/14 | 0.835 | 0.866 |
| ensemble, six encoders | 0.884 | 0.909 |

Reported rows keep the precision given by their authors. 55 test images are byte-identical to training or validation images, and a combined byte and perceptual-hash screen flags 82 (`overlap_screen.py`, output in `predictions/apdd_test_overlap.csv`). On the remaining 920 images the ensemble gives 0.885 / 0.911 and the ArtQuant checkpoint 0.868 / 0.894. The `source_*` columns of that file compare the test images with a private image set that is not distributed; they flag none.

### Visual Aesthetic Benchmark (400 tasks)

Percentage of tasks in which the highest-scored image is the expert choice for best (Top-1), the lowest-scored image is the choice for worst (Bot-1), or both (TB-1).

| scorer | Top-1 | Bot-1 | TB-1 | TB-1 fine art | TB-1 illustration | TB-1 photography |
|---|---|---|---|---|---|---|
| random choice ¹ | 37.2 | 37.2 | 27.5 | 36.0 | 19.2 | 23.7 |
| human experts ¹ | 77.7 | 80.1 | 68.9 | 74.7 | 54.4 | 72.4 |
| RealQA-ava ¹ | 44.2 | 42.2 | 30.2 | 36.6 | 15.0 | 33.8 |
| Q-Instruct ¹ | 38.5 | 51.5 | 31.2 | 34.2 | 21.0 | 35.2 |
| ArtiMuse ¹ | 44.2 | 51.2 | 34.8 | 46.0 | 20.0 | 32.4 |
| PEAS-ava ¹ | 49.0 | 48.2 | 37.0 | 44.1 | 13.0 | 46.0 |
| PEAS-aes ¹ | 48.5 | 49.5 | 37.8 | 44.1 | 22.0 | 41.7 |
| Q-Align ¹ | 52.2 | 47.8 | 38.2 | 44.7 | 16.0 | 46.8 |
| ArtCLIP, APDDv2 checkpoint | 45.0 | 47.3 | 35.0 | 47.2 | 20.0 | 31.7 |
| kernel scorer (170/400 tasks) | 51.8 | 55.8 | 42.5 | 57.1 | 20.0 | 41.7 |

¹ Reproduced from Table 16 of the benchmark paper ([Feng et al., 2026](https://arxiv.org/abs/2605.12684)), which gives the reference for each scorer.

Each image is scored independently, so the result does not depend on candidate order.

Rows computed here (the recomputed checkpoints, the kernel scorer and the ensemble, in both tables, and the 920-image figures) are reproduced from `predictions/` by `reproduce.py`.

## How the kernel scorer's settings were chosen

The descriptor, kernel parameter and ridge penalty were chosen by APDDv2 validation SROCC from the grid fixed in the study protocol: final-layer features alone or together with patch statistics from blocks 4 and 8 (equal weight), γ ∈ {0.5, 2}, ridge ∈ {0.1, 1}. The protocol also included a variant with a train-fitted mean function from an earlier, unreleased scorer; it was not selected. The selected setting is final layer + blocks 4 and 8, γ = 2, ridge 0.1. VAB labels are not used to fit or select the scorer. Both test sets were also evaluated during development.

`sensitivity.py` evaluates a wider grid of 200 settings (γ ∈ {0.5, 1, 2, 4, 8}, ridge ∈ {0.01, 0.03, 0.1, 0.3, 1}, intermediate weight ∈ {0, 0.25, 0.5, 0.75}, with or without quadrant means). Its output is in `predictions/sensitivity.csv`. In this grid VAB TB-1 ranges from 133 to 176 tasks (median 167). The released setting solves 170 and ranks 14th by APDDv2 validation SROCC; the setting with the highest validation SROCC (γ = 1, ridge 0.1) solves 173.

## Setup

Weights are in the [v1.1.0 release](https://github.com/GiwoongJin/ADELS/releases/tag/v1.1.0) (checksums in `SHA256SUMS.txt`) and on [Hugging Face](https://huggingface.co/GiwoongJin/ADELS). Put `dinov2-base.onnx` and `kernel_head.npz` next to `scorer.py`.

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

# overlap screen of the APDDv2 test split against train and validation
python overlap_screen.py --images APDDv2-images.zip --csv-dir csvfiles

# 200-setting sensitivity grid (slow)
python sensitivity.py --images APDDv2-images.zip --train train.csv --valid valid.csv --vab test-00000-of-00002.parquet test-00001-of-00002.parquet
```

## Data

- APDDv2 CSVs (`train.csv`, `valid.csv`, `test.csv`): [BestiVictory/APDDv2](https://github.com/BestiVictory/APDDv2), `csvfiles/` (rev 41e006b).
- VAB parquet shards: [BakeLab/Visual-Aesthetic-Benchmark](https://huggingface.co/datasets/BakeLab/Visual-Aesthetic-Benchmark) (rev dbbf96f, gated).
- Ensemble weights, validation files and logs: `apdd_ensemble_bundle.zip` in the v1.0.0 release; `ensemble/README.md` describes how to restore them and check the records.

The benchmark images are distributed by their maintainers under their own licences.

## License

- Code: MIT.
- `dinov2-base.onnx`: Apache 2.0 (Meta).
- `kernel_head.npz` contains DINOv2 descriptors of the 8,019 APDDv2 training images and is derived from APDDv2. It follows the APDDv2 dataset terms (the dataset's `LICENSE FOR DATASET` file gives CC BY 4.0, its README CC BY-NC-ND 4.0) and is provided for non-commercial research use.
