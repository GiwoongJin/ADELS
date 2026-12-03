# APDDv2 ensemble

Code, protocols, selection records and test predictions for the APDDv2 ensemble (0.884 SROCC / 0.909 PLCC on the 1,002 test images). The files are copied byte for byte from the release asset `apdd_ensemble_bundle.zip` (v1.0.0). The scripts are kept unchanged because the run records list their SHA-256 (`environment.json` in `cloud/dinov3_study/runs/` and `cloud/texture_round/runs/`), so they still assume the working directory `/content/apdd_neural` of the recorded GPU runs.

Not in this folder, but in the release asset at the same paths:

- head weights and normalisation statistics (`*.pt`) and validation arrays (`*.npy`)
- `cloud/*/runs/valid_predictions.csv`, which include the APDDv2 validation scores
- run logs (`run-logs.zip`, `texture-logs.zip`)

The APDDv2 split files (`cloud/train.csv`, `valid.csv`, `test.csv`) come from the APDDv2 release.

## Rounds

| folder | content |
|---|---|
| `cloud/independent/runs/` | heads on four frozen encoders (keys `sig`, `dino`, `giant`, `pe`; `own_protocol.json`), seeds 42, 137, 4217 |
| `cloud/dinov3_study/runs/` | adds DINOv3 ViT-H+/16 (`d3_protocol.json`); its validated mixture is the first-round score |
| `cloud/texture_round/runs/` | adds ConvNeXt-XXLarge (`texture_protocol.json`); the six-encoder heads (`full`, weight 0.625) are mixed with the first round's uncalibrated mixture (`anchor`, weight 0.375), chosen on validation (`selection.json`) |

`cloud/texture_round/runs/test_predictions.csv` column `primary` is the reported ensemble score; it equals `ensemble_total` in `../predictions/apdd_test.csv`.

## Checking the records on CPU

1. Copy `train.csv`, `valid.csv` and `test.csv` from APDDv2 `csvfiles/` (rev 41e006b) into `ensemble/cloud/`.
2. Extract `*.pt`, `*.npy` and `valid_predictions.csv` from `apdd_ensemble_bundle.zip` into `ensemble/` at the same paths.
3. Run, with NumPy and SciPy installed:

```
cd ensemble
python d3_verify.py
python texture_verify.py
```

Both scripts check the recorded SHA-256 of the code, split files, weights and predictions, recompute the metrics, and write `verified_results.json` and `texture_results.json`; the regenerated files should be identical to the copies here.
