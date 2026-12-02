code and weights for "Frozen Vision Encoders for Aesthetic Assessment: Results on APDDv2 and the Visual Aesthetic Benchmark"

APDDv2 test 0.884 / 0.909 (ensemble), 0.835 / 0.866 (dinov2-b kernel)
VAB tb1 170/400 with the kernel one

weights in releases (also on hf: https://huggingface.co/GiwoongJin/ADELS). put dinov2-base.onnx and kernel_head.npz next to scorer.py

pip install -r requirements.txt
python scorer.py some.jpg other.png
python scorer.py --vab test-00000-of-00002.parquet test-00001-of-00002.parquet
python scorer.py --fit APDDv2-images.zip train.csv
python reproduce.py --apdd test.csv --vab test-00000-of-00002.parquet test-00001-of-00002.parquet
python sensitivity.py --images APDDv2-images.zip --train train.csv --valid valid.csv --vab test-00000-of-00002.parquet test-00001-of-00002.parquet   (appendix B grid, slow)

csv files from https://github.com/BestiVictory/APDDv2 , parquet from https://huggingface.co/datasets/BakeLab/Visual-Aesthetic-Benchmark
ensemble stuff is in apdd_ensemble_bundle.zip (colab paths, sorry)

MIT. dinov2 onnx is apache 2.0 from meta
