# D1 formal B1/R1 paired result archive

- Date: 2026-12-09
- Server project: `/home/data2/XintongHu/SBA-Net-MiTB1-NAMLab-D1`
- Repository branch: `exp/namlab-region-20261204`
- Scope: partial metadata archive transcribed from the server terminal output. This is not yet a byte-for-byte mirror of the server run directories.

## Experiment setup

| Setting | B1 control | R1 region |
|---|---:|---:|
| Region weights | [0, 0, 0] | [0.1, 0.15, 0.25] |
| Seed | 10 | 10 |
| Epochs | 80 | 80 |
| Batch size | 4 | 4 |
| Input size | 352 | 352 |
| Optimizer | Adam, lr=1e-4, wd=5e-4 | Adam, lr=1e-4, wd=5e-4 |
| Scheduler | ExponentialLR, gamma=0.9 | ExponentialLR, gamma=0.9 |
| Training state | complete | complete |

The paired audit reported only two config differences: `group` and `region_weights`. All 80 epoch data-order fingerprints were identical. GT fingerprint and seven shared provenance fingerprints were equal. Inference checkpoint hashes matched the corresponding training reports.

## Official 600-image evaluation

| Metric | B1 | R1 | R1 − B1 |
|---|---:|---:|---:|
| S-measure | 0.868519 | 0.852133 | -0.016387 |
| Weighted-F | 0.777147 | 0.689062 | -0.088085 |
| Fmax | 0.818239 | 0.808389 | -0.009850 |
| Favg | 0.802054 | 0.778845 | -0.023210 |
| F-adaptive | 0.717600 | 0.662482 | -0.055118 |
| Emax | 0.938850 | 0.935624 | -0.003226 |
| Eavg | 0.928726 | 0.917133 | -0.011593 |
| E-adaptive | 0.884397 | 0.853346 | -0.031050 |
| MAE ↓ | 0.011347 | 0.015633 | +0.004286 |

Both groups produced 600 prediction PNG files. Evaluation used Python 3.10.22, PySODMetrics 1.6.2, NumPy 1.24.4, SciPy 1.10.1, Pillow 9.5.0 and OpenCV 4.8.1.

## Interpretation

For this paired run, R1 is worse than B1 on every reported metric. Weighted-F has the largest absolute decrease (-0.088085), while MAE increases by 0.004286. This is an observed result for one run pair, not a multi-seed statistical conclusion.

## Run identifiers and checkpoint fingerprints

- B1 training: `train_B1_20261205T112951Z_3376c1c5`
- R1 training: `train_R1_20261205T174213Z_d33c3689`
- B1 evaluation: `evaluation_B1_20261209T074641Z_8fb02743`
- R1 evaluation: `evaluation_R1_20261209T075810Z_2c660192`
- B1 checkpoint SHA256: `d1501cb6c3dbe898db645ba439a572cbf1db0722cb37c9b0e534967737384ef2`
- R1 checkpoint SHA256: `7860aa13dcd611de1d8f7cfc45dd8b25efd17a1b2743a879654d9f94b0ee2142`

See `result_manifest.json` for machine-readable metrics, paths, config, paired audit and evaluation environment.

## Archive limitations / follow-up required

This commit preserves the metrics and audit facts visible in the supplied terminal output. It does **not** include the checkpoint binaries, the 1,200 prediction PNGs, raw run JSON/JSONL files, or the D1-specific source tree. The inspected GitHub branch contains the NAMLab modules and pair-training tools but does not contain a `d1/` directory or `evaluate_d1.py`. The server-side Git root, branch, remotes, dirty state and exact source commit for the D1 directory must be checked before claiming a complete source-and-result archive.

Do not overwrite this archive. Add separately named files after copying and verifying the original server artifacts.
