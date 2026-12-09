# D1 B1/R1 Training and Evaluation Archive

Date: 2026-12-09

## Experimental groups

B1: Baseline, region_weights = [0, 0, 0]
R1: NAMLab auxiliary supervision,
    region_weights = [0.1, 0.15, 0.25]

## Training

Both groups completed 80 epochs.
Training records include resolved configurations,
epoch logs and completion reports.

## Evaluation

Both groups were evaluated on the same 600-image
test set using the same dense GT fingerprint.

Evaluation records include metrics, curves,
inference provenance and R1 comparison results.

## Reproducibility

Checkpoint SHA256 fingerprints are retained
in train_complete.json.

Checkpoint binaries and full prediction directories
remain in the server experiment storage.
They are not duplicated in ordinary Git history.

The original experiment directories remain unchanged.
