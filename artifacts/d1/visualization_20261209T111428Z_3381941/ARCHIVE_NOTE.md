# D1 B1/R1 Visualization Archive

Date: 2026-12-09

## Experimental basis

- Test images: 600
- B1 and R1 predictions: fingerprint verified
- Dense test GT: fingerprint verified
- Training NAMLab layer examples: 6
- NAMLab levels: 15, 30, 45

## Main finding

R1 currently underperforms B1 on all nine aggregate
evaluation metrics.

The strongest degradation is observed in Weighted-F.
Per-image analysis identifies both degraded and improved
samples, motivating future adaptive layer selection.

## Important limitation

Training NAMLab-expanded targets are weak pseudo-labels,
not dense ground truth.

The visualization did not run training or inference.
No model checkpoint or original dataset is included.

## Next research direction

1. Analyze representative degradation cases.
2. Investigate foreground/background expansion.
3. Compare NAMLab layer-specific effects.
4. Design adaptive region-level selection.
5. Investigate boundary supervision after diagnosing
   the current region-supervision failure.
