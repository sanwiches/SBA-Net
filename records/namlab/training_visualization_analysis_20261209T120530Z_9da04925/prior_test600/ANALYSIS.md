# SBA-Net B1/R1 NAMLab Visual Analysis

Date: 2026-12-09
Dataset: S-EOR
Test images: 600

## Experimental groups

B1: SBA-Net + MiT-B1 original loss baseline.

R1: B1 with NAMLab coarse/middle/fine region
auxiliary supervision.

Region loss weights: 0.10, 0.15, 0.25.

Both groups: 80 epochs, 28000 updates.

## Diagnostic results

| Metric | B1 | R1 |
|---|---:|---:|
| MAE | 0.013202 | 0.014895 |
| Foreground Recall | 0.823615 | 0.860465 |
| Background FPR | 0.004950 | 0.009213 |

These are per-image macro-averaged diagnostic metrics,
not official PySODMetrics benchmark scores.

## Preliminary observations

1. R1 improves foreground recall on several examples.
2. R1 also increases background false positives.
3. Some examples show improved target coverage.
4. Other examples show diffuse responses or reduced
   foreground recall.
5. Thin and sparse targets require further investigation.

## Representative cases

Positive trade-offs:
0008, 0054, 0063, 0192, 1973.

Negative or mixed cases:
0143, 0144, 0363, 0903, 1343, 1537, 1753.

The selected examples are category-based extreme cases,
not a random sample.

## Conclusion

The current experiment does not establish an overall
performance improvement from NAMLab.

Further analysis should examine official metrics,
prediction calibration, background leakage and
thin-structure continuity.

