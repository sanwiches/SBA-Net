# D1 visualization analysis

- Test images: 600
- Selected test cases: 58
- Training NAMLab panels: 6
- B1/R1 predictions and dense test GT were fingerprint-verified.
- No model was loaded; no training or inference was run.

## Aggregate R1 - B1

| Metric | B1 | R1 | Delta |
|---|---:|---:|---:|
| S-measure | 0.868519 | 0.852133 | -0.016387 |
| Weighted-F | 0.777147 | 0.689062 | -0.088085 |
| Fmax | 0.818239 | 0.808389 | -0.009850 |
| Favg | 0.802054 | 0.778845 | -0.023210 |
| F-adaptive | 0.717600 | 0.662482 | -0.055118 |
| Emax | 0.938850 | 0.935624 | -0.003226 |
| Eavg | 0.928726 | 0.917133 | -0.011593 |
| E-adaptive | 0.884397 | 0.853346 | -0.031050 |
| MAE | 0.011347 | 0.015633 | +0.004286 |

## Selection groups

- **both_metrics_worse** (15): 0250, 0060, 1670, 0302, 1771, 1814, 0015, 0016, 1818, 0879, 1537, 0388, 0339, 1345, 1438
- **largest_mae_increase** (8): 1891, 1892, 1862, 1861, 0250, 1893, 1894, 0811
- **largest_f_drop** (8): 0060, 1670, 1364, 0250, 1771, 1827, 1909, 1621
- **strongest_improvement** (8): 1852, 0054, 1610, 1712, 0257, 1973, 0354, 0335
- **near_neutral** (8): 0755, 1027, 1975, 1970, 0770, 0095, 1927, 0607
- **small_foreground** (5): 1000, 1080, 1425, 1587, 1346
- **large_foreground** (5): 0054, 0191, 0243, 1973, 0186
- **many_components** (5): 0004, 0910, 1118, 0846, 0947
- **thin_or_elongated** (5): 1862, 1849, 0820, 1537, 0808

## Reading the panels

- In test error maps, red = false positive and blue = false negative.
- Test error maps use the prediction's adaptive threshold for visual diagnosis.
- Training layer panels show valid NAMLab-expanded pixels plus the original scribble; gray = ignored/unlabeled.
- The training target panels are not dense GT and must not be evaluated as test GT.
