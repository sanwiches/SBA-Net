# SBA-Net NAMLab B1/R1 Evaluation

Test set: S-EOR, 600 images.

Model: SSBANet_Vgg16

Input: RGB 352x352.

Normalization: S-EOR mean/std.

Output: sigmoid(sal_map).

Upsampling: bilinear, align_corners=False.

No multi-scale testing and no flip testing.
Inference PNG export does not apply per-image Min-Max.
PySODMetrics applies per-image Min-Max during scoring.
GT is thresholded internally using gt > 128.

Metrics: PySODMetrics 1.6.2.

Groups:
- Historical: 2026-12-03 prediction maps, recomputed.
- B1: Original loss baseline.
- R1: NAMLab region expansion and auxiliary loss.

Full prediction maps remain on the experiment server.
Training checkpoints were not modified.
