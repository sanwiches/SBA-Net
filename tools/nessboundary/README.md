# NESSBoundary

## Experiment objective

Replace the original SBA-Net region boundary supervision
with NAMLab/NESS-Net hierarchical region boundary supervision.

## Fixed hierarchy selection

Use NESS-Net map[0] for every image.

The MAT serialization reverses the hierarchy order,
therefore map[0] corresponds to cells[-1].

No per-image adaptive layer selection is used.

## Edge extraction

The C++ implementation reproduces the validated
NESS-Net boundary scanning logic.

## Label encoding

- 0: non-edge
- 150: region boundary
- 200: not artificially generated

## Data

Generated PNG labels are stored outside this repository.

Dataset:
S-EOR, 1400 training images and 600 test images.

## Reproducibility

The generator records source file hashes,
output hashes, dimensions, region counts,
edge pixel counts and edge ratios.
