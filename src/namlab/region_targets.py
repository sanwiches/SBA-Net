"""NAMLab pure-label propagation, ported from GeleNet fbc73db.

The propagation policy matches region_targets.py (Git blob f62bc810e8f3066764d22619e67c271e0dac055a).
Additional validation accepts exact MATLAB integer-valued doubles without treating
region numbers as continuous features. This module does not import a model or GT.
"""
import numpy as np


def quartile_levels(count):
    if not isinstance(count, (int, np.integer)) or isinstance(count, bool) or count < 1:
        raise ValueError("A positive hierarchy length is required")
    return [max(count // 4, 1), max(count // 2, 1), max(3 * count // 4, 1)]


def normalize_regions(regions, shape):
    regions = np.asarray(regions)
    if regions.ndim != 2 or regions.shape != tuple(shape):
        raise ValueError("Region matrix must match native image HxW")
    if regions.dtype.kind not in "iuf" or regions.size == 0:
        raise ValueError("Region labels must be real numeric IDs")
    if not np.isfinite(regions).all() or (regions < 0).any():
        raise ValueError("Region IDs must be finite and nonnegative")
    if regions.dtype.kind == "f":
        if (regions >= 2 ** 53).any() or not np.equal(regions, np.floor(regions)).all():
            raise ValueError("Floating region IDs must be exact integers below 2**53")
    elif regions.dtype.kind == "u" and (regions >= 2 ** 63).any():
        raise ValueError("Region IDs exceed int64 range")
    return regions.astype(np.int64, copy=False)


def decode_scribble(decoded):
    """Decode the same cv2 IMREAD_COLOR values that fetch4 actually consumes."""
    if decoded is None or decoded.ndim != 3 or decoded.shape[2] != 3:
        raise ValueError("Scribble must decode to a three-channel color image")
    if not np.all(decoded == decoded[:, :, :1]):
        raise ValueError("Scribble channels differ; do not infer classes from colors")
    raw = decoded[:, :, 0]
    if not np.isin(raw, [0, 1, 2]).all():
        raise ValueError("Expected fetch4 scribble encoding 0=unknown, 1=FG, 2=BG")
    return (raw == 1).astype(np.uint8), (raw != 0).astype(np.uint8)


def propagate(regions, target, valid):
    if target.ndim != 2 or target.shape != valid.shape:
        raise ValueError("Native target and valid mask shapes must agree")
    regions = normalize_regions(regions, target.shape)
    if not np.isin(valid, [0, 1]).all() or not np.isin(target[valid.astype(bool)], [0, 1]).all():
        raise ValueError("Observed labels and valid mask must be binary")
    _, inverse = np.unique(regions.ravel(), return_inverse=True)
    inverse = inverse.ravel()
    ids = inverse.reshape(regions.shape)
    fg = np.bincount(inverse, weights=((target == 1) & (valid == 1)).ravel())
    bg = np.bincount(inverse, weights=((target == 0) & (valid == 1)).ravel(), minlength=len(fg))
    accepted = (fg > 0) ^ (bg > 0)
    labels = (fg > 0)[ids].astype(np.uint8)
    mask = (accepted[ids] & (valid == 0)).astype(np.uint8)
    labels[mask == 0] = 0
    stats = dict(regions=len(fg), foreground_only=int(((fg > 0) & (bg == 0)).sum()),
                 background_only=int(((bg > 0) & (fg == 0)).sum()),
                 conflict=int(((fg > 0) & (bg > 0)).sum()), empty=int(((fg == 0) & (bg == 0)).sum()),
                 expanded_pixels=int(mask.sum()),
                 expanded_foreground=int(((labels == 1) & (mask == 1)).sum()),
                 expanded_background=int(((labels == 0) & (mask == 1)).sum()))
    return labels, mask, stats
