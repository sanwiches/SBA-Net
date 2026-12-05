"""Preview-only candidates; region IDs never supply semantic truth."""
import numpy as np
from region_checks import require, normalize_regions


def point_seed_protection(confidence, scribble):
    require(confidence.ndim == 2 and confidence.shape == scribble.shape, "Native shapes differ")
    require(np.isin(confidence, [0, 1, 255]).all() and np.isin(scribble, [0, 1, 2]).all(), "Invalid label code")
    result = confidence.copy().astype(np.uint8)
    result[scribble == 1] = 1
    result[scribble == 2] = 0
    return result


def region_ignore_candidate(confidence, scribble, regions):
    """Withdraw contradictory confidence, preserving observed seed pixels."""
    regions = normalize_regions(regions, confidence.shape)
    protected = point_seed_protection(confidence, scribble)
    result = protected.copy()
    _, inverse = np.unique(regions.ravel(), return_inverse=True)
    inverse = inverse.ravel()
    fg = np.bincount(inverse, weights=(scribble == 1).ravel())
    bg = np.bincount(inverse, weights=(scribble == 2).ravel(), minlength=len(fg))
    fg_only, bg_only = (fg > 0) & (bg == 0), (bg > 0) & (fg == 0)
    mixed = (fg > 0) & (bg > 0)
    idx, unannotated = inverse.reshape(confidence.shape), scribble == 0
    remove_bg = fg_only[idx] & (result == 0) & unannotated
    remove_fg = bg_only[idx] & (result == 1) & unannotated
    remove_mixed = mixed[idx] & unannotated
    result[remove_bg | remove_fg | remove_mixed] = 255
    require(not np.any((result != 255) & (result != protected)), "Region created a confident label")
    require(np.array_equal(result[~unannotated], protected[~unannotated]), "Observed seeds changed")
    return result, {
        "regions": len(fg), "foreground_only_regions": int(fg_only.sum()),
        "background_only_regions": int(bg_only.sum()), "conflict_regions": int(mixed.sum()),
        "seedless_regions": int(((fg == 0) & (bg == 0)).sum()),
        "background_to_ignore_pixels": int(remove_bg.sum()),
        "foreground_to_ignore_pixels": int(remove_fg.sum()),
        "conflict_region_unannotated_pixels": int(remove_mixed.sum()),
        "changed_pixels_vs_point_control": int((result != protected).sum()),
        "new_confident_pixels_outside_scribbles": 0}


def native_box_mean(indicator, window):
    require(indicator.ndim == 2 and indicator.size > 0, "Expected nonempty HxW")
    require(isinstance(window, int) and window > 0 and window % 2 == 1, "Use a positive odd window")
    values = np.asarray(indicator, dtype=np.int64)
    integral = np.pad(values, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    h, w = values.shape
    radius = window // 2
    top, bottom = np.maximum(np.arange(h) - radius, 0), np.minimum(np.arange(h) + radius + 1, h)
    left, right = np.maximum(np.arange(w) - radius, 0), np.minimum(np.arange(w) + radius + 1, w)
    sums = (integral[bottom[:, None], right[None, :]] - integral[top[:, None], right[None, :]]
            - integral[bottom[:, None], left[None, :]] + integral[top[:, None], left[None, :]])
    sizes = (bottom - top)[:, None] * (right - left)[None, :]
    return sums.astype(np.float32) / sizes.astype(np.float32)


def confidence_to_boundary(confidence, window=13, theta_scale=.30, theta_diff=.10):
    """Frozen binary rule: clipped native windows; unknowns remain in denominator."""
    require(confidence.ndim == 2 and np.isin(confidence, [0, 1, 255]).all(), "Confidence must be 0/1/255")
    bg, fg = native_box_mean(confidence == 0, window), native_box_mean(confidence == 1, window)
    result = np.full(confidence.shape, 200, np.uint8)
    result[(bg > theta_scale * 2) & ((bg - fg) >= theta_diff * 2)] = 0
    result[(fg > theta_scale * 2) & ((fg - bg) >= theta_diff * 2)] = 50
    result[(np.minimum(fg, bg) > theta_scale) & (np.abs(fg - bg) < theta_diff)] = 150
    # The frozen binary confidence has no class 2, so its FG-FG boundary mask is empty.
    return result


def candidate_statistics(confidence, boundary, scribble):
    return {
        "confidence_counts": {str(v): int((confidence == v).sum()) for v in (0, 1, 255)},
        "boundary_counts": {str(v): int((boundary == v).sum()) for v in (0, 50, 100, 150, 200)},
        "foreground_seed_as_background": int(((scribble == 1) & (confidence == 0)).sum()),
        "foreground_seed_as_uncertain": int(((scribble == 1) & (confidence == 255)).sum()),
        "foreground_seed_as_foreground": int(((scribble == 1) & (confidence == 1)).sum()),
        "background_seed_as_foreground": int(((scribble == 2) & (confidence == 1)).sum()),
        "unannotated_foreground_pixels": int(((scribble == 0) & (confidence == 1)).sum()),
        "unannotated_background_pixels": int(((scribble == 0) & (confidence == 0)).sum())}
