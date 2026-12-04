"""Read-only NAMLab hierarchy statistics; region IDs carry no semantic class."""
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalize_regions(value, shape):
    value = np.asarray(value)
    require(value.ndim == 2 and value.shape == tuple(shape), "Region matrix does not match native HxW")
    require(value.size > 0 and value.dtype.kind in "iuf", "Region IDs must be real numeric labels")
    require(np.isfinite(value).all() and (value >= 0).all(), "Region IDs must be finite and nonnegative")
    if value.dtype.kind == "f":
        require((value < 2 ** 53).all() and (value == np.floor(value)).all(), "Float region IDs must be exact integers below 2**53")
    elif value.dtype.kind == "u":
        require((value < 2 ** 63).all(), "Region IDs exceed int64 range")
    return value.astype(np.int64, copy=False)


def scalar_labels(decoded, allowed, name):
    value = np.asarray(decoded)
    require(value.ndim == 3 and value.shape[2] == 3, name + " must decode to three channels")
    require(np.all(value == value[:, :, :1]), name + " channels differ; do not infer classes from colors")
    raw = value[:, :, 0]
    require(np.isin(raw, list(allowed)).all(), name + " has an unsupported code")
    return raw


def hierarchy_cells(segs, shape):
    require(isinstance(segs, np.ndarray) and segs.dtype == object and segs.ndim == 2
            and 1 in segs.shape and segs.size > 0, "Expected a nonempty 1xL or Lx1 segs cell vector")
    cells = list(segs.ravel())
    for cell in cells:
        normalize_regions(cell, shape)
    return cells


def region_statistics(regions, scribble, conf):
    require(scribble.shape == conf.shape, "Scribble/conf shape mismatch")
    require(np.isin(scribble, [0, 1, 2]).all(), "Scribble must use 0 unknown, 1 FG, 2 BG")
    require(np.isin(conf, [0, 1, 255]).all(), "Confidence must use 0 BG, 1 FG, 255 uncertain")
    regions = normalize_regions(regions, scribble.shape)
    labels, inverse = np.unique(regions.ravel(), return_inverse=True)
    inverse = inverse.ravel()
    count = len(labels)
    area = np.bincount(inverse, minlength=count)
    def pixels(mask):
        return np.bincount(inverse, weights=mask.ravel(), minlength=count).astype(np.int64)
    fg, bg = pixels(scribble == 1), pixels(scribble == 2)
    confident_fg, confident_bg = pixels(conf == 1), pixels(conf == 0)
    conflict = (fg > 0) & (bg > 0)
    empty = (fg == 0) & (bg == 0)
    return {
        "regions": count, "minimum_region_id": int(labels.min()),
        "region_area_min": int(area.min()), "region_area_median": float(np.median(area)),
        "region_area_max": int(area.max()),
        "scribble_foreground_only_regions": int(((fg > 0) & (bg == 0)).sum()),
        "scribble_background_only_regions": int(((bg > 0) & (fg == 0)).sum()),
        "scribble_conflict_regions": int(conflict.sum()), "scribble_empty_regions": int(empty.sum()),
        "pixels_in_conflict_regions": int(area[conflict].sum()),
        "pixels_in_seedless_regions": int(area[empty].sum()),
        "cam_conf_mixed_regions": int(((confident_fg > 0) & (confident_bg > 0)).sum()),
        "cam_conf_seedless_regions": int(((confident_fg == 0) & (confident_bg == 0)).sum())
    }


def nesting_statistics(coarse, fine):
    coarse = normalize_regions(coarse, np.asarray(fine).shape)
    fine = normalize_regions(fine, coarse.shape)
    fine_ids, inverse = np.unique(fine.ravel(), return_inverse=True)
    inverse = inverse.ravel()
    minima = np.full(len(fine_ids), np.iinfo(np.int64).max, dtype=np.int64)
    maxima = np.full(len(fine_ids), -1, dtype=np.int64)
    np.minimum.at(minima, inverse, coarse.ravel())
    np.maximum.at(maxima, inverse, coarse.ravel())
    broken = minima != maxima
    area = np.bincount(inverse, minlength=len(fine_ids))
    return {
        "coarse_regions": int(np.unique(coarse).size), "fine_regions": len(fine_ids),
        "violating_fine_regions": int(broken.sum()),
        "pixels_in_violating_regions": int(area[broken].sum()),
        "nested": not bool(broken.any())
    }
