"""Native CAM geometry diagnostics; no rescaling of CAM amplitudes."""
import math
import numpy as np
from region_checks import require


def spatial_statistics(channel, scribble=None):
    value = np.asarray(channel)
    require(value.ndim == 2 and value.size > 0 and value.dtype.kind in "iuf", "Expected numeric native HxW")
    require(np.isfinite(value).all() and (value >= 0).all(), "Invalid nonnegative CAM")
    h, w = value.shape
    maximum, mass = float(value.max()), float(value.sum(dtype=np.float64))
    peak = np.unravel_index(int(value.argmax()), value.shape) if maximum > 0 else None
    result = {"shape": [h, w], "min": float(value.min()), "max": maximum, "mean": float(value.mean()),
        "all_zero": maximum == 0, "positive_pixels": int((value > 0).sum()),
        "positive_mass": mass, "first_max_yx": [int(x) for x in peak] if peak else None,
        "max_position_count": int((value == maximum).sum()) if maximum > 0 else 0,
        "first_max_normalized_yx": [peak[0] / max(h-1, 1), peak[1] / max(w-1, 1)] if peak else None,
        "mass_centroid_yx": [(value.sum(axis=1, dtype=np.float64) * np.arange(h)).sum() / mass,
                             (value.sum(axis=0, dtype=np.float64) * np.arange(w)).sum() / mass] if mass else None,
        "thresholds": {}}
    for key, threshold in (("030", .30), ("007", .07)):
        mask = value > threshold
        ys, xs = np.nonzero(mask)
        count = len(ys)
        result["thresholds"][key] = {
            "pixels": count, "bbox_y0_x0_y1_x1_exclusive":
                [int(ys.min()), int(xs.min()), int(ys.max()+1), int(xs.max()+1)] if count else None,
            "top_5percent_rows": int(mask[:max(1, math.ceil(h*.05))].sum()),
            "top_5percent_rows_fraction_of_response": float(mask[:max(1, math.ceil(h*.05))].sum()/count) if count else None}
    if scribble is not None:
        require(scribble.shape == value.shape and np.isin(scribble, [0, 1, 2]).all(), "Scribble shape/codes differ")
        groups = {}
        for name, code in (("foreground", 1), ("background", 2), ("unannotated", 0)):
            selected = value[scribble == code]
            groups[name] = {"pixels": int(selected.size),
                "min": float(selected.min()) if selected.size else None,
                "max": float(selected.max()) if selected.size else None,
                "mean": float(selected.mean()) if selected.size else None,
                "gt030": int((selected > .30).sum()), "gt007": int((selected > .07).sum())}
        result["scribble_support"] = groups
    return result
