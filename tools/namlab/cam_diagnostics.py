"""Pure diagnostics for existing CAM outputs; no relabeling or model execution."""
import ast
import numpy as np
from region_checks import require


def foreground_quality(scribble, confidence, boundary):
    require(scribble.ndim == confidence.ndim == boundary.ndim == 2
            and scribble.shape == confidence.shape == boundary.shape, "Label shapes differ")
    require(np.isin(scribble, [0, 1, 2]).all(), "Unexpected scribble code")
    require(np.isin(confidence, [0, 1, 255]).all(), "Unexpected confidence code")
    require(np.isin(boundary, [0, 50, 100, 150, 200]).all(), "Unexpected boundary code")
    foreground = scribble == 1
    fg = int(foreground.sum())
    bg = int((scribble == 2).sum())
    fg_as_bg = int((foreground & (confidence == 0)).sum())
    return {
        "foreground_seed_pixels": fg, "background_seed_pixels": bg,
        "unannotated": fg + bg == 0,
        "foreground_seed_as_confident_background": fg_as_bg,
        "foreground_seed_as_uncertain": int((foreground & (confidence == 255)).sum()),
        "foreground_seed_as_foreground": int((foreground & (confidence == 1)).sum()),
        "all_foreground_seeds_confident_background": fg > 0 and fg_as_bg == fg,
        "foreground_seed_present_but_no_foreground_response": fg > 0 and not bool((confidence == 1).any()),
        "confidence_all_background": bool((confidence == 0).all()),
        "boundary_all_zero": bool((boundary == 0).all()),
        "boundary_positive_pixels": int(np.isin(boundary, [100, 150]).sum())
    }


def to_cpu_array(value):
    if hasattr(value, "detach"):
        require(value.device.type == "cpu", "CAM tensor is not on CPU")
        return value.detach().numpy()
    return np.asarray(value)


def describe_cam(cam_dict, native_hw):
    require(isinstance(cam_dict, dict), "CAM file must contain a dictionary")
    keys = to_cpu_array(cam_dict["keys"]).reshape(-1)
    cams = to_cpu_array(cam_dict["high_res"])
    background = bool(cam_dict.get("is_background", False))
    require(keys.dtype.kind in "iu" and np.all((keys >= 0) & (keys < 17)), "Invalid CAM class keys")
    require(len(np.unique(keys)) == len(keys), "Duplicate CAM class keys")
    require(cams.dtype.kind in "iuf" and np.isfinite(cams).all(), "CAM contains invalid values")
    result = {"is_background": background, "keys": keys.astype(int).tolist(),
              "high_res_shape": list(cams.shape), "high_res_dtype": str(cams.dtype),
              "high_res_all_zero": bool(cams.size == 0 or np.all(cams == 0)), "channels": []}
    if background:
        result["background_payload_empty"] = keys.size == 0 and cams.size == 0
        return result, keys, cams
    require(cams.ndim == 3 and cams.shape == (len(keys),) + tuple(native_hw) and len(keys) > 0,
            "CAM channels or native coordinates disagree")
    for index, channel in enumerate(cams):
        result["channels"].append({"class_key": int(keys[index]), "min": float(channel.min()),
            "max": float(channel.max()), "mean": float(channel.mean()),
            "pixels_gt_030": int((channel > 0.30).sum()), "pixels_gt_007": int((channel > 0.07).sum()),
            "quantiles_0_25_50_75_95_99_100": np.quantile(channel, [0, .25, .5, .75, .95, .99, 1]).tolist()})
    return result, keys, cams


def threshold_indices(cams, threshold):
    return np.argmax(np.pad(cams, ((1, 0), (0, 0), (0, 0)),
                            mode="constant", constant_values=threshold), axis=0)


def combine_confidence(keys, foreground_index, background_index):
    mapped = np.pad(np.asarray(keys) + 1, (1, 0), mode="constant")
    fg, bg = mapped[foreground_index], mapped[background_index]
    confidence = fg.copy()
    confidence[fg == 0] = 255
    confidence[bg + fg == 0] = 0
    confidence[(confidence > 0) & (confidence < 255)] = 1
    return confidence.astype(np.uint8)


def frozen_crf_callable(source, densecrf_module, unary_function):
    tree = ast.parse(source)
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name == "crf_inference_label"]
    require(len(functions) == 1 and not functions[0].decorator_list, "Unexpected CRF definition")
    namespace = {"np": np, "dcrf": densecrf_module, "unary_from_labels": unary_function}
    # Execute only the audited function definition, never imutils/config module imports.
    module = ast.Module(body=functions, type_ignores=[])
    exec(compile(module, "<frozen_crf_function_only>", "exec"), namespace)
    return namespace["crf_inference_label"]
