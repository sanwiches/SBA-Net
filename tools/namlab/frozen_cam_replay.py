"""Isolated frozen-source CPU replay helpers; no original files are patched."""
import ast
from types import SimpleNamespace
import numpy as np
from region_checks import require


def selected_definitions(source, names):
    tree = ast.parse(source)
    found = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    require(len(found) == len(names) and {n.name for n in found} == set(names), "Frozen definitions changed")
    require(all(not node.decorator_list for node in found), "Decorated source is not supported")
    return ast.Module(body=found, type_ignores=[])


def normalizer_from_source(source):
    namespace = {"np": np, "__name__": "_frozen_normalizer"}
    exec(compile(selected_definitions(source, {"Normalize"}), "<frozen_Normalize_only>", "exec"), namespace)
    return namespace["Normalize"]


def cam_definition_without_bootstrap(source):
    tree = selected_definitions(source, {"CAM"})
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "resnet50"
             and isinstance(node.func.value, ast.Name) and node.func.value.id == "ResNet50"]
    require(len(calls) == 1, "Unexpected CAM backbone construction")
    pretrained = [kw for kw in calls[0].keywords if kw.arg == "pretrained"]
    require(len(pretrained) == 1 and isinstance(pretrained[0].value, ast.Constant)
            and pretrained[0].value.value is True, "Unexpected pretrained bootstrap")
    # Only this in-memory initialization flag changes; strict state loading follows.
    pretrained[0].value = ast.copy_location(ast.Constant(value=False), pretrained[0].value)
    return ast.fix_missing_locations(tree)


def build_frozen_cam(torch, backbone_source, cam_source):
    namespace = {"nn": torch.nn, "torch": torch, "__name__": "_frozen_backbone"}
    definitions = selected_definitions(backbone_source, {"conv3x3", "conv1x1", "BasicBlock", "Bottleneck", "ResNet", "resnet50"})
    exec(compile(definitions, "<frozen_backbone_definitions_only>", "exec"), namespace)
    cam_namespace = {"nn": torch.nn, "F": torch.nn.functional, "torch": torch,
                     "ResNet50": SimpleNamespace(resnet50=namespace["resnet50"]), "__name__": "_frozen_cam"}
    exec(compile(cam_definition_without_bootstrap(cam_source), "<frozen_CAM_without_download>", "exec"), cam_namespace)
    return cam_namespace["CAM"]()


def compare_arrays(candidate, saved, atol, rtol):
    require(candidate.shape == saved.shape and candidate.size > 0, "Replay/saved shape mismatch")
    require(np.isfinite(candidate).all() and np.isfinite(saved).all(), "Nonfinite replay")
    delta = np.abs(candidate.astype(np.float64) - saved.astype(np.float64))
    return {"max_absolute_difference": float(delta.max()), "mean_absolute_difference": float(delta.mean()),
        "exact_equal": bool(np.array_equal(candidate, saved)),
        "allclose": bool(np.allclose(candidate, saved, atol=atol, rtol=rtol)), "atol": atol, "rtol": rtol,
        "pixels_different_gt030": int(((candidate > .30) != (saved > .30)).sum()),
        "pixels_different_gt007": int(((candidate > .07) != (saved > .07)).sum())}


def frozen_postprocess(torch, output, keys, native_hw):
    F = torch.nn.functional
    h, w = native_hw
    low_size, up_size = ((h+3)//4, (w+3)//4), (((h+15)//16)*16, ((w+15)//16)*16)
    low = torch.sum(torch.stack([F.interpolate(output[None], low_size, mode="bilinear", align_corners=False)[0]]), 0)
    high = torch.sum(torch.stack([F.interpolate(output[:, None], up_size, mode="bilinear", align_corners=False)]), 0)
    high = high[:, 0, :h, :w]
    indices = torch.as_tensor(keys, dtype=torch.int64)
    low, high = low[indices], high[indices]
    low /= F.adaptive_max_pool2d(low, (1, 1)) + 1e-5
    high /= F.adaptive_max_pool2d(high, (1, 1)) + 1e-5
    return low.detach().numpy(), high.detach().numpy()
