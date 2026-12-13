"""Exact frozen baseline loss block plus isolated auxiliary BCE on saliency logits."""
import ast
import hashlib
import math
from pathlib import Path
import torch
import torch.nn.functional as F


def baseline_loss_function(source_path, expected_sha256):
    data = Path(source_path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("Original trainer hash changed")
    tree = ast.parse(data.decode("utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Trainer")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "__train")
    loop = next(n for n in method.body if isinstance(n, ast.For))
    body, active, found_forward, finished = [], False, False, False
    for statement in loop.body:
        names = [t.id for t in statement.targets if isinstance(t, ast.Name)] if isinstance(statement, ast.Assign) else []
        if "img_size" in names:
            active = True
        if not active:
            continue
        is_forward = (isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Call)
                      and isinstance(statement.value.func, ast.Attribute)
                      and isinstance(statement.value.func.value, ast.Name)
                      and statement.value.func.value.id == "self" and statement.value.func.attr == "model")
        if is_forward:
            found_forward = True
            continue
        body.append(statement)
        if "loss" in names:
            finished = True
            break
    if not (active and found_forward and finished):
        raise ValueError("Frozen original loss block was not identified")
    names = ["edge_loss", "loss_ref", "loss_ref_lsc", "smoothLoss_sal_ref", "loss_ground", "loss_boundary", "valid_pixel_count", "ratio", "loss"]
    body.append(ast.Return(value=ast.Dict(keys=[ast.Constant(value=k) for k in names], values=[ast.Name(id=k, ctx=ast.Load()) for k in names])))
    fn = ast.FunctionDef(name="frozen_baseline_parts", args=ast.arguments(posonlyargs=[],
        args=[ast.arg(arg=k) for k in ("self", "images", "masks", "gts", "edges", "grays", "boundary_map", "sal_map")],
        kwonlyargs=[], kw_defaults=[], defaults=[]), body=body, decorator_list=[])
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    namespace = {"torch": torch, "F": F}
    exec(compile(module, str(source_path) + ":frozen_loss_block", "exec"), namespace)
    return namespace["frozen_baseline_parts"]


def masked_bce(logits, target, valid):
    if logits.shape != target.shape or logits.shape != valid.shape:
        raise ValueError("Auxiliary logits/target/mask shapes differ")
    if not torch.all((valid == 0) | (valid == 1)):
        raise ValueError("Auxiliary valid mask is not binary")
    if not torch.all((target[valid.bool()] == 0) | (target[valid.bool()] == 1)):
        raise ValueError("Observed auxiliary targets are not binary")
    safe = torch.where(valid.bool(), target, torch.zeros_like(target))
    per_pixel = F.binary_cross_entropy_with_logits(logits, safe, reduction="none")
    return (per_pixel * valid).sum() / valid.sum().clamp_min(1)


def auxiliary_loss(logits, targets, masks, weights=(0.10, 0.15, 0.25)):
    if len(weights) != 3 or any(not math.isfinite(v) or v < 0 for v in weights):
        raise ValueError("Three finite nonnegative auxiliary weights are required")
    shape = (logits.shape[0], 3, *logits.shape[-2:])
    if tuple(targets.shape) != shape or tuple(masks.shape) != shape:
        raise ValueError("Expected Bx3xHxW auxiliary arrays")
    terms = [masked_bce(logits, targets[:, j:j+1], masks[:, j:j+1]) for j in range(3)]
    return sum(w * term for w, term in zip(weights, terms)), terms
