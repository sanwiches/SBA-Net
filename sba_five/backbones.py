"""Four-stage ImageNet encoders adapted to the existing five-stage SBA decoder."""
import ast
import hashlib
import pickle
import sys
from pathlib import Path
import types

import torch
from torch import nn
from torch.nn import functional as F
from prepare import ASSETS, source_text


CHANNELS = {
    "smt_tiny": (64, 128, 256, 512),
    "pvtv2_b2": (64, 128, 320, 512),
    "pkinet_s": (64, 128, 256, 512),
    "transnext_micro": (48, 96, 192, 384),
    "p2t_base": (64, 128, 320, 512),
}


class ConfigValue(dict):
    """Data-only representation of metadata in the author's SMT checkpoint."""


class CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        from torch._weights_only_unpickler import _get_allowed_globals
        allowed = _get_allowed_globals()
        allowed["yacs.config.CfgNode"] = ConfigValue
        allowed["__builtin__.set"] = set
        allowed["builtins.set"] = set
        key = module + "." + name
        if key not in allowed:
            raise pickle.UnpicklingError("Unsupported checkpoint object: " + key)
        return allowed[key]


def restricted_load(stream, **kwargs):
    return CheckpointUnpickler(stream, **kwargs).load()


def upstream_module(name, text):
    module = types.ModuleType("sba_five_upstream_" + name)
    sys.modules[module.__name__] = module
    module.__file__ = str(ASSETS / "source" / (name + ".py"))
    exec(compile(text, module.__file__, "exec"), module.__dict__)
    return module


def construct(name, size=352):
    if name == "pvtv2_b2":
        import timm
        return timm.create_model("pvt_v2_b2", pretrained=False, drop_path_rate=0.1)
    if name == "smt_tiny":
        # Only training-time visualization imports are removed.
        tree = ast.parse(source_text("smt.py"))
        keep = []
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module in (
                "torchvision", "timm.data.constants", "timm.data", "timm.data.transforms", "ptflops", "thop"
            ):
                continue
            if isinstance(node, ast.If) and any(isinstance(n, ast.Name) and n.id == "__name__" for n in ast.walk(node.test)):
                continue
            keep.append(node)
        # ast.unparse is intentionally avoided on the server (Python 3.8).
        tree.body = keep
        module = types.ModuleType("sba_five_upstream_smt")
        sys.modules[module.__name__] = module
        exec(compile(tree, str(ASSETS/"source/smt.py"), "exec"), module.__dict__)
        return module.smt_t(drop_path_rate=0.1)
    if name == "p2t_base":
        return upstream_module("p2t", source_text("p2t.py")).p2t_base(img_size=size, drop_path_rate=0.1)
    if name == "transnext_micro":
        source = source_text("transnext.py")
        start = source.index("if is_installed('swattention'):")
        end = source.index("\n\nclass DWConv", start)
        attention = upstream_module("attention_native", source_text("attention_native.py"))
        source = source[:start] + "\n" + source[end:]
        # Relative-position tensors are registered buffers and follow model.to(device).
        source = source.replace("device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')",
                                "device = torch.device('cpu')")
        module = types.ModuleType("sba_five_upstream_transnext")
        sys.modules[module.__name__] = module
        module.AggregatedAttention = attention.AggregatedAttention
        exec(compile(source, str(ASSETS/"source/transnext.py"), "exec"), module.__dict__)
        # Position grids are generated for 352 while continuous bias retains the 224 pretraining scale.
        return module.transnext_micro(img_size=size, pretrain_size=224, drop_path_rate=0.1)
    if name == "pkinet_s":
        source = source_text("pkinet.py")
        source = "\n".join(line for line in source.splitlines()
                           if not line.startswith(("from mmrotate", "@ROTATED_BACKBONES")))
        utility = upstream_module("pki_utils", source_text("pki_utils.py"))
        module = types.ModuleType("sba_five_upstream_pkinet")
        sys.modules[module.__name__] = module
        for key in ("autopad", "make_divisible", "BHWC2BCHW", "BCHW2BHWC"):
            setattr(module, key, getattr(utility, key))
        exec(compile(source, str(ASSETS/"source/pkinet.py"), "exec"), module.__dict__)
        return module.PKINet(arch="S", out_indices=(1, 2, 3, 4), drop_path_rate=0.1)
    raise ValueError(name)


def load_imagenet(model, path):
    """Require every feature parameter and buffer, excluding only classification head."""
    # SMT's official file includes a YACS config alongside tensor weights.
    # Decode that metadata into a data-only dictionary with an explicit global allowlist.
    restricted = types.SimpleNamespace(__name__="sba_restricted_checkpoint",
                                      Unpickler=CheckpointUnpickler, load=restricted_load)
    state = torch.load(str(path), map_location="cpu", weights_only=False, pickle_module=restricted)
    while isinstance(state, dict):
        nested = next((state[k] for k in ("state_dict", "model", "net") if k in state and isinstance(state[k], dict)), None)
        if nested is None:
            break
        state = nested
    if not isinstance(state, dict):
        raise ValueError("Checkpoint has no state dictionary")
    expected = model.state_dict()
    loaded, rejected = {}, []
    for name, value in state.items():
        key = name
        for prefix in ("module.", "backbone.", "encoder."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        if key in expected and torch.is_tensor(value) and value.shape == expected[key].shape:
            loaded[key] = value
        else:
            rejected.append(key)
    missing = [n for n in expected if n not in loaded and not n.startswith("head.")]
    if missing:
        raise RuntimeError("Incomplete ImageNet feature weights. First missing keys: " + repr(missing[:20]))
    model.load_state_dict(loaded, strict=False)
    return {"path": str(path), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "loaded_keys": len(loaded), "expected_keys": len(expected), "unused_keys": rejected,
            "feature_parameters_coverage": 1.0}


def stages(model, name, image):
    if name == "pkinet_s":
        return model(image)
    if name == "pvtv2_b2":
        x = model.patch_embed(image)
        outputs = []
        for stage in model.stages:
            x = stage(x)
            outputs.append(x)
        return outputs
    if name == "p2t_base":
        return model.forward_features_for_fpn(image)
    outputs, x = [], image
    batch = image.shape[0]
    for i in range(1, 5):
        x, height, width = getattr(model, "patch_embed" + str(i))(x)
        for block in getattr(model, "block" + str(i)):
            if name == "transnext_micro":
                x = block(x, height, width, getattr(model, "relative_pos_index" + str(i)),
                          getattr(model, "relative_coords_table" + str(i)))
            else:
                x = block(x, height, width)
        x = getattr(model, "norm" + str(i))(x)
        x = x.reshape(batch, height, width, -1).permute(0, 3, 1, 2).contiguous()
        outputs.append(x)
    return outputs


def conv(in_channels, out_channels, kernel):
    return nn.Sequential(nn.Conv2d(in_channels, out_channels, kernel, padding=kernel//2, bias=False),
                         nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True))


class FeatureAdapter(nn.Module):
    def __init__(self, name, pretrained=None, seed=10):
        super().__init__()
        self.name = name
        self.encoder = construct(name)
        self.load_report = load_imagenet(self.encoder, pretrained) if pretrained else None
        # Classification parameters are outside the segmentation computation graph.
        if hasattr(self.encoder, "head"):
            self.encoder.head = nn.Identity()
        # A separate RNG stream gives every candidate identical shared stem/projection
        # initialization where shapes match, independent of encoder parameter count.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.spatial = nn.Sequential(conv(3, 64, 3), conv(64, 128, 3))
            # The half-resolution stem must match the established SpatialPath.
            self.spatial[1][0].stride = (2, 2)
        projections = []
        for index, (c, n) in enumerate(zip(CHANNELS[name], (256, 512, 512, 512))):
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(seed + 100 + index)
                projections.append(conv(c, n, 1))
        self.projections = nn.ModuleList(projections)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 200)
            self.fuse = conv(512, 512, 3)

    def forward(self, image):
        x0 = self.spatial[0](image)
        x1 = self.spatial[1](x0)
        feature = stages(self.encoder, self.name, image)
        expected_sizes = (88, 44, 22, 11)
        for f, c, size in zip(feature, CHANNELS[self.name], expected_sizes):
            if tuple(f.shape[1:]) != (c, size, size):
                raise ValueError("Unexpected {} feature shape {}".format(self.name, tuple(f.shape)))
        x2, x3, detail, context = [project(f) for project, f in zip(self.projections, feature)]
        x4 = self.fuse(detail + F.interpolate(context, size=detail.shape[-2:], mode="bilinear", align_corners=False))
        return x0, x1, x2, x3, x4
