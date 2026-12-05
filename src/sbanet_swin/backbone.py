"""Swin-Tiny plus a full-resolution VGG16-BN stem, for the audited SBA interfaces."""

from pathlib import Path
from typing import Optional

import torch
from torch import nn
import torch.nn.functional as F


TIMM_VERSION = "0.9.16"
SWIN_NAME = "swin_tiny_patch4_window7_224.ms_in1k"
VGG_STEM_URL = "https://download.pytorch.org/models/vgg16_bn-6c64b313.pth"
NATIVE_CHANNELS = (96, 192, 384, 768)
OUTPUT_CHANNELS = (64, 128, 256, 512, 512)


def _load_cpu_checkpoint(filename):
    # weights_only is unavailable in the baseline's torch 1.9 environment.
    return torch.load(str(filename), map_location="cpu")


def _make_stem():
    # Exactly VGG16-BN features[0:6], with the original layer numbering.
    return nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, 3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
    )


class SwinTinyFeatureAdapter(nn.Module):
    """Return F1..F5 at strides 1,2,4,8,16 for a fixed 352x352 RGB input.

    F1 is a shallow CNN feature. F2..F5 are projected Swin stages resized
    by two; resizing does not recreate native high-resolution information.
    The existing dataset normalization is intentionally left to the loader.
    """

    def __init__(
        self,
        pretrained=True,
        swin_checkpoint: Optional[str] = None,
        stem_checkpoint: Optional[str] = None,
        cache_dir: Optional[str] = None,
        image_size=352,
        drop_path_rate=0.1,
    ):
        super().__init__()
        if image_size != 352:
            raise ValueError("This experiment fixes image_size=352 to preserve the audited DAS interfaces")
        if not pretrained and (swin_checkpoint or stem_checkpoint):
            raise ValueError("Checkpoint paths require pretrained=True")
        for filename in (swin_checkpoint, stem_checkpoint):
            if filename and not Path(filename).is_file():
                raise FileNotFoundError(filename)

        import timm

        if timm.__version__ != TIMM_VERSION:
            raise RuntimeError("Use timm=={}; found {}".format(TIMM_VERSION, timm.__version__))
        self.image_size = image_size
        self.stem = _make_stem()
        for module in self.stem.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                nn.init.zeros_(module.bias)

        self.initialization = {
            "pretrained": bool(pretrained),
            "swin_model": SWIN_NAME,
            "timm": timm.__version__,
            "image_size": image_size,
            "drop_path_rate": drop_path_rate,
            "input_normalization": "unchanged S-EOR dataset mean/std",
        }
        options = {"img_size": image_size, "drop_path_rate": drop_path_rate}
        if pretrained and swin_checkpoint:
            options["pretrained_cfg_overlay"] = {"file": str(Path(swin_checkpoint).resolve())}
        # timm loads the complete classifier checkpoint strictly, applying its
        # official key conversion and rebuilding resolution-specific masks.
        native = timm.create_model(SWIN_NAME, pretrained=pretrained, **options)
        self.patch_embed = native.patch_embed
        self.stages = native.layers
        if len(self.stages) != 4 or native.output_fmt != "NHWC":
            raise RuntimeError("Unexpected Swin implementation or stage layout")
        self.initialization["swin_source"] = (
            str(Path(swin_checkpoint).resolve()) if swin_checkpoint else
            (SWIN_NAME if pretrained else "random")
        )
        # Do not retain the classification norm, pooling or classifier head.
        del native

        self.projections = nn.ModuleList(
            nn.Conv2d(a, b, 1, bias=False)
            for a, b in zip(NATIVE_CHANNELS, OUTPUT_CHANNELS[1:])
        )
        for projection in self.projections:
            nn.init.kaiming_normal_(projection.weight, mode="fan_in", nonlinearity="linear")

        if pretrained:
            if stem_checkpoint:
                weights = _load_cpu_checkpoint(stem_checkpoint)
                stem_source = str(Path(stem_checkpoint).resolve())
            else:
                weights = torch.hub.load_state_dict_from_url(
                    VGG_STEM_URL, model_dir=cache_dir, map_location="cpu", check_hash=True
                )
                stem_source = VGG_STEM_URL
            if "state_dict" in weights:
                weights = weights["state_dict"]
            selected = {}
            for key, value in self.stem.state_dict().items():
                source_key = "features." + key
                if source_key not in weights:
                    if key.endswith("num_batches_tracked"):
                        continue  # Legacy ImageNet BN weights can omit this buffer.
                    raise RuntimeError("VGG ImageNet stem checkpoint is missing " + source_key)
                if weights[source_key].shape != value.shape:
                    raise RuntimeError("VGG stem shape mismatch: " + source_key)
                selected[key] = weights[source_key]
            self.stem.load_state_dict(selected, strict=True)
            self.initialization.update(stem_source=stem_source, stem_loaded_keys=sorted(selected))
            del weights
        else:
            self.initialization["stem_source"] = "random"

    def forward(self, x):
        if x.ndim != 4 or x.shape[1] != 3 or tuple(x.shape[2:]) != (352, 352):
            raise ValueError("Expected Bx3x352x352 RGB tensor; received {}".format(tuple(x.shape)))
        features = [self.stem(x)]
        tokens = self.patch_embed(x)
        for index, (stage, projection) in enumerate(zip(self.stages, self.projections)):
            tokens = stage(tokens)
            expected_size = 352 // (4 * (2 ** index))
            if tuple(tokens.shape[1:]) != (expected_size, expected_size, NATIVE_CHANNELS[index]):
                raise RuntimeError("Unexpected native Swin stage {} shape: {}".format(index, tuple(tokens.shape)))
            feature = projection(tokens.permute(0, 3, 1, 2).contiguous())
            target = 352 // (2 ** (index + 1))
            features.append(F.interpolate(feature, size=(target, target), mode="bilinear", align_corners=True))
        return tuple(features)
