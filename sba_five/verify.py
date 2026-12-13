"""CPU preflight of pretrained feature loading; contains no CUDA allocation."""
import argparse
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch
from backbones import CHANNELS, FeatureAdapter
from prepare import ASSETS, MODELS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--allow-random", action="store_true", help="Developer shape check, not a training mode")
    args = p.parse_args()
    torch.set_num_threads(4)
    result = {}
    for name in args.models:
        path = ASSETS/"weights"/(name+".pth")
        adapter = FeatureAdapter(name, None if args.allow_random else path)
        adapter.eval()
        with torch.no_grad():
            image = torch.randn(1, 3, 352, 352)
            feature = adapter(image)
            expected = [(1,c,s,s) for c,s in zip((64,128,256,512,512),(352,176,88,44,22))]
            assert [tuple(f.shape) for f in feature] == expected
            assert all(torch.isfinite(f).all() for f in feature)
        report = {"features": [list(f.shape) for f in feature],
                  "weights": adapter.load_report, "state": "passed",
                  "parameters": sum(v.numel() for v in adapter.parameters())}
        result[name] = report
        print(name, json.dumps(report), flush=True)
        del adapter, image, feature
    (Path(__file__).parent/"cpu_preflight.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
