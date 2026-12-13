"""CPU integration check for decoder, original loss and gradients on synthetic data."""
import argparse
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/"reference"))
from config.config import cfg
from backbones import FeatureAdapter
from network import SBANet
from model.loss_function.train_loss import LocalSaliencyCoherence, smoothness_loss
from loss_extractor import baseline_loss_function
from runtime import digest
from types import SimpleNamespace


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(10)
    backbone = FeatureAdapter(args.model)
    net = SBANet(backbone)
    net.train()
    image = torch.randn(2, 3, 352, 352)
    mask = torch.zeros(2, 1, 352, 352)
    mask[:, :, 80:85, 90:120] = 1
    mask[:, :, 180:185, 190:220] = 1
    gt = torch.zeros_like(mask)
    gt[:, :, 80:85, 90:120] = 1
    edges = torch.zeros(2, 352, 352)
    edges[:, 150, :] = 100
    gray = torch.rand_like(mask)
    outputs = net(image)
    assert [tuple(v.shape) for v in outputs] == [(2, 1, 352, 352)]*2
    source = HERE/"reference/trainer_loss_reference.py"
    loss_fn = baseline_loss_function(source, digest(source))
    context = SimpleNamespace(loss_fn=torch.nn.BCELoss(),
        smooth_loss=smoothness_loss(size_average=True),
        loss_lsc=LocalSaliencyCoherence(), loss_lsc_radius=5,
        loss_lsc_kernels_desc_defaults=[{"weight": 1, "xy": 6, "rgb": .1}])
    loss = loss_fn(context, image, mask, gt, edges, gray, *outputs)["loss"]
    assert torch.isfinite(loss)
    loss.backward()
    gradients = {}
    for label, module in [("encoder",backbone.encoder),("spatial",backbone.spatial),
                          ("decoder",net.final_sal_seg),("boundary",net.fc_boundary_out)]:
        grads = [v.grad for v in module.parameters() if v.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        gradients[label] = sum(float(g.abs().sum()) for g in grads)
        assert gradients[label] > 0
    result = {"model": args.model, "state": "passed", "device": "cpu", "torch": torch.__version__,
              "weights": "random for integration test", "loss": float(loss.detach()), "gradient_l1": gradients,
              "optimizer_updates": 0, "output_shapes": [list(v.shape) for v in outputs]}
    destination = HERE/"validation"
    destination.mkdir(exist_ok=True)
    (destination/(args.model+".json")).write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
