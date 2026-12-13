"""Check that the Adam memory probe uses buffers without updating parameters."""
import os
import json
from pathlib import Path
from types import SimpleNamespace

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch
from runtime import probe_adam_memory


class ToyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(3, 2)
        self.norm = torch.nn.BatchNorm1d(2)
        self.unused = torch.nn.Parameter(torch.ones(1))

    def forward(self, image):
        value = self.norm(self.linear(image))
        return value[:, :1], value[:, 1:]


def loss_parts(context, *values):
    left, right = values[-2:]
    return {"loss": left.square().mean() + right.square().mean()}


def main():
    torch.manual_seed(10)
    model = ToyModel()
    optimizer = torch.optim.Adam(model.parameters())
    def forbidden(*args, **kwargs):
        raise AssertionError("The memory probe must not update the optimizer")
    optimizer.step = forbidden
    before = {name: value.detach().clone() for name, value in model.state_dict().items()}
    batch = [torch.randn(4, 3)] + [torch.zeros(4, 1) for _ in range(4)]
    outputs = model(batch[0])
    loss_parts(None, *batch, *outputs)["loss"].backward()
    active = [p for p in model.parameters() if p.grad is not None]
    probe = probe_adam_memory(torch, model, batch, None, loss_parts, optimizer)
    assert len(probe["state_buffers"]) == 2*len(active)
    assert len(probe["workspace_buffers"]) == len(active)
    assert all(torch.count_nonzero(t).item() == 0 for t in probe["state_buffers"])
    assert not optimizer.state
    for name, parameter in model.named_parameters():
        assert torch.equal(parameter.detach(), before[name])
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in active)
    assert model.unused.grad is None
    model.load_state_dict(before)
    assert all(torch.equal(value, before[name]) for name, value in model.state_dict().items())
    record = {"state": "passed", "device": "cpu", "torch": torch.__version__,
              "optimizer_updates": 0, "adam_state_buffers": len(probe["state_buffers"]),
              "step_workspace_buffers": len(probe["workspace_buffers"]),
              "parameters_unchanged": True, "all_model_state_restored": True}
    target = Path(__file__).parent/"validation/adam_memory_probe_cpu.json"
    target.write_text(json.dumps(record,indent=2),encoding="utf8")
    print(json.dumps(record))


if __name__ == "__main__":
    main()
