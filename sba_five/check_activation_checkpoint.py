"""CPU regression for checkpoint outputs, gradients, RNG and BatchNorm statistics."""
import copy
import importlib.util
import json
import os
from pathlib import Path
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE/"reference"))
from activation_checkpoint import checkpoint_call
from network import SBANet


def compare_gradients(reference, actual):
    largest = 0.0
    left = dict(reference.named_parameters())
    right = dict(actual.named_parameters())
    assert left.keys() == right.keys()
    for name, parameter in left.items():
        other = right[name]
        if parameter.grad is None:
            assert other.grad is None, name
        else:
            assert other.grad is not None, name
            torch.testing.assert_close(other.grad, parameter.grad, rtol=2e-4, atol=2e-5)
            largest = max(largest, float((other.grad-parameter.grad).abs().max()))
    return largest


def check_batchnorm_and_rng(momentum):
    original = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8, momentum=momentum),
                             nn.ReLU(), nn.Dropout2d(.2), nn.Conv2d(8, 3, 1))
    recomputed = copy.deepcopy(original)
    for step in range(3):
        original.zero_grad(set_to_none=True)
        recomputed.zero_grad(set_to_none=True)
        image = torch.randn(2, 3, 16, 16)
        torch.manual_seed(100+step)
        expected = original(image)
        expected.square().mean().backward()
        expected_rng = torch.get_rng_state().clone()
        torch.manual_seed(100+step)
        actual = checkpoint_call(recomputed, (recomputed,), image, enabled=True)
        actual.square().mean().backward()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        assert torch.equal(torch.get_rng_state(), expected_rng)
        compare_gradients(original, recomputed)
        for name, value in original.named_buffers():
            torch.testing.assert_close(dict(recomputed.named_buffers())[name], value, rtol=0, atol=0)
        assert int(recomputed[1].num_batches_tracked) == step+1


class TinyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Conv2d(a,b,1,stride=s) for a,b,s in
            [(3,64,1),(64,128,2),(128,256,2),(256,512,2),(512,512,2)]])

    def forward(self, image):
        outputs = []
        for layer in self.layers:
            image = layer(image)
            outputs.append(image)
        return tuple(outputs)


def network_pass(model, image):
    saved_bytes = [0]
    def pack(value):
        saved_bytes[0] += value.numel()*value.element_size()
        return value.detach()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda value: value):
        outputs = model(image)
    loss = sum(value.square().mean() for value in outputs)
    loss.backward()
    return outputs, saved_bytes[0]


def main():
    torch.set_num_threads(2)
    torch.manual_seed(10)
    check_batchnorm_and_rng(.1)
    check_batchnorm_and_rng(None)
    fixture = HERE/"validation/network_before_checkpoint.py"
    spec = importlib.util.spec_from_file_location("sba_decoder_before_checkpoint",fixture)
    legacy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(legacy)
    baseline = legacy.SBANet(TinyBackbone())
    checkpointed = SBANet(TinyBackbone(), memory_checkpointing=True)
    checkpointed.load_state_dict(baseline.state_dict(), strict=True)
    image = torch.randn(2,3,64,64)
    baseline.train(); checkpointed.train()
    forward_rng = torch.get_rng_state().clone()
    expected, original_saved = network_pass(baseline,image)
    expected_rng = torch.get_rng_state().clone()
    torch.set_rng_state(forward_rng)
    actual, checkpoint_saved = network_pass(checkpointed,image)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    output_error = 0.0
    for left,right in zip(expected,actual):
        torch.testing.assert_close(left,right,rtol=0,atol=0)
        output_error = max(output_error,float((left-right).detach().abs().max()))
    gradient_error = compare_gradients(baseline,checkpointed)
    baseline_buffers = dict(baseline.named_buffers())
    for name,value in checkpointed.named_buffers():
        torch.testing.assert_close(value,baseline_buffers[name],rtol=0,atol=0)
    assert checkpoint_saved < original_saved
    baseline.eval(); checkpointed.eval()
    with torch.no_grad():
        for left,right in zip(baseline(image),checkpointed(image)):
            torch.testing.assert_close(left,right,rtol=0,atol=0)
    result = {"state":"passed","device":"cpu","torch":torch.__version__,
        "output_max_abs_error":output_error,"gradient_max_abs_error":gradient_error,
        "batchnorm_buffers_equal":True,"rng_equal":True,"optimizer_updates":0,
        "saved_tensor_bytes_baseline":original_saved,"saved_tensor_bytes_checkpointed":checkpoint_saved,
        "saved_tensor_bytes_are_not_cuda_peak_measurements":True}
    (HERE/"validation/activation_checkpoint_cpu.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result),flush=True)


if __name__ == "__main__":
    main()
