"""The CPU path must compute the same thing as the original layers."""

import pytest
import torch
from torch import nn

from speaker_engine.engines import cohere_cpu


@pytest.mark.parametrize("length", [5, 38, 350])
def test_vector_depthwise_matches_convolution(length):
    conv = nn.Conv1d(32, 32, 9, padding=4, groups=32)
    x = torch.randn(2, 32, length)
    with torch.inference_mode():
        torch.testing.assert_close(cohere_cpu.VectorDepthwise(conv)(x), conv(x))


def test_pointwise_linear_matches_convolution():
    conv = nn.Conv1d(16, 32, 1)
    x = torch.randn(2, 16, 20)
    with torch.inference_mode():
        torch.testing.assert_close(cohere_cpu.PointwiseLinear(conv)(x), conv(x))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.up_proj = nn.Linear(16, 32)
        self.down_proj = nn.Linear(32, 16)
        self.pointwise_conv1 = nn.Conv1d(16, 16, 1)
        self.depthwise_conv = nn.Conv1d(16, 16, 9, padding=4, groups=16)
        self.pointwise_conv2 = nn.Conv1d(16, 16, 1)

    def forward(self, x):
        x = self.down_proj(torch.relu(self.up_proj(x))).transpose(1, 2)
        return self.pointwise_conv2(self.depthwise_conv(self.pointwise_conv1(x)))


def build():
    model = nn.Module()
    model.model = nn.Module()
    for name in ("encoder", "decoder"):
        part = nn.Module()
        part.layers = nn.ModuleList([Block()])
        setattr(model.model, name, part)
    return model.to(torch.bfloat16)


@pytest.mark.parametrize("int8", [False, True])
def test_optimize_keeps_results_and_spiky_layers(int8):
    engines = [e for e in torch.backends.quantized.supported_engines if e != "none"]
    if int8 and not engines:
        pytest.skip("No int8 kernels")
    if int8:
        # PyTorch refuses to switch back to "none", so this is not undone.
        torch.backends.quantized.engine = engines[-1]
    model = build()
    block = model.model.encoder.layers[0]
    x = torch.randn(1, 40, 16)
    with torch.inference_mode():
        expected = nn.Module.float(build_copy(block))(x)
        cohere_cpu.optimize(model, int8)
        actual = block(x)
    assert (actual - expected).abs().max() < (0.1 if int8 else 1e-5)
    assert type(block.down_proj) is nn.Linear and block.down_proj.weight.dtype == torch.float32
    assert type(block.pointwise_conv2) is nn.Conv1d
    assert (type(block.up_proj) is nn.Linear) is not int8


def build_copy(block):
    import copy

    return copy.deepcopy(block)


def test_unsupported_processor_falls_back_to_float(monkeypatch):
    monkeypatch.setattr(cohere_cpu, "int8_engine", lambda: "missing")
    assert cohere_cpu.use_int8() is False
