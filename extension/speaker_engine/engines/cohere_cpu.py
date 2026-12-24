"""Make the full Cohere model practical on a processor.

Two independent changes, neither of which touches the GPU path:

- `VectorDepthwise`: without oneDNN (Apple processors) PyTorch runs a depthwise
  convolution one channel at a time, 1280 calls in each of 48 layers. That cost
  about 2 s per request whatever its length. The same sum over the kernel, taken
  across all channels at once, removes it.
- int8 arithmetic for most linear layers of the encoder and decoder. Whether it
  is faster depends on the processor, so `int8_is_faster` times one layer on the
  actual machine. Memory falls to about half as well.

Not every layer survives int8. The inputs of the encoder's `down_proj` and
`pointwise_conv2` contain spikes hundreds of times above their typical value;
rounding them to 8 bits raised CER on a Japanese episode from 27 % to 49 %.
Those layers stay in float32.
"""

from __future__ import annotations

import time
import warnings

import torch
from torch import nn

SPIKY_INPUTS = ("down_proj", "pointwise_conv2")


class VectorDepthwise(nn.Module):
    """`nn.Conv1d(groups=channels, stride=1)` as one weighted sum per kernel position."""

    def __init__(self, conv: nn.Conv1d):
        super().__init__()
        self.weight = conv.weight
        self.bias = conv.bias
        self.padding = conv.padding[0]

    def forward(self, x):
        length = x.shape[-1] + 2 * self.padding - self.weight.shape[-1] + 1
        x = nn.functional.pad(x, (self.padding, self.padding))
        weight = self.weight[:, 0, :, None]
        out = x[..., :length] * weight[:, 0]
        for k in range(1, weight.shape[1]):
            out.addcmul_(x[..., k : k + length], weight[:, k])
        return out if self.bias is None else out.add_(self.bias[:, None])


class PointwiseLinear(nn.Module):
    """A kernel-1 convolution as a linear layer, which int8 kernels support."""

    def __init__(self, conv: nn.Conv1d):
        super().__init__()
        self.linear = nn.Linear(conv.in_channels, conv.out_channels, conv.bias is not None)
        self.linear.weight = nn.Parameter(conv.weight.squeeze(-1), requires_grad=False)
        if conv.bias is not None:
            self.linear.bias = conv.bias

    def forward(self, x):
        return self.linear(x.transpose(1, 2)).transpose(1, 2)


def int8_engine() -> str | None:
    """The x86 kernels. Apple and other ARM processors are quicker in float32."""
    engines = torch.backends.quantized.supported_engines
    return next((name for name in ("x86", "fbgemm") if name in engines), None)


def quantize_linear(linear: nn.Linear) -> nn.Module:
    from torch.ao.nn.quantized.dynamic import Linear
    from torch.ao.quantization import per_channel_dynamic_qconfig

    linear = linear.float()
    linear.qconfig = per_channel_dynamic_qconfig
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return Linear.from_float(linear)


def int8_is_faster(frames: int = 200, repeats: int = 5) -> bool:
    """Time an encoder-sized layer both ways on this machine (well under a second)."""
    layer = nn.Linear(1280, 3840)
    small = quantize_linear(nn.Linear(1280, 3840))
    x = torch.randn(1, frames, 1280)

    def best(module):
        times = []
        for _ in range(repeats):
            start = time.perf_counter()
            module(x)
            times.append(time.perf_counter() - start)
        return min(times)

    with torch.inference_mode():
        return best(small) < best(layer)


def use_int8() -> bool:
    engine = int8_engine()
    if engine is None:
        return False
    try:
        torch.backends.quantized.engine = engine
        return int8_is_faster()
    except RuntimeError:
        # An unsupported processor. Float32 works everywhere.
        return False


def replace(root: nn.Module, kind: type, build, keep: tuple[str, ...] = ()) -> None:
    # Keep references to parents only: holding the children would keep every old weight alive.
    parents = [m for m in root.modules() if any(type(c) is kind for c in m.children())]
    for parent in parents:
        for name, child in list(parent.named_children()):
            if type(child) is kind and name not in keep:
                new = build(child)
                if new is not None:
                    setattr(parent, name, new)
            del child


def optimize(model: nn.Module, int8: bool) -> nn.Module:
    """Convert a model loaded in its native bfloat16, one layer at a time.

    Going through float32 for the whole model would need 8.6 GB for a moment.
    """
    encoder, decoder = model.model.encoder.layers, model.model.decoder.layers
    if int8:
        replace(
            encoder,
            nn.Conv1d,
            lambda c: PointwiseLinear(c) if c.kernel_size == (1,) and c.groups == 1 else None,
            keep=SPIKY_INPUTS,
        )
        replace(encoder, nn.Linear, quantize_linear, keep=SPIKY_INPUTS)
        replace(decoder, nn.Linear, quantize_linear)
    model.float()
    if not torch.backends.mkldnn.is_available():
        replace(
            encoder,
            nn.Conv1d,
            lambda c: VectorDepthwise(c) if c.groups == c.in_channels > 1 else None,
        )
    return model
