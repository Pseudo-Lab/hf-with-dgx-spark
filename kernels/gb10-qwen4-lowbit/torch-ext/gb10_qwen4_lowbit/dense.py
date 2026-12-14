"""Optional W4 weights for bandwidth-heavy GEMVs. Logits stay BF16 before casting."""

from functools import cache

import torch
import triton
import triton.language as tl

from . import hyper, lanes, lossless
from .checks import _same, supported
from .kernels import _args, _halves, _matrix, _serial, unpack
from .packing import Packed, pack

# The per-column normalization is shared only inside these output-row tiles.
# The vocabulary has 97 x 2560 rows. Use 2048 rows for the other projections.
HYPER = ((8192, 256), (256, 8192))
SHAPES = HYPER + ((248320, 2048), (8192, 2048), (4096, 2048), (2048, 4096))
GROUP = 32


@triton.jit
def _gemv(
    X,
    Low,
    High,
    Scale,
    Bias,
    Column,
    Out,
    M: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    G: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0) * R + tl.arange(0, R)
    tile = tl.program_id(1)
    # cuBLAS gemvx on this build accumulates the k % 16 lanes independently.
    lanes = tl.full((R, 16), 0.0, tl.float32)
    for t in range(K // 128):
        weight = _matrix(
            Low, High, Scale, Bias, Column, tile, row, t, True, M, K, B, G, R, 128
        )
        vector = tl.load(X + t * 128 + tl.arange(0, 128))
        product = weight.to(tl.float32) * vector[None, :].to(tl.float32)
        lanes = _serial(tl.permute(tl.reshape(product, (R, 8, 16)), (0, 2, 1)), lanes)
    a = _halves(lanes, R, 8)
    b = _halves(a, R, 4)
    c = _halves(b, R, 2)
    result = tl.reshape(_halves(c, R, 1), (R,))
    tl.store(Out + tile * M + row, result)


def tiled(m, k):
    if (m, k) not in SHAPES:
        raise ValueError("Unsupported Qwen4 dense matrix")
    if (m, k) in HYPER:
        return 1, m, k
    rows = 2560 if m == 248320 else 2048
    return m // rows, rows, k


def gemv(x, w):
    if getattr(w, "lane_words", False):
        return lanes.gemv(x, w)
    n, m, k = w.shape
    if (m, k) in HYPER:
        return hyper.project(x, w)
    y = torch.empty((*x.shape[:-1], m * n), device=x.device, dtype=x.dtype)
    if w.bits == 12:
        r = 2 if n == 97 else 4
        _gemv[(m // r, n)](
            x, *_args(w), y, m, k, r, w.group, 12, num_warps=1, num_stages=1
        )
    else:
        _gemv[(m // 4, n)](x, *_args(w), y, m, k, 4, GROUP, 4, num_warps=1)
    return y


@cache
@torch.inference_mode()
def qualify_dense(device, m, k, exact=False, lane_words=False):
    if not supported(device):
        raise RuntimeError("Use the pinned GB10 build for W4 linear layers")
    gen = torch.Generator(device=device).manual_seed(429)
    shape = tiled(m, k)
    dense = torch.randn(shape, device=device, dtype=torch.bfloat16, generator=gen)
    if exact:
        w = lossless.encode(dense)
        ref = dense
    else:
        w = pack(dense, 4, group=GROUP, iterations=0, steps=0, starts=1)
        ref = w.reference()
    del dense
    if lane_words:
        lanes.transform(w)
    _same(unpack(w), ref)
    for _ in range(3):
        x = torch.randn(1, 1, k, device=device, dtype=torch.bfloat16, generator=gen)
        _same(gemv(x, w), torch.nn.functional.linear(x, ref.view(m, k)))


class PackedLinear(torch.nn.Module):
    def __init__(self, w):
        super().__init__()
        self.packed = w
        n, m, k = w.shape
        self.in_features = k
        self.out_features = n * m
        self._storage = self._signature()
        self.eval()

    def _signature(self):
        w = self.packed
        return (
            w.bits,
            w.group,
            w.shape,
            getattr(w, "lane_words", False),
            tuple(id(t) for t in w._buffers.values()),
        )

    def forward(self, input):
        w = self.packed
        x = input
        if (
            self.training
            or not supported(x.device)
            or x.dtype != torch.bfloat16
            or x.shape[-1] != self.in_features
            or x.device != w.low.device
            or self._storage != self._signature()
        ):
            raise RuntimeError(
                "Unsupported input or settings for a packed linear layer"
            )
        if x.numel() == self.in_features and x.is_contiguous() and not x.is_neg():
            return gemv(x, w)
        # Keep the matrix-matrix dispatch and precise rounding of the original.
        return torch.nn.functional.linear(
            x, unpack(w).view(self.out_features, self.in_features)
        )


def targets(model, mode):
    if mode not in (None, "head", "delta", "all", "extended"):
        raise ValueError("Use dense=None, head, delta, all or extended")
    if mode is None:
        return
    yield model, "lm_head"
    if mode == "head":
        return
    for block in model.model.language_model.layers:
        if block.layer_type == "linear_attention":
            for name in ("in_proj_qkv", "in_proj_z", "out_proj"):
                yield block.linear_attn, name
        elif mode in ("all", "extended"):
            for name in ("q_proj", "o_proj"):
                yield block.self_attn, name
    if mode == "extended":
        text = model.model.language_model
        pairs = [
            path
            for layer in text.layers
            for path in (layer.attn_hyper_connection, layer.mlp_hyper_connection)
        ]
        for path in [*pairs, text.hyper_connection_mixer]:
            yield path, "input_mix_weight_down"
            yield path, "input_mix_weight_up"


def prepare(model, mode, device, *, empty=False, exact=False):
    modules = []
    for parent, name in targets(model, mode):
        layer = getattr(parent, name)
        if (
            type(layer) is not torch.nn.Linear
            or layer.bias is not None
            or layer.training
            or layer.weight.dtype != torch.bfloat16
            or layer._forward_hooks
            or layer._forward_pre_hooks
            or "forward" in vars(layer)
        ):
            raise ValueError("Expected a standard Qwen4 layer before installing hooks")
        m, k = layer.weight.shape
        shape = tiled(m, k)
        qualify_dense(device, m, k, exact)
        if exact:
            w = lossless.encode(layer.weight.view(shape))
        elif empty:
            w = Packed(shape, 4, GROUP, "meta")
        else:
            w = pack(layer.weight.view(shape), 4, group=GROUP)
        modules.append((parent, name, PackedLinear(w)))
    return modules


def install(model, mode, modules):
    for parent, name, layer in modules:
        setattr(parent, name, layer)
    model._gb10_dense = mode


@torch.inference_mode(False)
@torch.no_grad()
def interleave_(model):
    """Reorder dense codes once after loading. Save any portable cache first."""
    if model.training:
        raise ValueError("Use an eval model before graph capture")
    selected = []
    for module in model.modules():
        if type(module) is not PackedLinear:
            continue
        m, k = module.out_features, module.in_features
        w = module.packed
        if (m, k) in HYPER or getattr(w, "lane_words", False):
            continue
        if module._signature() != module._storage or not supported(w.low.device):
            raise ValueError("Use the original GB10 layout before capture")
        qualify_dense(w.low.device, m, k, w.bits == 12, True)
        selected.append(module)
    for module in selected:
        lanes.transform(module.packed)
        module._storage = module._signature()
    return model
