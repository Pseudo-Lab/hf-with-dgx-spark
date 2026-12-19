"""Optional W4 and INT8 weights for bandwidth-heavy GEMVs. Logits stay BF16 before casting."""

from functools import cache

import torch
import triton
import triton.language as tl

from . import hyper, lanes, lossless, symmetric
from .checks import _same, supported
from .kernels import _args, _halves, _matrix, _serial_fma, _up_lanes, unpack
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
        a = _up_lanes(weight.to(tl.float32), R)
        b = _up_lanes(tl.broadcast_to(vector[None, :].to(tl.float32), (R, 128)), R)
        lanes = _serial_fma(a, b, lanes)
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
    if w.bits == 11:
        return w.linear(x)
    if getattr(w, "lane_words", False):
        return lanes.gemv(x, w)
    n, m, k = w.shape
    if w.bits == 8 and not getattr(w, "fragment_words", False):
        return torch.nn.functional.linear(x, unpack(w).view(n * m, k))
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
def qualify_dense(device, m, k, exact=False, lane_words=False, *, int8=False):
    if not supported(device):
        raise RuntimeError("Use the pinned GB10 build for packed linear layers")
    gen = torch.Generator(device=device).manual_seed(429)
    shape = tiled(m, k)
    dense = torch.randn(shape, device=device, dtype=torch.bfloat16, generator=gen)
    if exact:
        w = lossless.encode(dense)
        ref = dense
    elif int8:
        w = symmetric.pack(dense)
        ref = w.reference()
    else:
        w = pack(dense, 4, group=GROUP, iterations=0, steps=0, starts=1)
        ref = w.reference()
    del dense
    if lane_words:
        if int8 and (m, k) in HYPER:
            symmetric.transform(w, fragments=True)
        else:
            lanes.transform(w)
    _same(unpack(w), ref)
    for _ in range(3):
        x = torch.randn(1, 1, k, device=device, dtype=torch.bfloat16, generator=gen)
        _same(gemv(x, w), torch.nn.functional.linear(x, ref.view(m, k)))
    if lane_words and int8 and shape[1] == 2048 and k in (2048, 4096):
        for d in range(2, 9):
            x = torch.randn(d, 1, k, device=device, dtype=torch.bfloat16, generator=gen)
            target = torch.cat(
                [torch.nn.functional.linear(t, ref.view(m, k)) for t in x.split(1)]
            )
            _same(gemv(x, w), target)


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
            getattr(w, "fragment_words", False),
            tuple(id(t) for t in getattr(w, "tiles", w)._buffers.values()),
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
        matrix = getattr(self, "_gb10_prompt_weight", None)
        if matrix is None:
            matrix = unpack(w).view(self.out_features, self.in_features)
        return torch.nn.functional.linear(x, matrix)


# Keep the projection set fixed when comparing bit assignments.
INT8_MODES = ("hybrid", "int8", "recurrent", "mixer")


def use_int8(mode, key):
    if mode == "int8":
        return True
    if mode == "hybrid":
        return key != "lm_head"
    if mode == "recurrent":
        return key in ("in_proj_qkv", "in_proj_z", "out_proj")
    return mode == "mixer" and key.startswith("input_mix_")


def targets(model, mode):
    if mode in INT8_MODES:
        mode = "extended"
    if mode not in (None, "head", "delta", "all", "extended"):
        raise ValueError("Unsupported dense projection layout")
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


def prepare(model, mode, device, *, empty=False, exact=False, rust_pack=False):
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
        int8 = use_int8(mode, name)
        if int8 and exact:
            raise ValueError("INT8 cannot be used for lossless encoding")
        qualify_dense(device, m, k, exact, int8=int8)
        if int8:
            w = (
                symmetric.Symmetric(shape, "meta")
                if empty
                else symmetric.pack(layer.weight.view(shape))
            )
        elif exact:
            w = lossless.encode(layer.weight.view(shape), rust_pack=rust_pack)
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
        if (m, k) in HYPER or getattr(w, "lane_words", False) or w.bits == 11:
            continue
        if module._signature() != module._storage or not supported(w.low.device):
            raise ValueError("Use the original GB10 layout before capture")
        qualify_dense(w.low.device, m, k, w.bits == 12, True, int8=w.bits == 8)
        selected.append(module)
    for module in selected:
        lanes.transform(module.packed)
        module._storage = module._signature()
    return model


@torch.inference_mode(False)
@torch.no_grad()
def prepare_(
    model,
    *,
    rust_experts=False,
    rust_paired_experts=False,
    rust_vector_experts=False,
    rust_h16=None,
    rust_w3=False,
    rust_cyclic=False,
    h16_table=False,
    h16_shared=False,
    rust_qkv=False,
    rust_attn_proj=False,
    rust_vector_attn=False,
):
    """Interleave an extended, already-packed checkpoint before graph capture.

    Packed W3 H16 uses the dedicated SM121 projection. Other parity
    formats must use interleave_ and a classic decoder. Set rust_w3 for
    bare cyclic W3 matrices, including the bare part of a mixed H16 model.
    Set rust_cyclic for uncorrected mixtures of cyclic W2/W3.
    """
    from . import fragments, loss_frag
    from .model import interleave_experts_

    if model.training:
        raise ValueError("Use a packed checkpoint in eval mode")
    coded = any(hasattr(w, "scheme") for w in model.modules())
    if rust_h16 is None:
        rust_h16 = coded
    if type(rust_h16) is not bool or rust_h16 != coded:
        raise ValueError("Streamed W3 H16 experts require rust_h16=True")
    selected = []
    for owner, attr in targets(model, "extended"):
        op = getattr(owner, attr)
        if type(op) is not PackedLinear or op._signature() != op._storage:
            raise ValueError(
                "Expected the original extended set of 273 packed projections"
            )
        w = op.packed
        if not supported(w.low.device) or w.bits not in (4, 8, 12):
            raise ValueError(
                "Expected the pinned GB10 and W4g32, W8g128 or lossless dense weights"
            )
        if (op.out_features, op.in_features) in HYPER:
            selected.append(op)
    if len(selected) != 162:
        raise ValueError("Expected 81 pairs of hyper-connection projections")
    if any(type(v) is not bool for v in (rust_qkv, rust_attn_proj, rust_vector_attn)):
        raise ValueError("Use boolean Rust projection selections")
    rust_attn_proj = rust_attn_proj or rust_vector_attn
    if rust_qkv or rust_attn_proj:
        from . import qkv

        qkv_ops, binding = qkv.select(
            model, projections=rust_attn_proj, vectorized=rust_vector_attn
        )
        if rust_attn_proj:
            extras = qkv.select_extra(model, qkv_ops[0].packed.low.device)
    interleave_experts_(
        model,
        rust_experts=rust_experts,
        rust_paired_experts=rust_paired_experts,
        rust_vector_experts=rust_vector_experts,
        rust_h16=rust_h16,
        rust_w3=rust_w3,
        rust_cyclic=rust_cyclic,
        h16_table=h16_table,
        h16_shared=h16_shared,
    )
    if rust_qkv or rust_attn_proj:
        qkv.convert(qkv_ops, binding, vectorized=rust_vector_attn)
        if rust_attn_proj:
            qkv.convert(extras, binding, qkv.Projection, vectorized=rust_vector_attn)
    interleave_(model)
    for op in selected:
        w = op.packed
        if w.bits == 8:
            qualify_dense(
                w.low.device,
                op.out_features,
                op.in_features,
                lane_words=True,
                int8=True,
            )
            symmetric.transform(w, fragments=True)
        else:
            (loss_frag if w.bits == 12 else fragments).transform(w)
        op._storage = op._signature()
    return model


def retain_prefill(modules, stack):
    """Expand only projections whose prompt path otherwise decodes full matrices.

    The final vocabulary projection uses a single token, so skip it. Expert
    weights are conditional and stay compressed. Scratch tensors belong to one
    decoder, never to the checkpoint or to another user's prompt.
    """
    size = 0
    with torch.inference_mode(False), torch.no_grad():
        for module in modules:
            if type(module) is not PackedLinear or module.out_features == 248320:
                continue
            if hasattr(module, "_gb10_prompt_weight"):
                raise ValueError("A dense prefill buffer already exists")
            matrix = unpack(module.packed).view(module.out_features, module.in_features)
            module.register_buffer("_gb10_prompt_weight", matrix, persistent=False)
            stack.callback(delattr, module, "_gb10_prompt_weight")
            size += matrix.nbytes
    return size
