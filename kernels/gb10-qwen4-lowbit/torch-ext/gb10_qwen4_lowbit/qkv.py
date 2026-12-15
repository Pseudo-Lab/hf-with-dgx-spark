"""One lossless layout for the thirty linear-attention QKV projections.

Preserve the single-position GEMV's sixteen accumulation lanes. A warp
reads two 1024-column segments with the existing exponent decoder. The
permutation below is applied once, before packing, never per token.
"""

from functools import cache

import torch

from . import exponent

M, K = 8192, 2048
WARPS = {1: 4, 2: 4, 4: 4, 6: 2, 8: 4, 10: 4, 12: 4, 14: 4, 16: 4}
VECTOR = (
    10,
    12,
    14,
    16,
)
NAMES = tuple(f"qkv_d{d}" for d in WARPS)

# A pair of rows owns two K=1024 segments. Split columns into the
# decoder's eight groups, four weight pairs, two sides, and 16 lanes.
_AXES = (2, 2, 8, 2, 2, 2, 4, 4)
_ORDER = (0, 2, 5, 1, 7, 3, 4, 8, 6)
_INVERSE = tuple(_ORDER.index(i) for i in range(len(_ORDER)))


def _shuffle(raw):
    permuted = raw.view(-1, *_AXES).permute(_ORDER).contiguous()
    return permuted.view(-1, 16, 16, 128).transpose(1, 2).contiguous()


def _undo(raw):
    shape = tuple(_AXES[i - 1] for i in _ORDER[1:])
    flat = raw.view(-1, 16, 16, 128).transpose(1, 2).contiguous()
    return flat.view(-1, *shape).permute(_INVERSE).contiguous().view(-1, K)


class QKV(torch.nn.Module):
    bits = 11
    group = 64
    shape = (4, 2048, K)

    def __init__(self, raw, binding):
        super().__init__()
        if not (
            raw.shape == self.shape
            and raw.dtype == torch.bfloat16
            and raw.is_cuda
            and raw.is_contiguous()
            and not raw.is_neg()
            and raw.device.index == torch.cuda.current_device()
        ):
            raise ValueError("Expected a contiguous BF16 QKV matrix on GB10")
        self.tiles = exponent.Exponents(_shuffle(raw).view(-1, 1024, K), binding)
        self.eval()
        if not torch.equal(self.restore().view(torch.int16), raw.view(torch.int16)):
            raise RuntimeError("QKV conversion changed raw BF16 bits")

    @property
    def low(self):
        return self.tiles.low

    @property
    def nbytes(self):
        return self.tiles.nbytes

    def restore(self):
        return _undo(self.tiles.restore()).view(self.shape)

    def _project(self, x):
        from .pairs import _pack_words

        n = x.size(0)
        width = next(d for d in WARPS if n <= d)
        threads = 32 * WARPS[width]
        packed = (
            x if n == 1 else _pack_words(x, n, K, width, 8 if width in VECTOR else 2)
        )
        out = x.new_empty((width, M))
        tile = self.tiles
        _, functions, launch = tile.binding
        launch(
            functions[f"qkv_d{width}"],
            M * 16 // threads,
            threads,
            packed,
            tile.low,
            tile.high,
            tile.literals,
            out,
        )
        return out[:n]

    def linear(self, x):
        if not (
            x.is_contiguous()
            and not x.is_neg()
            and x.device == self.low.device
            and x.device.index == torch.cuda.current_device()
            and x.dtype == torch.bfloat16
            and x.ndim >= 1
            and x.size(-1) == K
            and K <= x.numel() <= 16 * K
        ):
            raise ValueError("Expected 1 to 16 BF16 QKV rows on the weight device")
        out = self._project(x.view(-1, K))
        return out.view(*x.shape[:-1], M)


@cache
@torch.inference_mode()
def _check(context, device):
    from . import front

    binding = (*front._functions(context, device.index), front._launch)
    rng = torch.Generator(device=device).manual_seed(4567)
    raw = (
        torch.randn(QKV.shape, device=device, dtype=torch.bfloat16, generator=rng)
        * 0.03125
    )
    raw[:, 0].zero_()
    raw[0, 2, 17::128] *= 2**18
    obj = QKV(raw, binding)
    x = torch.randn(16, K, device=device, dtype=raw.dtype, generator=rng)
    expected = torch.cat(
        [torch.nn.functional.linear(v, raw.view(M, K)) for v in x.split(1)]
    )
    for length in range(1, 17):
        result = obj.linear(x[:length])
        if not torch.equal(
            expected[:length].view(torch.int16), result.view(torch.int16)
        ):
            raise RuntimeError("CUDA Rust QKV changed BF16 GEMV")
    return binding


def qualify(device):
    from cuda.bindings import driver as cu

    from . import front

    if front.qualify(device) is None:
        raise RuntimeError("Rust QKV requires the qualified GB10 runtime")
    status, ctx = cu.cuCtxGetCurrent()
    if status != cu.CUresult.CUDA_SUCCESS or not int(ctx):
        raise RuntimeError("Missing GB10 context")
    return _check(int(ctx), device)


def select(model):
    from . import dense

    ops = [
        getattr(owner, attr)
        for owner, attr in dense.targets(model, "extended")
        if attr == "in_proj_qkv"
    ]
    if len(ops) != 30 or not all(
        type(op) is dense.PackedLinear
        and op.packed.bits == 12
        and op.packed.shape == QKV.shape
        and op._signature() == op._storage
        and op.packed.low.device == ops[0].packed.low.device
        for op in ops
    ):
        raise ValueError("Use 30 lossless Qwen4 QKV projections before conversion")
    return ops, qualify(ops[0].packed.low.device)


def convert(ops, binding):
    from .kernels import unpack

    for op in ops:
        op.packed = QKV(unpack(op.packed), binding)
        op._storage = op._signature()
