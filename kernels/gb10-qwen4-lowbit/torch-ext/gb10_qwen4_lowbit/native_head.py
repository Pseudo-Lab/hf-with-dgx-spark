"""Bound a W4g32 projection directly from its four-bit target codes.

No vocabulary-sized duplicate weight matrix is retained. Only two FP32
norm bounds per token survive setup. See SCREENING.md for rounding and
the range outside which every score is kept.
"""

import torch
import triton
import triton.language as tl

from . import affine_head, checks, front, lanes, parity, refine, winner


@triton.jit
def _inputs(X, C, I, T, W, N: tl.constexpr, D: tl.constexpr):
    p = tl.program_id(0)
    row = p % D
    tile = p // (D * 64)
    off = (p // D % 64) * 32 + tl.arange(0, 32)
    x = tl.load(X + row * 2048 + off, mask=row < N, other=0).to(tl.float32)
    valid = tl.abs(x) <= 4294967296.0
    x = tl.where(valid, x, 0.0)
    factor = tl.load(C + tile * 2048 + off).to(tl.float32)
    u = x * factor
    scale = tl.maximum(tl.max(tl.abs(u), 0) / 127.0, 1.0e-16)
    mag = tl.minimum(127.0, tl.floor(tl.abs(u) / scale + 0.5))
    q = tl.where(u < 0, -mag, mag).to(tl.int32)
    e = u - q.to(tl.float32) * scale
    tl.store(I + p * 32 + tl.arange(0, 32), q)
    tl.store(T + p * 2, scale * 0.0625)
    tl.store(T + p * 2 + 1, tl.sum(q, 0).to(tl.float32) * scale)
    tl.store(W + p * 4, tl.sum(x * x, 0))
    tl.store(W + p * 4 + 1, tl.sum(u * u, 0))
    tl.store(W + p * 4 + 2, tl.sum(e * e, 0))
    tl.store(W + p * 4 + 3, tl.min(valid.to(tl.int32), 0).to(tl.float32))


@triton.jit
def _norms(W, R, D: tl.constexpr):
    p = tl.program_id(0)
    g = (p // D * 64 + tl.arange(0, 64)) * D + p % D
    n = tl.sqrt(tl.sum(tl.load(W + g * 4), 0))
    u = tl.sqrt(tl.sum(tl.load(W + g * 4 + 1), 0))
    e = tl.sqrt(tl.sum(tl.load(W + g * 4 + 2), 0))
    ok = tl.min(tl.load(W + g * 4 + 3), 0) > 0.0
    tl.store(R + p * 2, tl.where(ok, n * 1.02 + 1e-16, float("inf")))
    tl.store(R + p * 2 + 1, e * 1.02 + u * 1.0e-5 + 1e-16)


def bounds(low, scale, bias, column, ref):
    """One 2560-row tile, or any multiple of 16 in synthetic checks."""
    shifts = (
        torch.arange(8, device=low.device, dtype=torch.int32).view(1, 1, 1, 8, 1) * 4
    )
    words = low.view(-1, 16, 16, 1, 16).transpose(1, 2)
    codes = (
        ((words >> shifts) & 15).view(-1, 16, 16, 8, 16).reshape(-1, 64, 32).double()
    )

    def metadata(t):
        return t.view(-1, 64, 16).transpose(1, 2).reshape(-1, 64, 1).double()

    s, z = metadata(scale), metadata(bias)
    c = column.view(1, 64, 32).double()
    target = ref.view(-1, 64, 32).double()
    values = codes * s + z
    majorant = 15 * s.abs() + z.abs()

    def norm(x):
        return torch.linalg.vector_norm(x, dim=(1, 2))

    a = norm(target - values * c) + 5.0e-5 * (norm(target) + norm(majorant * c))
    b = norm(values) + 5.0e-5 * norm(majorant.expand_as(values))
    return (torch.stack([a, b], -1) * 1.01 + 1e-15).float()


class NativeIndex(winner.Index):
    """Reuses the original output head in both screening and exact rescoring."""

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, w, *, gain=None):
        self.affine = True
        self.w = w
        self._source = affine_head.stamp(w)
        self.order = None
        if w.low.data_ptr() % 16:
            raise ValueError("Expected 16-byte aligned W4 lane words")
        if not checks.supported(w.low.device):
            raise ValueError("Use native W4 screening on the qualified GB10 backend")
        ref = lanes.restore(w)
        if not bool((ref.abs() <= 65536).all()):
            raise ValueError("Expected bounded finite BF16 output weights")
        self.bounds = torch.cat(
            [
                bounds(*row)
                for row in zip(w.low, w.scale, w.bias, w.column, ref, strict=True)
            ]
        )
        if not bool(((self.bounds > 0) & self.bounds.isfinite()).all()):
            raise ValueError("Invalid affine W4 norm bound")

    def tensors(self):
        return (self.bounds,)

    def filter(self, x, *, wide=None):
        w = self.w
        device = w.low.device
        if not (
            self.fresh()
            and checks.supported(device)
            and wide is None
            and x.ndim >= 1
            and x.shape[-1] == 2048
            and 1 <= x.numel() // 2048 <= 8
        ):
            raise ValueError("Use 1..8 rows and an immutable affine W4 head")
        refine._tensor(x, x.shape, torch.bfloat16, device, 2)
        refine._tensor(self.bounds, (248320, 2), torch.float32, device, 4)
        n = x.numel() // 2048
        d = 2 if n <= 2 else 4 if n <= 4 else 8
        groups = 97 * 64 * d
        q = x.new_empty((groups, 32), dtype=torch.int8)
        t = x.new_empty((groups, 2), dtype=torch.float32)
        tmp = t.new_empty((groups, 4))
        lengths = t.new_empty((97 * d, 2))
        _inputs[(groups,)](
            x, w.column, q, t, tmp, n, d, num_warps=1, enable_fp_fusion=False
        )
        _norms[(97 * d,)](tmp, lengths, d, num_warps=2, enable_fp_fusion=False)
        score = t.new_empty((d, 248320))
        err = torch.empty_like(score)
        name = f"native_head{d}"
        front._hit(name)
        front._launch(
            parity._functions(device)[name],
            3880,
            128,
            w.low,
            w.scale,
            w.bias,
            q,
            t,
            lengths,
            self.bounds,
            score,
            err,
        )
        return score[:n], err[:n]
