"""Pair two INT8 output channels per CUDA Rust lane on the GB10 verifier."""

from functools import cache

import torch

from . import front, signed, symmetric

WIDTHS = {2048: tuple(range(2, 9)), 4096: (3, 5, 6)}
NAMES = tuple(f"dual_{k}_{n}" for k, widths in WIDTHS.items() for n in widths)


def supports(x):
    k = x.shape[-1]
    return k in WIDTHS and x.numel() // k in WIDTHS[k]


def pack_scales(scale, k):
    # The signed layout keeps all scales in the original row order.
    # Read two neighboring rows and both groups of 128 in one u64.
    return scale.view(-1, 2, k // 256, 2).transpose(1, 2).contiguous()


class Pair:
    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, matrix):
        self.matrix = matrix
        self.scales = pack_scales(matrix.scale, matrix.shape[-1])
        self._saved = (
            matrix,
            self.scales,
            self.scales.data_ptr(),
            self.scales._version,
        )

    def ready(self):
        mat, sc, ptr, version = self._saved
        return (
            self.matrix is mat
            and self.scales is sc
            and sc.data_ptr() == ptr
            and sc._version == version
        )

    def validate(self, shape, device):
        self.matrix.validate(shape, device)
        n, m, k = shape
        t = self.scales
        if not (
            self.ready()
            and t.device == device
            and t.dtype == torch.float16
            and t.is_contiguous()
            and not t.is_neg()
            and t.shape == (n * m // 2, k // 256, 2, 2)
            and t.data_ptr() % 8 == 0
        ):
            raise ValueError("Stale or misaligned paired INT8 scales")


def project(binding, x, first, second=None):
    """Project a supported number of independent positions, without padding."""
    if not (
        binding is not None
        and type(x) is torch.Tensor
        and x.is_cuda
        and x.ndim in (2, 3)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and not x.is_neg()
        and supports(x)
        and type(first) is Pair
        and (second is None or (x.shape[-1] == 2048 and type(second) is Pair))
    ):
        raise ValueError(
            "Expected a qualified GB10 projection with contiguous BF16 input"
        )
    k = x.size(-1)
    n = x.numel() // k
    rows = 8192 if k == 2048 else 2048
    first.validate(signed.Q if k == 2048 else signed.OUT, x.device)
    if second is not None:
        second.validate(signed.Z, x.device)
    other = first if second is None else second
    outputs = rows + (4096 if second is not None else 0)
    dst = x.new_empty(n * outputs)
    # BF16 to FP32 is exact. All channels reuse the same contiguous rows.
    src = x.float()
    key = f"dual_{k}_{n}"
    _, functions, launch = binding
    front._hit(("z_" if second is not None else "") + key)
    launch(
        functions[key],
        outputs // 4,
        32,
        src,
        first.matrix.low,
        first.scales,
        other.matrix.low,
        other.scales,
        dst,
    )
    left = dst[: n * rows].view(*x.shape[:-1], rows)
    if second is None:
        return left
    return left, dst[n * rows :].view(*x.shape[:-1], 4096)


@cache
@torch.inference_mode()
def _check(context, index):
    device = torch.device("cuda", index)
    binding = (*front._functions(context, index), front._launch)
    gen = torch.Generator(device=device).manual_seed(74486)

    def item(shape):
        w = symmetric.Symmetric(shape, device)
        w.low.random_(-128, 128, generator=gen)
        w.scale.uniform_(1e-5, 0.04, generator=gen)
        w.scale[0, 0].fill_(2**-24)
        w.low[0, 1].zero_()
        w.scale[0, 2].fill_(65504)
        ref = w.reference().view(-1, shape[-1])
        symmetric.transform(w, fragments=False)
        return Pair(signed.Matrix(w, shape, device)), ref

    for k, widths in WIDTHS.items():
        x = torch.randn((8, k), generator=gen, device=device, dtype=torch.bfloat16)
        x[1].fill_(-0.0)
        tables = [
            item(shape)
            for shape in ((signed.Q, signed.Z) if k == 2048 else (signed.OUT,))
        ]
        gold = [
            torch.cat([torch.nn.functional.linear(row, w) for row in x.split(1)])
            for _, w in tables
        ]
        for n in widths:
            for count in range(1, len(tables) + 1):
                result = project(binding, x[:n], *[p for p, _ in tables[:count]])
                for y, g in zip(
                    result if count == 2 else (result,), gold[:count], strict=True
                ):
                    if not torch.equal(y.view(torch.int16), g[:n].view(torch.int16)):
                        raise RuntimeError("Paired INT8 projection preflight mismatch")
    return True


class Tables(signed.Tables):
    """Share signed weights where available and add ten Q-only matrices."""

    def __init__(self, text):
        super().__init__(text)
        from cuda.bindings import driver as cu

        device = text.embed_tokens.weight.device
        status, ctx = cu.cuCtxGetCurrent()
        if status != cu.CUresult.CUDA_SUCCESS or not int(ctx):
            raise RuntimeError("Missing GB10 context")
        _check(int(ctx), device.index)
        self._pairs = {w: Pair(mat) for w, mat in self._items.items()}
        tests = []
        for layer in text.layers:
            if layer.layer_type != "linear_attention":
                w = layer.self_attn.q_proj.packed
                mat = signed.Matrix(w, signed.Q, device)
                tests.append((torch.isfinite(w.scale) & (w.scale > 0)).all())
                self._pairs[w] = Pair(mat)
                self.nbytes += mat.nbytes
        if len(self._pairs) != 110 or len(tests) != 10 or not torch.stack(tests).all():
            raise ValueError(
                "Expected ten additional positive finite INT8 query scale tables"
            )
        self._saved_pairs = tuple(self._pairs.items())
        self.nbytes += sum(p.scales.nbytes for p in self._pairs.values())

    def pair(self, w):
        return self._pairs[w]

    def ready(self):
        return (
            super().ready()
            and len(self._pairs) == len(self._saved_pairs) == 110
            and all(
                self._pairs.get(w) is p
                and p.ready()
                and (w in self._items or p.matrix.ready())
                for w, p in self._saved_pairs
            )
        )
