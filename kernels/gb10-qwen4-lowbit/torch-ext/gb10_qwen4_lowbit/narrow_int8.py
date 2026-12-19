"""Use signed INT8 tables and direct BF16 operands for 1..8 live positions."""

import torch

from . import front, pairs, signed

NAMES = tuple(f"nq_{k}_{n}" for k in (2048, 4096) for n in range(1, 9))
# Native 16-bit reads for 1..3 rows. Pack pairs for 4..6. Use aligned
# 128-bit activation loads for 7 and 8, with one inactive row at 7.
WARPS = {2048: (1, 1, 1, 4, 4, 4, 1, 1), 4096: (1, 8, 2, 4, 4, 4, 1, 1)}


def supports(x):
    return (
        x.ndim in (2, 3) and x.shape[-1] in WARPS and 1 <= x.numel() // x.shape[-1] <= 8
    )


def project(binding, x, first, second=None):
    if not (
        binding is not None
        and supports(x)
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and not x.is_neg()
        and x.data_ptr() % 2 == 0
        and type(first) is signed.Matrix
        and (second is None or (type(second) is signed.Matrix and x.shape[-1] == 2048))
    ):
        raise ValueError(
            "Expected 1..8 qualified, contiguous BF16 rows and prepared INT8 weights"
        )
    k = x.shape[-1]
    n = x.numel() // k
    first.validate(signed.Q if k == 2048 else signed.OUT, x.device)
    if second is not None:
        second.validate(signed.Z, x.device)
    other = second if second is not None else first
    warps = WARPS[k][n - 1]
    size = 1 if n <= 3 else 2 if n <= 6 else 8
    packed = x if size == 1 else pairs._pack_words(x, n, k, n, size)
    if not packed.is_contiguous() or packed.data_ptr() % (2 * size):
        raise ValueError("Misaligned INT8 activation panel")
    rows = 8192 if k == 2048 else 2048
    m = rows + (4096 if second is not None else 0)
    dst = x.new_empty(n * m)
    name = f"nq_{k}_{n}"
    front._hit(("z_" if second is not None else "") + name)
    _, functions, launch = binding
    launch(
        functions[name],
        m // (2 * warps),
        32 * warps,
        packed,
        first.low,
        first.scale,
        other.low,
        other.scale,
        dst,
    )
    a = dst[: n * rows].view(*x.shape[:-1], rows)
    return a if second is None else (a, dst[n * rows :].view(*x.shape[:-1], 4096))


class Tables(signed.Tables):
    """Reuse 100 matrices and privatize only the 10 missing full attention queries."""

    def __init__(self, text):
        super().__init__(text)
        from cuda.bindings import driver as cu

        device = text.embed_tokens.weight.device
        status, ctx = cu.cuCtxGetCurrent()
        if status != cu.CUresult.CUDA_SUCCESS or not int(ctx):
            raise RuntimeError("Missing GB10 context")
        signed._check(int(ctx), device.index, narrow=True)
        self._queries = {}
        checks = []
        for layer in text.layers:
            if layer.layer_type != "linear_attention":
                w = layer.self_attn.q_proj.packed
                self._queries[w] = signed.Matrix(w, signed.Q, device)
                checks.append((torch.isfinite(w.scale) & (w.scale > 0)).all())
        if (
            len(self._queries) != 10
            or len(checks) != 10
            or not torch.stack(checks).all()
        ):
            raise ValueError("Expected ten positive finite INT8 query tables")
        self._saved_queries = tuple(self._queries.items())
        self.nbytes += sum(m.nbytes for m in self._queries.values())

    def query(self, w):
        return self._queries[w]

    def ready(self):
        return (
            super().ready()
            and len(self._queries) == len(self._saved_queries) == 10
            and all(
                self._queries.get(w) is m and m.ready() for w, m in self._saved_queries
            )
        )
