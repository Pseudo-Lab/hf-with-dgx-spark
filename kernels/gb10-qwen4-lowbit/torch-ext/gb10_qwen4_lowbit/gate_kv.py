"""Losslessly packed shared gates and sparse attention K/V projections.

Keep prompt weights untouched. The decoder owns the alternate layout for
its lifetime. One warp consumes a row in 32 strictly ordered partial sums.
"""

from functools import cache

import torch

from . import exponent, pairs

K = 2048
WARPS = {1: 4, 2: 4, 4: 8, 6: 4, 8: 8, 10: 4, 12: 4, 14: 8, 16: 4}
NAMES = tuple(f"gate_kv_d{d}" for d in WARPS)
# 16 output rows, 8 steps of 8 columns per lane and 32 lanes. The last
# dimension of each weight pair maps to consecutive 32-column bands.
_SHAPE = (16, 8, 2, 2, 2, 8, 4)
_ORDER = (0, 4, 6, 1, 2, 3, 7, 5)
_INVERSE = tuple(_ORDER.index(i) for i in range(8))


def _shuffle(x):
    return x.view(-1, *_SHAPE).permute(_ORDER).contiguous().view(1, -1, K)


def _restore(x):
    dims = tuple(_SHAPE[i - 1] for i in _ORDER[1:])
    return x.view(-1, *dims).permute(_INVERSE).contiguous().view(-1, K)


class Rows(exponent.Tiles):
    shapes = ((1280, K), (1152, K), (1664, K))

    def __init__(self, raw, binding):
        if not (
            raw.shape in self.shapes
            and raw.dtype == torch.bfloat16
            and raw.is_cuda
            and raw.device.index == torch.cuda.current_device()
            and not raw.is_neg()
            and raw.is_contiguous()
        ):
            raise ValueError("Expected a BF16 gate/router or key/value matrix")
        super().__init__(_shuffle(raw), binding)
        self.tail = raw.size(0) - 1024
        if not torch.equal(self.matrix().view(torch.int16), raw.view(torch.int16)):
            raise RuntimeError("Projection layout changed BF16 weights")

    def matrix(self):
        return _restore(self.restore())

    def project(self, x, table):
        if not (
            x.ndim == 2
            and 1 <= x.size(0) <= 16
            and x.size(1) == K
            and x.dtype == torch.bfloat16
            and x.device == self.low.device
            and torch.cuda.current_device() == x.device.index
            and not x.is_neg()
            and x.is_contiguous()
            and self.tail == self.shape[1] - 1024
            and (table is not None) == (self.tail == 256)
        ):
            raise ValueError("Expected aligned GB10 projection inputs")
        if table is not None and not (
            table.shape == (65536,)
            and table.dtype == torch.bfloat16
            and table.is_contiguous()
            and not table.is_neg()
            and table.device == x.device
        ):
            raise ValueError("Expected the complete BF16 SiLU table")
        n = x.size(0)
        width = next(d for d in WARPS if d >= n)
        warps = WARPS[width]
        source = (
            x if n == 1 else pairs._pack_words(x, n, K, width, 8 if width >= 4 else 2)
        )
        rows = x.new_empty((width, 1024))
        extra = x.new_empty((width, self.tail))
        _, functions, launch = self.binding
        launch(
            functions[f"gate_kv_d{width}"],
            self.shape[1] // warps,
            32 * warps,
            source,
            self.low,
            self.high,
            self.literals,
            self.low if table is None else table,
            rows,
            extra,
        )
        if table is not None:
            return rows[:n, :512] * rows[:n, 512:], extra[:n]
        return rows[:n], extra[:n]


def matrix(op, *, ranked=None):
    if ranked is None:
        shared = op.shared_expert
        weights = shared.gate_proj.weight, shared.up_proj.weight, op.gate.weight
        tail = 256
    else:
        weights = (
            op.k_proj.weight,
            op.v_proj.weight,
            op.indexer.index_qk_proj.weight[0 if ranked else 512 :],
        )
        tail = 640 if ranked else 128
    if not all(
        w.shape == (m, K)
        and w.dtype == torch.bfloat16
        and w.device == weights[0].device
        and w.is_contiguous()
        and not w.is_neg()
        for w, m in zip(weights, (512, 512, tail), strict=True)
    ):
        raise ValueError("Unexpected Qwen4 projection weights")
    return torch.cat(weights)


@cache
@torch.inference_mode()
def _check(context, index):
    from . import front, shared_down

    binding = (*front._functions(context, index), front._launch)
    dev = torch.device("cuda", index)
    gen = torch.Generator(device=dev).manual_seed(8291)

    def sample(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device=dev, generator=gen)

    shared_down.check(binding, dev, gen)
    table = torch.nn.functional.silu(
        torch.arange(65536, dtype=torch.int32, device=dev).short().view(torch.bfloat16)
    )
    for m, k in Rows.shapes:
        w = sample(m, k) / 64
        w[0].zero_()
        w[3, 1::16] *= 2**16
        x = sample(16, k)
        if m == 1152:
            # In units of the minimum FP32 subnormal, lane 0 adds
            # 1, 1/2, 32768 and -1. Separately rounded products yield
            # exactly half a BF16 quantum. FMA leaves 32769, just over it.
            x[1].zero_()
            x[1, :128:32] = 2.0**-133
            w[-1].zero_()
            w[-1, :128:32] = w.new_tensor([2.0**-16, 2.0**-17, 0.5, -(2.0**-16)])
        z = Rows(w, binding)
        ref = torch.cat(
            [
                torch.cat([torch.nn.functional.linear(r, part) for r in x.split(1)])
                for part in torch.split(w, (512, 512, m - 1024))
            ],
            dim=1,
        )
        if m == 1152:
            _, single = z.project(x[1:2], None)
            if (
                ref[1, -1].view(torch.int16).item() != 1
                or single[0, -1].view(torch.int16).item() != 1
            ):
                raise RuntimeError("GB10 projection lost a subnormal BF16 result")
        head = ref[:, :1024]
        if m == 1280:
            head = torch.nn.functional.silu(head[:, :512]) * head[:, 512:]
        for n in range(1, 17):
            a, b = z.project(x[:n], table if m == 1280 else None)
            if not (
                torch.equal(a.view(torch.int16), head[:n].view(torch.int16))
                and torch.equal(b.view(torch.int16), ref[:n, 1024:].view(torch.int16))
            ):
                raise RuntimeError("GB10 gate or K/V projection changed BF16 results")
    return binding


def qualify(device):
    from cuda.bindings import driver as cu

    from . import front

    if front.qualify(device) is None:
        raise RuntimeError("Gate and K/V projections require the qualified GB10")
    status, ctx = cu.cuCtxGetCurrent()
    if status != cu.CUresult.CUDA_SUCCESS or not int(ctx):
        raise RuntimeError("Missing GB10 CUDA context")
    return _check(int(ctx), device.index)


class Tables:
    def __init__(self, text, capacity):
        binding = qualify(text.embed_tokens.weight.device)
        tables = {}
        for layer in text.layers:
            op = layer.mlp
            tables[op] = Rows(matrix(op), binding)
            if layer.layer_type == "indexed_attention":
                att = layer.self_attn
                tables[att] = Rows(matrix(att, ranked=capacity > 2048), binding)
        if len(tables) != 50:
            raise ValueError("Expected 40 MoE and 10 indexed attention projections")
        self._ops = tables
        self.nbytes = sum(w.nbytes for w in tables.values())
        # CUDA graphs retain addresses. Keep references to every captured
        # allocation and reject rebinding before the next request.
        self._owners = tuple(tables.items())
        self._tensors = tuple(
            (w._buffers, k, t, t.data_ptr(), None if t.is_inference() else t._version)
            for w in tables.values()
            for k, t in w._buffers.items()
        )

    def __getitem__(self, op):
        return self._ops[op]

    def ready(self):
        return (
            len(self._owners) == len(self._ops) == 50
            and all(self._ops.get(k) is w for k, w in self._owners)
            and all(
                owner.get(name) is t
                and ptr == t.data_ptr()
                and (version is None or version == t._version)
                for owner, name, t, ptr, version in self._tensors
            )
        )
