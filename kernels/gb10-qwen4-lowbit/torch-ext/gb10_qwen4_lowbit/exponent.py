"""Lossless routed experts in the private CUDA Rust stream.

Keep every BF16 sign and fraction. Exponents use three bits plus
32 escape bits per 64 weights, and an optional full exponent table.
The layout is a runtime representation, never a portable cache.
"""

from functools import cache

import torch

NAMES = (
    "exp_pack",
    "exp_side",
    "exp_restore",
    "exp_up",
    "exp_down",
    *(
        f"exp_{size}_{side}"
        for size in ("one", "short", "mid", "long")
        for side in ("up", "down")
    ),
)


class Tiles(torch.nn.Module):
    """Common conversion and inversion for tiled BF16 matrices."""

    shapes = ((1024, 2048), (2048, 512))
    bits = 11
    group = 64
    fragment_words = True

    def __init__(self, raw, binding):
        super().__init__()
        if not (
            raw.ndim == 3
            and 1 <= raw.size(0) <= 256
            and raw.shape[1:] in self.shapes
            and raw.dtype == torch.bfloat16
            and raw.is_cuda
            and raw.device.index == torch.cuda.current_device()
            and raw.is_contiguous()
            and not raw.is_neg()
            and raw.storage_offset() % 2 == 0
        ):
            raise ValueError("Expected aligned BF16 expert weights on this GB10")
        self.shape = tuple(raw.shape)
        self.binding = binding
        self.suffix = "up" if raw.size(-1) == 2048 else "down"
        # 32 lanes share a 16 x 128 weight tile. One lane owns sixteen
        # groups of four weights, with up to eight inline escapes.
        size = raw.numel() // 64
        self.register_buffer("low", raw.new_empty((size, 16), dtype=torch.int32))
        self.register_buffer("high", raw.new_empty((size, 7), dtype=torch.int32))
        flags = raw.new_empty(size, dtype=torch.int32)
        self._tile("exp_pack", raw, self.low, self.high, flags)
        offsets = flags.cumsum(0, dtype=torch.int32)
        n = int(offsets[-1].item())
        if not 0 <= n <= size < 2**24:
            raise RuntimeError("Invalid direct exponent table")
        self.register_buffer("literals", raw.new_empty((n, 16), dtype=torch.int32))
        if n:
            self._tile("exp_side", raw, self.high, offsets, self.literals)
        self.eval()
        # Conversion only. Replay uses no reference or comparison.
        if not torch.equal(raw.view(torch.int16), self.restore().view(torch.int16)):
            raise RuntimeError("Expert conversion changed raw BF16 bits")

    def _tile(self, key, *args):
        t, m, k = self.shape
        _, functions, launch = self.binding
        launch(functions[key], t * m // 64, 128, *args, rows=k // 128)

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.buffers())

    def restore(self):
        raw = self.low.new_empty(self.shape, dtype=torch.bfloat16)
        self._tile("exp_restore", self.low, self.high, self.literals, raw)
        return raw


class Exponents(Tiles):
    """Expert-only projections. Other row layouts use their own dispatch."""

    def reference(self, start=0, end=None):
        return self.restore()[start:end]

    def _output(self, x, count):
        _, m, k = self.shape
        if not (
            x.is_contiguous()
            and x.dtype == torch.bfloat16
            and x.device == self.low.device
            and x.device.index == torch.cuda.current_device()
            and not x.is_neg()
            and x.storage_offset() % 2 == 0
            and x.ndim == 2
            and x.size(1) == k
        ):
            raise ValueError("Expected aligned BF16 input on the expert device")
        return x.new_empty((count, m))

    def project(self, x, ids, *, mapped=None):
        from . import front

        n = ids.numel()
        # IDs and the optional route plan are internal router outputs.
        # An ungrouped row uses eight INT64 IDs directly.
        if not (
            n % 8 == 0
            and 8 <= n <= 128
            and ids.dtype == torch.int64
            and ids.is_contiguous()
            and not ids.is_neg()
            and ids.device == self.low.device
            and x.size(0) == (n // 8 if self.suffix == "up" else n)
        ):
            raise ValueError("Expected one to sixteen sets of eight routed experts")
        # Partial tables exist only in qualification and tests. An
        # installed model has all 256 experts and never reads IDs on the host.
        if self.shape[0] < 256 and not bool(((ids >= 0) & (ids < self.shape[0])).all()):
            raise ValueError("ID outside the test table")
        if n == 8:
            if mapped is not None:
                raise ValueError("Do not map a single row")
            keys = ids
        else:
            keys = (
                front._gather(self.binding, ids.view(-1, 8))
                if mapped is None
                else mapped
            )
            if not (
                keys.shape == (n, 9)
                and keys.is_contiguous()
                and not keys.is_neg()
                and keys.dtype == torch.int32
                and keys.device == self.low.device
            ):
                raise ValueError("Invalid internal expert slots")
        out = self._output(x, n)
        warps = 4 if self.suffix == "up" else 8
        _, functions, launch = self.binding
        launch(
            functions["exp_" + self.suffix],
            out.size(1) // (16 * warps),
            warps * 32,
            x,
            self.low,
            self.high,
            self.literals,
            keys,
            out,
            rows=n,
        )
        return out

    def grouped(self, x, plan):
        offsets, jobs, sizes, short, long = plan
        if short != 32 or long != 64 or sizes[6] != x.size(0):
            raise ValueError("Expected the private GB10 grouped prefill plan")
        if self.shape[0] < 256 and offsets[self.shape[0] - 1].item() != sizes[6]:
            raise ValueError("Grouped route outside the test table")
        out = self._output(x, x.size(0))
        _, functions, launch = self.binding
        shift = int(self.suffix == "down")
        for job, size, warps in (
            (0, "one", 8),
            (1, "short", 4 if shift else 2),
            (2 + shift, "mid", 8),
            (4 + shift, "long", 1),
        ):
            if sizes[job]:
                name = f"exp_{size}_{self.suffix}"
                launch(
                    functions[name],
                    out.size(1) // (16 * warps),
                    warps * 32,
                    x,
                    self.low,
                    self.high,
                    self.literals,
                    offsets,
                    jobs[job],
                    out,
                    rows=sizes[job],
                )
        return out


@cache
@torch.inference_mode()
def _check(context, device):
    """Once per context. Exercise all grouped reduction boundaries and MMA."""
    from . import front, kernels

    binding = (*front._functions(context, device.index), front._launch)
    gen = torch.Generator(device=device).manual_seed(1984)

    def values(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device=device, generator=gen)

    def equal(x, y):
        if not torch.equal(x.view(torch.int16), y.view(torch.int16)):
            raise RuntimeError("Rust expert arithmetic differs from BF16")

    counts = (1, 2, 15, 16, 17, 19, 20, 21, 22, 31, 32, 33, 64, 65, 79, 80, 81, 129)
    labels = torch.repeat_interleave(
        torch.arange(len(counts), device=device), torch.tensor(counts, device=device)
    )
    _, plan = kernels.schedule(labels)
    for m, k in ((1024, 2048), (2048, 512)):
        raw = values(len(counts), m, k) * 0.03125
        raw[::3, 0].zero_()
        raw[0, 1, ::4] *= 2**24
        weights = Exponents(raw, binding)
        x = values(labels.numel(), k)
        equal(
            weights.grouped(x, plan),
            torch.nn.functional.grouped_mm(
                x, raw.transpose(1, 2), offs=plan[0][: len(counts)]
            ),
        )
        for rows in (1, 4, 9):
            ids = torch.arange(8, device=device).repeat(rows, 1)
            value = values(rows if k == 2048 else rows * 8, k)
            v = value.repeat_interleave(8, 0) if k == 2048 else value
            equal(
                weights.project(value, ids),
                torch.bmm(raw[ids.flatten()], v[:, :, None]).squeeze(-1),
            )
    return binding


def qualify(device):
    from cuda.bindings import driver as cu

    from . import front

    if front.qualify(device) is None:
        raise RuntimeError("Rust experts require the qualified GB10 runtime")
    status, ctx = cu.cuCtxGetCurrent()
    if status != cu.CUresult.CUDA_SUCCESS or not int(ctx):
        raise RuntimeError("Missing GB10 context")
    return _check(int(ctx), device)
