"""Lossless routed experts in the private CUDA Rust stream.

Keep every BF16 sign and fraction. Exponents use three bits plus
32 escape bits per 64 weights, and an optional full exponent table.
Paired experts share one word per 128 values. Vector loads reorder
those words once. These layouts never enter the portable cache.
"""

from functools import cache

import torch

from .checks import _CAPTURING

NAMES = (
    "exp_pack",
    "exp_side",
    "exp_restore",
    "vexp_restore",
    "zip_plan",
    "zip_side",
    "zip_restore",
    "zip_up",
    "zip_down",
    "vzip_restore",
    "vzip_up",
    "vzip_down",
    "exp_fused_one_up",
    *(f"exp_rows{n}_{side}" for n in (96, 128) for side in ("up", "down")),
    *(
        f"exp_fused_{size}_{side}"
        for size in ("short", "mid", "long")
        for side in ("up", "down")
    ),
    "exp_up",
    "exp_down",
    "broad_up",
    "broad_down",
    "tiled_up",
    "tiled_down",
    "vector_tiled_up",
    "vector_tiled_down",
    "vzip_tiled_up",
    "vzip_tiled_down",
    *(
        f"{family}_{size}_{side}"
        for family in ("exp", "zip", "vzip")
        for size in ("one", "short", "mid", "long")
        for side in ("up", "down")
    ),
)


def _vectors(low, high, *, paired):
    """Pack 128-bit sign/fraction loads and 64-bit exponent loads by lane.

    A half tile owns 96 exponent words. Keep the last plane in its
    original position and never touch the escape words at the end.
    """
    n = 4 if paired else 2
    columns = 416 if paired else 224
    words = low.view(-1, 4, 32).transpose(1, 2).contiguous()
    src = high.view(-1, columns)[:, : 96 * n].view(-1, n, 3, 32)
    out = high.clone()
    dest = out.view(-1, columns)[:, : 96 * n].view_as(src)
    dest[:, :, :2].copy_(src[:, :, :2].transpose(-2, -1).reshape(-1, n, 2, 32))
    return words, out


class Tiles(torch.nn.Module):
    """Common conversion and inversion for tiled BF16 matrices."""

    shapes = ((1024, 2048), (2048, 512))
    bits = 11
    group = 64
    fragment_words = True

    def __init__(self, raw, binding, *, vectorized=False):
        super().__init__()
        if type(vectorized) is not bool:
            raise ValueError("Expected a boolean exponent layout")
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
        if vectorized:
            self.low, self.high = _vectors(self.low, self.high, paired=False)
        self.eval()
        # Conversion only. Replay uses no reference or comparison.
        if not torch.equal(raw.view(torch.int16), self.restore().view(torch.int16)):
            raise RuntimeError("Expert conversion changed raw BF16 bits")

    def _tile(self, key, *args):
        t, m, k = self.shape
        _, functions, launch = self.binding
        launch(functions[key], t * m // 64, 128, *args, rows=k // 128)

    @property
    def vectorized(self):
        return self.low.ndim == 3

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.buffers())

    def restore(self):
        raw = self.low.new_empty(self.shape, dtype=torch.bfloat16)
        name = "vexp_restore" if self.vectorized else "exp_restore"
        self._tile(name, self.low, self.high, self.literals, raw)
        return raw


class Exponents(Tiles):
    """Expert-only projections. Other row layouts use their own dispatch."""

    def __init__(self, raw, binding, *, paired=False, vectorized=False):
        if type(paired) is not bool or type(vectorized) is not bool:
            raise ValueError("Expected a boolean paired layout")
        super().__init__(raw, binding)
        self.overflow_pairs = 0
        if paired or vectorized:
            self._join()
            if vectorized:
                self._interleave()
            if not torch.equal(raw.view(torch.int16), self.restore().view(torch.int16)):
                raise RuntimeError("Paired exponent packing changed BF16 bits")

    @property
    def paired(self):
        return self.high.size(-1) == 416

    def _interleave(self):
        if not self.paired or self.vectorized:
            raise ValueError("Expected scalar paired exponent planes")
        self.low, self.high = _vectors(self.low, self.high, paired=True)

    @property
    def _family(self):
        if self.vectorized:
            return "vzip"
        return "zip" if self.paired else "exp"

    def _join(self):
        if self.paired:
            raise ValueError("Expected the original exponent planes")
        _, functions, launch = self.binding
        pairs = self.low.size(0) // 2
        if not (pairs % 128 == 0 and 0 < pairs <= 2**22):
            raise ValueError("Invalid paired exponent shape")
        new = self.high.new_empty((pairs // 32, 416))
        flags = self.high.new_empty((pairs,))
        launch(functions["zip_plan"], pairs // 128, 128, self.high, new, flags)
        prefix = flags.cumsum(0, dtype=torch.int32)
        count = int(prefix[-1].item())
        if not 0 <= count <= pairs:
            raise RuntimeError("Bad paired exponent count")
        if count:
            # Overflow words occupy the first ceil(count/8) records.
            # Keep literal entries in their original order, at a fixed offset.
            extra = (count + 7) // 8
            old = self.literals.size(0)
            if old + extra >= 2**24:
                raise RuntimeError("Literal table index overflow")
            payload = self.low.new_empty((extra + old, 16))
            payload[extra - 1].zero_()
            payload[extra:].copy_(self.literals)
            launch(
                functions["zip_side"],
                pairs // 128,
                128,
                self.high,
                new,
                prefix,
                payload,
            )
            self.literals = payload
        self.high = new
        self.overflow_pairs = count

    def restore(self):
        if not self.paired:
            return super().restore()
        raw = self.low.new_empty(self.shape, dtype=torch.bfloat16)
        self._tile(f"{self._family}_restore", self.low, self.high, self.literals, raw)
        return raw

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

    def project(self, x, ids, *, mapped=None, vector_input=False):
        from . import front

        n = ids.numel()
        broad = (
            mapped is not None
            and n in (2048, 4096, 8192)
            and self._family == "exp"
            and mapped.shape == (252 + n // 64, 65)
        )
        # IDs and the optional route plan are internal router outputs.
        # An ungrouped row uses eight INT64 IDs directly.
        if not (
            n % 8 == 0
            and (
                8 <= n <= 1024
                or (
                    n in (2048, 4096, 8192)
                    and mapped is not None
                    and (broad or mapped.shape == (front._job_bound(n), 33))
                )
            )
            and ids.dtype == torch.int64
            and ids.is_contiguous()
            and not ids.is_neg()
            and ids.device == self.low.device
            and x.size(0) == (n // 8 if self.suffix == "up" else n)
        ):
            raise ValueError(
                "Expected 1..128, 256, 512 or 1024 compactly routed top-eight rows"
            )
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
                (
                    broad
                    or keys.shape == (n, 9)
                    or (
                        n > 128
                        and self._family in ("exp", "vzip")
                        and front._tile_shape(keys, n)
                    )
                )
                and keys.is_contiguous()
                and not keys.is_neg()
                and keys.dtype == torch.int32
                and keys.device == self.low.device
            ):
                raise ValueError("Invalid internal expert slots")
        out = self._output(x, n)
        tiled = n > 128 and keys.size(1) == 33
        family = self._family
        if type(vector_input) is not bool:
            raise TypeError("Expected a boolean activation layout")
        if vector_input:
            if not (
                n in (2048, 4096, 8192)
                and tiled
                and family == "exp"
                and x.data_ptr() % 16 == 0
            ):
                raise ValueError(
                    "Expected aligned wide inputs and unpaired 32-slot BF16 jobs"
                )
            family = "vector_tiled"
            warps = 2
        elif broad:
            family = "broad"
            warps = 2 if self.suffix == "up" else 4
        elif tiled:
            family = "vzip_tiled" if self.vectorized else "tiled"
            warps = 8 if self.vectorized else 4
        elif self.vectorized:
            warps = 8
        elif self.paired:
            warps = 2 if self.suffix == "up" else 4
        else:
            warps = 4 if self.suffix == "up" else 8
        _, functions, launch = self.binding
        name = f"{family}_{self.suffix}"
        if n > 128 and _CAPTURING.get():
            front._hit("capture_" + name)
        launch(
            functions[name],
            out.size(1) // (16 * warps),
            warps * 32,
            x,
            self.low,
            self.high,
            self.literals,
            keys,
            out,
            rows=keys.size(0) if tiled or broad else n,
        )
        return out

    def grouped(self, x, plan, *, clear=False):
        offsets, jobs, sizes, short, long = plan
        if short != 32 or long != 64 or sizes[6] != x.size(0):
            raise ValueError("Expected the private GB10 grouped prefill plan")
        if self.shape[0] < 256 and offsets[self.shape[0] - 1].item() != sizes[6]:
            raise ValueError("Grouped route outside the test table")
        out = self._output(x, x.size(0))
        if clear:
            out.zero_()
        _, functions, launch = self.binding
        shift = int(self.suffix == "down")
        if self.paired:
            short_warps, mid_warps, long_warps = (8, 8, 2) if shift else (4, 4, 2)
        else:
            short_warps, mid_warps, long_warps = (4 if shift else 2, 8, 1)
        for job, size, warps in (
            (0, "one", 8),
            (1, "short", short_warps),
            (2 + shift, "mid", mid_warps),
            (4 + shift, "long", long_warps),
        ):
            if sizes[job]:
                name = f"{self._family}_{size}_{self.suffix}"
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
def _check(context, device, paired, vectorized):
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
        weights = Exponents(raw, binding, paired=paired, vectorized=vectorized)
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


def qualify(device, *, paired=False, vectorized=False):
    from cuda.bindings import driver as cu

    from . import front

    if front.qualify(device) is None:
        raise RuntimeError("Rust experts require the qualified GB10 runtime")
    status, ctx = cu.cuCtxGetCurrent()
    if status != cu.CUresult.CUDA_SUCCESS or not int(ctx):
        raise RuntimeError("Missing GB10 context")
    return _check(int(ctx), device, paired or vectorized, vectorized)


@cache
@torch.inference_mode()
def _check_vector_jobs(context, device):
    """Check all 1/2/4-fragment paths once, outside capture and inference."""
    from . import front, ranked_routes

    binding = (*front._functions(context, device.index), front._launch)
    rng = torch.Generator(device=device).manual_seed(281)

    def sample(*shape):
        return (
            torch.randn(*shape, device=device, dtype=torch.bfloat16, generator=rng)
            * 0.0625
        )

    ids = torch.arange(8, device=device).repeat(256, 1)
    for j, count in enumerate((1, 8, 9, 16, 17, 24, 31, 32)):
        ids[:count, j] = 8 + j
    up = sample(256, 2048)
    jobs, vectors = ranked_routes._project(binding, ids, up)
    for m, k in Tiles.shapes:
        raw = sample(16, m, k)
        raw[::2, 0].zero_()
        raw[1::2, 0].fill_(-0.0)
        raw[::3, 2:6] *= 2.0**-125
        w = Exponents(raw, binding)
        if k == 2048:
            x, packed = up, vectors
        else:
            x = sample(2048, k)
            packed = x.view(-1, 4, 4, 2).transpose(1, 2).contiguous().view_as(x)
        result = w.project(packed, ids, mapped=jobs, vector_input=True)
        usual = w.project(x, ids, mapped=jobs)
        if not torch.equal(result.view(torch.int16), usual.view(torch.int16)):
            raise RuntimeError("Vector tiles changed wide BF16 expert outputs")
        # The ordinary top-eight decoder, including both hot and cold IDs.
        for i in (0, 255):
            rows = (
                x[i : i + 1].expand(8, k).contiguous()
                if k == 2048
                else x[8 * i : 8 * i + 8]
            )
            expected = torch.bmm(
                raw.index_select(0, ids[i]), rows.unsqueeze(-1)
            ).squeeze(-1)
            if not torch.equal(
                result[8 * i : 8 * i + 8].view(torch.int16), expected.view(torch.int16)
            ):
                raise RuntimeError("Vector tiles disagree with BF16 decode BMM")
