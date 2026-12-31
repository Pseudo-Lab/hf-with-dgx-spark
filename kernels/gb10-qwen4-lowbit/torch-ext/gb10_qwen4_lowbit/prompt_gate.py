"""Finite shape domain for the 32-column DeltaNet coefficients on GB10.

Use only with immutable inference tensors and the pinned cuBLAS configuration.
The lookup variant owns the rounded values for every possible BF16 code. It
does not retain prompts, activations, reference products or model outputs.
"""

from functools import cache

import torch
import torch.nn.functional as F

from . import checks, front


def _tiles(sizes):
    if not (
        1 <= len(sizes) <= 16 and all(type(n) is int and 33 <= n <= 128 for n in sizes)
    ):
        raise ValueError("Use 1..16 fresh prompts of 33..128 tokens")
    out = []
    begin = 0
    for n in sizes:
        # Eight K partitions permit twice as many columns in one CTA.
        wide = n >= 115
        swapped = 49 <= n <= 64 or 115 <= n <= 120
        for k in range(0, n, 16):
            for col in range(1 if wide else 2):
                out.append(
                    begin + k
                    | min(16, n - k) << 11
                    | wide << 16
                    | col << 17
                    | swapped << 18
                )
        begin += n
    return out


def _valid(x, shape, device, dtype=torch.bfloat16):
    return (
        isinstance(x, torch.Tensor)
        and x.shape == shape
        and x.dtype == dtype
        and x.device == device
        and x.layout == torch.strided
        and not x.is_neg()
        and not x.requires_grad
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
    )


def _decay(log, bias, values):
    table = -log.float().exp()[:, None] * F.softplus(
        values.float()[None, :] + bias[:, None]
    )
    return table.contiguous()


def _domain(device):
    return (
        torch.arange(65536, device=device, dtype=torch.int32)
        .short()
        .view(torch.bfloat16)
    )


def _identity(x):
    return (id(x), x.data_ptr(), None if x.is_inference() else x._version)


def _compact(log, bias, samples):
    """10240 FP32 words per channel, including two constants and alignment."""
    # At most half an ulp at the smallest allowed offset. The exact
    # boundary is a tie to its even power of two.
    if not bool(
        (
            torch.isfinite(log)
            & (log.abs() <= 16)
            & (bias.abs() >= 2.0**-6)
            & (bias.abs() <= 16)
        ).all()
    ):
        raise ValueError("Outside the checked DeltaNet coefficient range")
    domain = torch.cat(
        [
            samples[i : i + n]
            for i, n in ((0x3000, 4864), (0xB000, 4864), (0x7F80, 128), (0xFF80, 128))
        ]
    )
    dst = log.new_zeros((32, 10240), dtype=torch.float32)
    dst[:, :9984] = _decay(log, bias, domain)
    dst[:, 9984] = -log.float().exp()
    dst[:, 9985] = bias
    return dst


class Rates:
    """Flatten the two pointwise epilogues over all possible BF16 codes."""

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, log, bias, *, shared=None, compact=False):
        device = log.device
        if not (
            checks.supported(device)
            and not torch.cuda.is_current_stream_capturing()
            and type(compact) is bool
            and all(
                t.dtype in (torch.bfloat16, torch.float32)
                and _valid(t, (32,), device, t.dtype)
                for t in (log, bias)
            )
            and (shared is None or _valid(shared, (65536,), device))
        ):
            raise ValueError("Expected two immutable GB10 channel vectors")
        self.source = (_identity(log), _identity(bias))
        self.owners = log, bias
        values = _domain(device)
        self.scale = values.sigmoid() if shared is None else shared
        self.compact = compact
        self.decay = (_compact if compact else _decay)(log, bias, values)
        self._ids = (_identity(self.decay), _identity(self.scale))

    def check(self, log, bias):
        if self.source != (_identity(log), _identity(bias)) or self._ids != (
            _identity(self.decay),
            _identity(self.scale),
        ):
            raise ValueError("Stale DeltaNet coefficients")


class Plan:
    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, sizes, device):
        self.sizes = tuple(sizes)
        data = _tiles(self.sizes)
        if not checks.supported(device) or torch.cuda.is_current_stream_capturing():
            raise ValueError("Build the DeltaNet schedule outside GB10 capture")
        self.device = device
        self.tokens = sum(self.sizes)
        self.rows = len(data)
        self.work = torch.tensor(
            data, device="cpu", dtype=torch.int32, pin_memory=True
        ).to(device, non_blocking=True)
        self._id = _identity(self.work)

    def apply(self, binding, x, a, b, rates=None):
        dev = self.device
        if not (
            checks.supported(dev)
            and _valid(x, (1, self.tokens, 2048), dev)
            and _valid(a, (32, 2048), dev)
            and _valid(b, (32, 2048), dev)
            and _valid(self.work, (self.rows,), dev, torch.int32)
            and self._id == _identity(self.work)
            and (
                rates is None
                or type(rates) is Rates
                and _valid(
                    rates.decay,
                    (32, 10240 if rates.compact else 65536),
                    dev,
                    torch.float32,
                )
                and _valid(rates.scale, (65536,), dev)
            )
        ):
            raise ValueError("Expected an aligned GB10 projection and its own plan")
        shape = (1, self.tokens, 32)
        if rates is not None:
            rates.check(*rates.owners)
            name = "prompt_decay" if rates.compact else "prompt_rates"
            y = x.new_empty(shape, dtype=torch.float32)
            tables = rates.decay, rates.scale
        else:
            name = "prompt_gate"
            y = x.new_empty(shape)
            tables = ()
        z = x.new_empty(shape)
        _, functions, launch = binding
        front._hit(name)
        launch(
            functions[name],
            2,
            512,
            x,
            a,
            b,
            self.work,
            y,
            z,
            *tables,
            rows=self.rows,
            control=self.tokens,
        )
        return y, z


def _native(x, a, b, sizes):
    pieces = x.split(sizes, dim=1)
    return tuple(torch.cat([F.linear(v, w) for v in pieces], dim=1) for w in (a, b))


def _same(actual, expected):
    if any(
        a.dtype != b.dtype
        or a.shape != b.shape
        or not torch.equal(a.view(torch.uint8), b.view(torch.uint8))
        for a, b in zip(actual, expected, strict=True)
    ):
        raise RuntimeError("GB10 coefficient reduction changed")


@cache
def _check(context, index):
    device = torch.device("cuda", index)
    binding = front.qualify(device)
    if not binding:
        raise RuntimeError("Expected a qualified GB10 before gate capture")
    rng = torch.Generator(device=device).manual_seed(741)

    def sample(n):
        return torch.randn(n, 2048, device=device, dtype=torch.bfloat16, generator=rng)

    a, b = sample(32), sample(32)
    a[::7, ::3] *= 2**-119
    b[:, ::31] *= 256
    # Cancellation witnesses distinguish all three merge orders. The last
    # two columns separate eight versus sixteen K partitions. Tiny random
    # differences alone rarely exercise these exact geometry boundaries.
    h = 2.0**40
    u, v = torch.zeros_like(a), torch.zeros_like(b)
    u[:, ::64], u[:, 16::64], u[:, 32::64] = h, -h, 1
    v[:, ::64], v[:, 16::64], v[:, 32::64] = h, 1, -h
    u[-2:].zero_()
    u[-2:, 0], u[-2:, 64], u[-2:, 512] = h, 1, -h
    for base in range(33, 129, 16):
        sizes = list(range(base, base + 16))
        work = Plan(sizes, device)
        x = sample(sum(sizes))[None]
        fixed = torch.ones_like(x)
        _same(work.apply(binding, fixed, u, v), _native(fixed, u, v, sizes))
        x[:, ::127] = 0
        x[:, :, ::37] *= 1024
        _same(work.apply(binding, x, a, b), _native(x, a, b, sizes))
    return binding


def qualify(device):
    from cuda.bindings import driver as cu

    if not checks.supported(device) or torch.cuda.is_current_stream_capturing():
        raise ValueError("Qualify the pinned GB10 before CUDA graph capture")
    status, ctx = cu.cuCtxGetCurrent()
    if status != cu.CUresult.CUDA_SUCCESS or not int(ctx):
        raise RuntimeError("Missing CUDA context")
    return _check(int(ctx), device.index)


def _audit(binding, rates):
    """Development check, outside qualification and every timed execution."""
    rates.check(*rates.owners)
    dev = rates.decay.device
    if not (
        checks.supported(dev)
        and rates.compact
        and _valid(rates.decay, (32, 10240), dev, torch.float32)
    ):
        raise ValueError("Use a compact GB10 table")
    _, functions, launch = binding
    actual = rates.decay.new_empty((32, 65536))
    launch(functions["prompt_decay_all"], 8192, 256, rates.decay, actual)
    log, bias = rates.owners
    expected = -log.float().exp() * F.softplus(_domain(dev).float()[:, None] + bias)
    _same((actual,), (expected.T.contiguous(),))
    return actual.numel()
