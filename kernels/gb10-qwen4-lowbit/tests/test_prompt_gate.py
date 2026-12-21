"""Respect every cuBLAS row-count boundary and inspect both outputs after replay."""

from importlib import import_module

import pytest
import torch
import torch.nn.functional as F


def mod(gb10):
    return import_module(gb10.__name__ + ".prompt_gate")


def sample(*s):
    return torch.randn(*s, device="cuda", dtype=torch.bfloat16)


def test_descriptors(kernel):
    pg = mod(kernel)
    for bad in ([], [32], [33.0], [True], [129], [128] * 17):
        with pytest.raises(ValueError):
            pg._tiles(bad)
    for sizes in ([128] * 16, [33] * 16, [33, 56, 72, 96, 115, 120, 121, 128]):
        pairs = set()
        for d in pg._tiles(sizes):
            begin = d & 2047
            alive = (d >> 11) & 31
            width = 32 if (d >> 16) & 1 else 16
            first = ((d >> 17) & 1) * 16
            assert 1 <= alive <= 16 and first + width <= 32
            for i in range(begin, begin + alive):
                for j in range(first, first + width):
                    assert (i, j) not in pairs
                    pairs.add((i, j))
        assert pairs == {(i, j) for i in range(sum(sizes)) for j in range(32)}


def params():
    base = sample(32).abs().clamp_(min=2**-6, max=16)
    base[1::2] *= -1
    base[:4] = sample(4).new_tensor([16, -16, 2**-6, -(2**-6)])
    log = sample(32)
    log[0] = 16
    log[1] = -16
    return log, base


def rates(log, bias, a, b):
    return -log.float().exp() * F.softplus(a.float() + bias), b.sigmoid()


def test_table(gb10, same):
    pg = mod(gb10)
    log, bias = params()
    dev = log.device
    binding = pg.front.qualify(dev)
    for dtype in (torch.bfloat16, torch.float32):
        x, y = log.to(dtype), bias.to(dtype)
        full = pg.Rates(x, y)
        tight = pg.Rates(x, y, compact=True, shared=full.scale)
        assert full.scale is tight.scale and tight.decay.nbytes == 32 * 10240 * 4
        assert pg._audit(binding, tight) == 32 * 65536
        same(
            full.decay,
            (-x.float().exp() * F.softplus(pg._domain(dev)[:, None].float() + y)).T,
        )
        same(
            full.scale,
            torch.arange(65536, device=dev).short().view(torch.bfloat16).sigmoid(),
        )
    for bad in (0.0, 2**-7, 17.0, torch.inf, torch.nan):
        with pytest.raises(ValueError):
            pg.Rates(log, torch.full_like(bias, bad), compact=True)
    for bad in (17.0, torch.inf, torch.nan):
        with pytest.raises(ValueError):
            pg.Rates(torch.full_like(log, bad), bias, compact=True)


def _all(same, out, expected):
    for got, want in zip(out, expected, strict=True):
        same(got, want)


@pytest.mark.parametrize("base", range(33, 129, 16))
def test_all_lengths(gb10, same, base):
    pg = mod(gb10)
    log, bias = params()
    binding = pg.qualify(log.device)
    sizes = tuple(range(base, base + 16))
    schedule = pg.Plan(sizes, log.device)
    full = pg.Rates(log, bias)
    small = pg.Rates(log, bias, compact=True, shared=full.scale)
    for i in range(6):
        x = sample(1, sum(sizes), 2048)
        a, b = sample(32, 2048), sample(32, 2048)
        if i == 1:
            x[:, :, ::31] *= 512
            a[::4] *= 64
            b[::5] *= 2.0**-34
        if i == 2:
            x[:, ::7] *= 2.0**-124
            x[:, 1::7] = 0
            x[:, 3::7, ::2] = -0.0
            a[:, 2::7] *= 2.0**-126
        if i == 3:
            x[:, :, 3::32] = x[:, :, ::32]
            a[:, 3::32] = -a[:, ::32]
            x[:, :, ::16] *= 65536
            x[:, :, 3::32] *= 65536
        if i == 4:
            x[:, :, ::4] = 0
            x[:, :, 1::4] *= 2.0**64
            a[:, 1::4] *= 2.0**-64
        if i == 5:
            x[:, ::9] *= 2.0**55
            b[:, ::17] *= 2.0**68
            x[:, 2::211, 0] = torch.inf
            x[:, 5::211, 3] = torch.nan
        gold = pg._native(x, a, b, sizes)
        expected = rates(log, bias, *gold)
        with pg.front.observe() as hits:
            _all(same, schedule.apply(binding, x, a, b), gold)
            _all(same, schedule.apply(binding, x, a, b, full), expected)
            _all(same, schedule.apply(binding, x, a, b, small), expected)
        for key in ("prompt_gate", "prompt_rates", "prompt_decay"):
            assert hits.count(key) == 1


def test_schedule_guards(gb10):
    pg = mod(gb10)
    x, a, b = sample(1, 111, 2048), sample(32, 2048), sample(32, 2048)
    dev = x.device
    binding = pg.front.qualify(dev)
    plan = pg.Plan((48, 63), dev)
    log, bias = params()
    small = pg.Rates(log, bias, compact=True)
    for args in (
        (x.float(), a, b),
        (x, a[:31], b),
        (x, a, b.t()),
        (x[:, :110], a, b),
        (x, a, b, True),
        (x, a, b, 1),
        (x, a, sample(2048 * 32 + 1)[1:].view_as(b)),
    ):
        with pytest.raises(ValueError):
            plan.apply(binding, *args)
    with pytest.raises(ValueError):
        small.check(log.clone(), bias)
    small.decay.zero_()
    with pytest.raises(ValueError):
        plan.apply(binding, x, a, b, small)
    with pytest.raises(ValueError):
        pg.Rates(log, bias, compact=1)
    with pytest.raises(ValueError):
        pg.Rates(log, bias, shared=sample(2))
    plan.work.add_(1)
    with pytest.raises(ValueError):
        plan.apply(binding, x, a, b)


@pytest.mark.parametrize(
    "sizes", [(33, 48, 49, 64, 65, 114, 115, 120, 121, 128), (128,) * 16]
)
def test_replay(gb10, same, sizes):
    pg = mod(gb10)
    log, bias = params()
    plan = pg.Plan(sizes, log.device)
    binding = pg.front.qualify(log.device)
    x = sample(1, sum(sizes), 2048)
    a, b = sample(32, 2048), sample(32, 2048)
    big = pg.Rates(log, bias)
    small = pg.Rates(log, bias, compact=True, shared=big.scale)

    def fn():
        return tuple(
            plan.apply(binding, x, a, b, table) for table in (None, big, small)
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(2):
            fn()
        graph = torch.cuda.CUDAGraph()
        mark = pg.checks._CAPTURING.set(True)
        try:
            with torch.cuda.graph(graph, stream=stream):
                result = fn()
        finally:
            pg.checks._CAPTURING.reset(mark)
        for i in range(4):
            x.normal_()
            a.normal_()
            b.normal_()
            x[:, i::31] *= 2 ** (i * 3)
            x[:, 4::31] = 0
            fresh = pg._native(x, a, b, sizes)
            final = rates(log, bias, *fresh)
            for pair in result:
                for t in pair:
                    t.view(torch.uint8).fill_(255)
            graph.replay()
            for pair, want in zip(result, (fresh, final, final), strict=True):
                _all(same, pair, want)
    torch.cuda.current_stream().wait_stream(stream)
