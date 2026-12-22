"""Long periodic suffixes remain speculative and request-local."""

from importlib import import_module

import pytest


def digits(number, width=1):
    return [15 + int(c) for c in str(number).zfill(width)]


def record(i, variants=5):
    # Distinct lengths and a second unrelated (Boolean-like) alternation.
    return [
        501,
        502,
        *digits(84 + i),
        541,
        542,
        *digits(5000 - 2 * i, 6),
        639,
        *range(702, 703 + i % variants),
        642,
        *digits(173 * i),
        654,
        652,
        765 + i % 2,
        *range(801, 820),
        567,
        *digits(32),
        701,
    ]


@pytest.mark.parametrize("variants", [2, 3, 5])
def test_cycles_all_phases(kernel, variants):
    mod = import_module(kernel.__name__ + ".wide_suffix")
    ids = [t for i in range(82) for t in record(i, variants)]
    for end in range(1370, 2300, 5):
        for budget, width in ((14, 0), (20, 15), (56, 31), (126, 63), (127, 127)):
            assert mod.periodic(ids[:end], budget) == tuple(ids[end : end + width])
    # The bounded 64-field counter cannot see the ten-record cycle.
    if variants == 5:
        assert mod.counters(ids[:2300]) == ()
        obj = mod.SeriesSuffix()
        obj.octet = obj.periodic = True
        assert obj.continuation(ids[:2300], 128) == tuple(ids[2300:2427])
        assert obj.series and obj.from_cycle
        assert not obj.continuation([402] * 6, 127)
        assert not obj.from_cycle


def test_partial_and_guards(kernel):
    mod = import_module(kernel.__name__ + ".wide_suffix")
    common = [655] * 9
    ids = [v for i in range(7, 27) for v in [*common, *digits(i)]]
    assert mod.periodic(ids + common + digits(2), 15)[0] == 15 + 7
    for seq in (
        [],
        common * 10,
        ids + common + digits(4),
        ids + [15] * 10,
        ids + [321, 765, 543],
        [v for i in range(9) for v in [*common, *digits(i * 70000)]],
    ):
        assert not mod.periodic(seq, 127)
    for i in (-1, 0, 12):
        assert not mod.periodic(ids, i)


def test_opt_in(kernel):
    stream = import_module(kernel.__name__ + ".stream")
    runner = stream.Stream.__new__(stream.Stream)
    runner.predictor = kernel.draft.Adaptive.__new__(kernel.draft.Adaptive)
    runner.predictor.depth = 7
    runner.blocks = dict.fromkeys([16, 32, 64, 128])
    options = {"wide": True, "series": True, "double": True, "quad": True}
    with pytest.raises(ValueError, match="Periodic fields"):
        runner.enable_suffix(**options, periodic=True)
    with pytest.raises(ValueError, match="Periodic fields"):
        runner.enable_suffix(**options, octet=True, periodic=1)
    runner.enable_suffix(**options, octet=True, periodic=True)
    assert runner._periodic
    runner.enable_suffix(**options, octet=True)
    assert not runner._periodic


def test_extended_cycles(kernel):
    mod = import_module(kernel.__name__ + ".wide_suffix")
    ids = [t for i in range(88) for t in record(i, 5)]
    short = mod.SeriesSuffix()
    long = mod.SeriesSuffix()
    short.periodic = short.octet = long.periodic = long.octet = True
    long.cycle_width = 256
    for end in range(1850, 2301, 11):
        assert short.continuation(ids[:end], 511) == tuple(ids[end : end + 127])
        for budget, width in ((255, 255), (512, 255), (254, 127), (126, 63), (16, 15)):
            assert long.continuation(ids[:end], budget) == tuple(ids[end : end + width])
            assert long.from_cycle
    for bad in (True, 255, 256.0, 0):
        with pytest.raises(ValueError):
            mod.periodic(ids, 255, cycle_width=bad)


def test_longest_period_and_tail_budget(kernel):
    mod = import_module(kernel.__name__ + ".wide_suffix")
    ids = [t for i in range(160) for t in record(i, 5)]
    long = mod.SeriesSuffix()
    long.periodic = long.octet = True
    long.cycle_width = 512
    for end in range(1850, 2280, 23):
        for budget, width in (
            (4096, 511),
            (511, 511),
            (510, 255),
            (255, 255),
            (252, 127),
            (30, 15),
        ):
            assert long.continuation(ids[:end], budget) == tuple(ids[end : end + width])
            assert long.from_cycle
    long.cycle_width = 1024
    for end in range(2511, 3144, 31):
        for budget, width in (
            (4096, 1023),
            (1023, 1023),
            (1022, 511),
            (511, 511),
            (510, 255),
        ):
            assert long.continuation(ids[:end], budget) == tuple(ids[end : end + width])
            assert long.from_cycle
    for bad in (512.0, 511, 513, 1024.0, 2048, True):
        with pytest.raises(ValueError):
            mod.periodic(ids, 511, cycle_width=bad)
