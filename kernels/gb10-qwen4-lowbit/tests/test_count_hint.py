"""Count hints only choose a prefix of an already valid draft."""

from importlib import import_module

import pytest


def digits(n):
    return [15 + int(c) for c in str(n)]


def rows(start, stop):
    return [
        x
        for i in range(start, stop)
        for x in (*digits(i), 101, 102, 103, 104, 105, 106, 107, 108, 109)
    ]


def test_bounded_hint(kernel):
    w = import_module(kernel.__name__ + ".wide_suffix")
    assert w._count_hint([*digits(6), 100, *digits(70), 108]) == 70
    assert w._count_hint([*digits(40000), 100, *digits(203)]) is None
    assert w._count_hint([24] * 5000 + [102]) is None
    for n in (16, 97, 113, 32768):
        assert w._count_hint([99, *digits(n), 99]) == n


@pytest.mark.parametrize("start", [0, 1, 9, 88, 990, 9986])
def test_never_rewrites_or_stops(kernel, start):
    w = import_module(kernel.__name__ + ".wide_suffix")
    ids = rows(start, start + 50)
    proposal = tuple(rows(start + 50, start + 110)[:511])
    for count in (None, 20, 50, 51, 57, 69, 83, 1000):
        got = w._limit_cycle(ids, proposal, count)
        assert len(got) in (15, 31, 63, 127, 255, 511)
        assert got == proposal[: len(got)]
        if count in (None, 20, 50, 1000):
            assert got == proposal
        if count == 57:
            assert len(got) == 127
    assert w._limit_cycle(ids, proposal[:31], 57) == proposal[:31]


def test_two_candidate_boundaries(kernel):
    w = import_module(kernel.__name__ + ".wide_suffix")
    ids = rows(0, 40)
    proposal = (rows(40, 64) * 2)[:511]
    assert len(proposal) == 511
    assert w._limit_cycle(ids, proposal, 45) == proposal


def test_per_request(kernel):
    w = import_module(kernel.__name__ + ".wide_suffix")
    a, b = w.SeriesSuffix(), w.SeriesSuffix()
    for x in (a, b):
        x.cycle_width = 512
        x.octet = x.periodic = True
    ids = rows(1, 51)
    log = []
    a.hint([*digits(57), 100], log)
    short = a.continuation(ids, 511)
    long = b.continuation(ids, 511)
    assert len(long) == 511 and len(short) == 127 and long[:127] == short
    assert log == [(len(ids), 512, 128)] and b.count is None
