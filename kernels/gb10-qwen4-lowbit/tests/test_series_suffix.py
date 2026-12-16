"""Decimal-pattern proposals have no access to prompts or model logits."""

import importlib
import sys

import pytest

import dash_check as check


def engine(kernel):
    return importlib.import_module(kernel.__name__ + ".wide_suffix")


def digits(v, pad=1):
    return [15 + int(digit) for digit in str(v).zfill(pad)]


def row(k, pad=1):
    return [404, 405, *digits(k, pad), 88, 90, 1001, 500, 402, 481, 600, 707]


@pytest.mark.parametrize(
    "v,delta,pad", [(94, 1, 1), (95, 2, 4), (9996, 1, 2), (110, -1, 1), (8990, -64, 6)]
)
def test_all_offsets_and_digit_carries(kernel, v, delta, pad):
    propose = engine(kernel).counters
    ids = [token for i in range(35) for token in row(v + i * delta, pad)]
    for index in range(55, len(ids) - 15):
        assert propose(ids[:index]) == tuple(ids[index : index + 15])


def test_two_different_steps_and_fixed_number(kernel):
    ids = []
    for j in range(12):
        ids += [
            93,
            *digits(99 + j),
            401,
            200,
            *digits(20 - j),
            203,
            *digits(300),
            405,
            413,
        ]
    for i in range(50, len(ids) - 15):
        assert engine(kernel).counters(ids[:i]) == tuple(ids[i : i + 15])


def test_reject_unfinished_and_out_of_range_fields(kernel):
    propose = engine(kernel).counters
    assert not propose(row(0)[:6] * 3)
    for data in (
        row(10) * 5,
        row(100) + row(250),
        row(1) + row(0) + [404, 405],
        row(999999998) + row(999999999) + [404, 405],
        row(100) + row(101) + [404, 405, *digits(11)],
        row(125) + row(126) + [404, 405, *digits(1111111111)],
        row(500) + [*row(501)[:-1], 311],
        [100] * 260,
    ):
        assert not propose(data)


def test_series_priority_budget_and_reset(kernel):
    api = engine(kernel)
    seq = row(98) + row(99) + row(100)
    policy = api.SeriesSuffix()
    assert policy.continuation(seq, 15) == tuple((row(101) + row(102))[:15])
    assert policy.series
    for budget in (14, 7, 4, 3, 0):
        assert policy.continuation(seq, budget) == api.WideSuffix().continuation(
            seq, budget
        )
        assert not policy.series


def test_trial_and_counts():
    assert check.order(False, wide=True, series=True) == [
        "wide",
        "series",
        "series",
        "wide",
        "series",
        "wide",
        "wide",
        "series",
    ]
    for native, wide in ((True, True), (False, False)):
        with pytest.raises(ValueError):
            check.order(native, wide=wide, series=True)
    trace = [[7, 7, 7, 0]] * 3 + [[15, 15, 15, 14]]
    assert check.events(trace, 41, 41, "series")["copied_matches"] == 14
    with pytest.raises(ValueError):
        check.events(trace, 41, 41, "reuse")


@pytest.mark.parametrize(
    "flags", [[], ["--mtp-wide"], ["--rust-mtp7", "--capacity", "32768"]]
)
def test_series_requires_prepared_wide_verification(monkeypatch, flags):
    import generate

    monkeypatch.setattr(
        sys, "argv", ["generate.py", "not-a-model", "--series-suffix", *flags, "prompt"]
    )
    with pytest.raises(SystemExit) as exc:
        generate.main()
    assert exc.value.code == 2
