"""Check page diagnostics without reading a real file mapping or using CUDA."""

import pytest

import synthetic_pages_check as check


def test_schedule():
    for r in range(16):
        s = "SPTF"[r % 4 :] + "SPTF"[: r % 4]
        assert check.ARMS[r % 8] == (s if r // 4 % 2 == 0 else s[::-1])


@pytest.mark.parametrize(
    "name,value",
    [
        ("pages", 1),
        ("pages", 3),
        ("words", 64),
        ("prior", 63),
        ("pieces", 4),
        ("complete", 0),
        ("locations", [[0, 1, 1], [13568, 64, 63]]),
        ("locations", [[0, 1, 0], [13570, 64, 64]]),
        ("bytes", "unexpected"),
    ],
)
def test_bad_counts(name, value):
    size = 64 << 20
    check.counts(check.INJECTED, size)
    check.counts(check.ZERO, size)
    with pytest.raises(ValueError):
        check.counts({**check.INJECTED, name: value}, size)


def test_partial_location_log():
    size = 64 << 20
    d = {
        "pages": 3,
        "words": 33,
        "prior": 0,
        "pieces": 33,
        "complete": 0,
        "locations": [[256 * i, 1, 0] for i in range(32)],
    }
    check.counts(d, size)
    d["complete"] = 1
    with pytest.raises(ValueError):
        check.counts(d, size)
    d["words"] = 96
    check.counts(d, size)
    d["prior"] = 65
    with pytest.raises(ValueError):
        check.counts(d, size)
