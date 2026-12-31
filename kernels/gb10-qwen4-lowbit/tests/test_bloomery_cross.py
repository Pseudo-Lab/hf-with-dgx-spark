"""Natural-length counterfactuals must not silently diverge from the one-token control."""

import pytest

import bloomery_cross as x


def test_count_late_changes():
    panel = [
        {"task": "en", "was": idx != 2, "ok": idx != 1, "p": p}
        for idx, p in enumerate((0, 1, 15))
    ]
    d = x.summarize_pairs(panel, "all")
    assert d["same"] == d["later"] == d["first"] == 1
    assert d["gained"] == d["lost"] == d["lost_at_first"] == 1
    assert d["gained_at_first"] == 0 and d["last_change"] == 15


def partition(p, *, repeat=True, same=False, group="00"):
    a = {
        "task": "ko",
        "subject": "arithmetic",
        "row": 2,
        "ids_sha256": "f" * 64,
        "output_sha256": "0" * 64,
        "length": 3,
        "correct": True,
        "last_number": True,
        "tagged": True,
        "eos": True,
        "total_ms": 1.0,
    }
    b = {**a, "output_sha256": a["output_sha256"] if same else "1" * 64}
    return x.partition([a], [b], [p], [group], 0, 1, [True], [repeat])


@pytest.mark.parametrize("p", [-1, False, 4, 1.0, 0, 1])
def test_bad_position(p):
    with pytest.raises(ValueError, match="divergence"):
        partition(p)


def test_interactions():
    assert partition(0, same=True)
    assert partition(3)
    assert partition(1, group="01")
    assert partition(1, repeat=False)
    with pytest.raises(ValueError):
        partition(3, same=True)
    with pytest.raises(ValueError):
        partition(2, group="01")
    with pytest.raises(ValueError):
        partition(0, same=True, group="01")


def test_contrasts():
    assert set(x.ORDER) == set(x.first.CASES)
    assert len(set(x.PAIRS)) == 9
    assert all(a != b for a, b in x.PAIRS)
    assert set(sum(x.PAIRS, ())) == set(x.first.COLUMNS)
    assert all(("base-" + k, "df-" + k) in x.PAIRS for k in ("step", "batch"))
    assert all((k + "-batch", k + "-step") in x.PAIRS for k in ("base", "df"))
