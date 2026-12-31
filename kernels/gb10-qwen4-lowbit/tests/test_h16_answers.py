"""Use archived, bit-checked BF16 responses to unit-test the unscreened audit."""

import pytest

import h16_answers_check as h


@pytest.fixture
def rows():
    folder = h.ev.OUT.parent
    data = h.ev.read(folder / "attn-proj-evaluation" / "rust.json")
    labels = h.ev.read(folder / "holdout" / "reference.json")["results"]
    return data, labels


def test_screening_guard(rows):
    data, labels = rows
    original = h.rust.detail(data, labels, wide=True)
    with pytest.raises(ValueError, match="output rows"):
        h.rust.detail(data, labels, wide=True, screened=False)
    for row in data["timed"]:
        row["projected"] = 0
    assert original == h.rust.detail(data, labels, wide=True, screened=False)
    with pytest.raises(ValueError, match="output rows"):
        h.rust.detail(data, labels, wide=True)


@pytest.mark.parametrize(
    "group, key, value",
    [
        ("full", "logits_sha256", "0" * 64),
        ("full", "output_tokens", 0),
        ("timed", "ids_sha256", "1" * 64),
        ("timed", "last_ns", 1),
        ("timed", "drafted", [[1, 7, 9999]]),
        ("timed", "matched", []),
        ("timed", "single_steps", 12),
    ],
)
def test_neither_pass_can_drop_a_check(rows, group, key, value):
    data, labels = rows
    for row in data["timed"]:
        row["projected"] = 0
    data[group][-1][key] = value
    with pytest.raises(ValueError):
        h.rust.detail(data, labels, wide=True, screened=False)


def w3():
    return {
        "method": "T",
        "profile": "ring-mid",
        "calls": [],
        "draft_bytes": h.expert_check.draft_bytes(h.expert_check.PACK),
        "load_s": 10.0,
        "prepare_s": 2.0,
        "draft_s": 1.0,
        "capture_s": 9.0,
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("method", "D"),
        ("profile", "parity-h16"),
        ("calls", ["ph_up", "ph_down"] * 40),
        ("draft_bytes", 0),
        ("prepare_s", float("inf")),
        ("draft_s", 0),
    ],
)
def test_trellis_path(field, value):
    record = w3()
    h.projections(record)
    with pytest.raises(ValueError):
        h.projections({**record, field: value})


def test_ring_payload():
    storage = h.mma.budgets.storage([[3, 3]] * 40, 128, True, 3, "hybrid", trellis=True)
    row = {
        "profile": h.mma.inv.BASE,
        "storage": storage,
        "model_bytes": storage["model_bytes"] + 280,
    }
    expected = {"model": 24907762936, "experts": 12635668480, "fragments": 80}
    assert h.mma.layout(row, True) == expected
    assert h.mma.layout(row, False) == {**expected, "fragments": 0}
    with pytest.raises(ValueError):
        h.mma.layout({**row, "profile": "parity-h16"}, True)
