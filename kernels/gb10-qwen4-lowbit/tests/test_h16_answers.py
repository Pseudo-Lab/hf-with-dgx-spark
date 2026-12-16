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
