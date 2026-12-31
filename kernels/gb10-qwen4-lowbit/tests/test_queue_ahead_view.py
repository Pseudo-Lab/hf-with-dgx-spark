"""Check exact percentile replay and reject invalid queue chart data."""

from copy import deepcopy

import pytest

import queue_ahead_view as view


def source():
    return view.START + "[]" + view.END


def test_template():
    expected = view.START + '\n{"0":[[1,2,4]]}\n' + view.END
    assert view.render(source(), {"0": [[1, 2, 4]]}) == expected
    for row in ("", source() * 2, view.START):
        with pytest.raises(ValueError):
            view.render(row, {})


@pytest.fixture
def docs():
    root = view.queue.OUT
    if not (root / "channel4.json").exists():
        pytest.skip("Requires the archived queue data")
    return view.ev.read(root / "channel4.json"), view.ev.read(root / "summary.json")


def test_replay(docs):
    rows = view.records(*docs)
    assert {k: len(t) for k, t in rows.items()} == {"0": 900, "8": 900, "256": 900}
    original = view.TARGET.read_text()
    assert view.render(original, rows) == original


def test_changed_row(docs):
    raw, summary = docs
    altered = deepcopy(raw)
    altered["runs"][2]["tasks"]["math"]["items"][0]["first_ns"] = 0
    with pytest.raises(ValueError):
        view.records(altered, summary)
    summary["8"]["gap_p95_ms"] += 1
    with pytest.raises(ValueError, match="Stale"):
        view.records(raw, summary)
