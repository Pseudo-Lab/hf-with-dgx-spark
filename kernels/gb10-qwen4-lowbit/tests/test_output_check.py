"""Probe the single-position study invariants without the GPU."""

from collections import Counter

import pytest

import output_check as c


def test_balanced_schedule():
    rows = c.schedule()
    assert len(rows) == 20
    assert all(a == b[::-1] for a, b in zip(rows[::2], rows[1::2], strict=True))
    for order in rows:
        assert set(order) == set(c.MODES)
    for slot in zip(*rows, strict=True):
        assert Counter(slot) == dict.fromkeys(c.MODES, 4)


@pytest.fixture()
def record(monkeypatch):
    monkeypatch.setattr(c.retrieval_check, "provenance", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        c.ev,
        "read",
        lambda path: {
            "groups": {
                name: {"layers": [layers[0]], "source": {name: ["1" * 64]}}
                for _, name, layers in c.GROUPS.values()
            }
        },
    )
    groups = {}
    for tag, (_, _, layers) in c.GROUPS.items():
        hashes = ["1" * 64] * len(layers)
        checksum = c.ev.fingerprint(hashes)
        groups[tag] = {
            "layers": layers.copy(),
            "source": hashes,
            "input": "2" * 64,
            "expected": "3" * 64,
            "after": dict.fromkeys(c.MODES, "3" * 64),
            "ms": {k: [2.0 if k == "old2" else 1.0] * 20 for k in c.MODES},
            "shared": checksum,
            "prior": checksum,
        }
    return {"order": c.schedule(), "replays": 4, "warmup": 10, "groups": groups}


def test_summary(record):
    rows = c.tiles(record, None, git=False).splitlines()
    assert len(rows) == 3
    assert rows[1].startswith("out_proj,30,")
    assert rows[2].startswith("o_proj,10,")
    assert all(r.endswith(",2.0,20,1.0,0") for r in rows[1:])


@pytest.mark.parametrize(
    "failure", ["source", "after", "order", "layers", "ms", "input", "shared", "prior"]
)
def test_drift(record, failure):
    d = record["groups"]["linear"]
    if failure == "source":
        d["source"][0] = "9" * 64
    elif failure == "after":
        d["after"]["old2"] = "9" * 64
    elif failure == "order":
        record["order"].reverse()
        record["order"][0].pop()
    elif failure == "layers":
        d["layers"].reverse()
    elif failure == "ms":
        d["ms"]["share8"][7] = float("nan")
    else:
        d[failure] = "bad"
    with pytest.raises(ValueError):
        c.tiles(record, None, git=False)
