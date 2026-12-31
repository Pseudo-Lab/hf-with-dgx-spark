"""Reject re-signed changes to projection outputs, schedules and input tables."""

import pytest

import evidence as ev
import packed_warp_check as check


def load():
    profile = "ring-mid"
    d = ev.read(check.OUT / f"{profile}.json")
    prior = ev.read(ev.OUT.parent / "packed-tiles" / f"{profile}.json")
    return d, prior, profile


def test_reference():
    d, prior, profile = load()
    times = check.audit(d, prior, profile, {})
    assert len(times) == 14
    assert sum(t["0"]["wins_over_8row"] for t in times.values()) == 0
    assert times["down-32"]["8"]["us"] > 0


@pytest.mark.parametrize(
    "field",
    (
        "input",
        "labels",
        "replay",
        "control",
        "order",
        "cost",
        "size",
        "missing",
        "driver",
        "rev",
    ),
)
def test_changed(field):
    d, prior, profile = load()
    row = d["sweeps"][0]
    if field in ("input", "labels"):
        d["sweeps"][-1][field] = "0" * 64
    elif field == "replay":
        row["outputs"][1] = "0" * 64
    elif field == "control":
        row["outputs"] = ["0" * 64] * 5
    elif field == "order":
        row["times"][1][0] = 2
    elif field == "cost":
        row["times"][-1][1] = 0.0
    elif field == "size":
        row["slots"] = 128
    elif field == "missing":
        row["times"].pop()
    elif field == "driver":
        d["driver"] = "0" * 64
    else:
        d["build"][ev.HERE.name]["kernel"]["dirty"] = True
    d.pop("verified")
    d["verified"] = ev.fingerprint(d)
    with pytest.raises(ValueError):
        check.audit(d, prior, profile, {})
