"""Exercise the paired controls, route grid bounds and transfer counts."""

import pytest

import device_jobs_check as c


def sample():
    return {
        "name": "short",
        "limits": [256, 196, 24, 23, 9, 12, 392, 8192],
        "barriers": [40 if k != "device" else 1 for k in c.prior.order(0, c.METHODS)],
        "jobs": [[0, 196, 0, 0, 0, 0, 392, 2] for _ in range(40)],
    }


def test_order():
    row = sample()
    assert len(row["barriers"]) == 18 and row["barriers"].count(1) == 6
    c.check_launch(row, 49)


@pytest.mark.parametrize("field", ["limits", "jobs", "barriers"])
def test_edited(field):
    row = sample()
    if field == "jobs":
        row["jobs"][17][1] += 1
    else:
        row[field][-1] += 1
    with pytest.raises(ValueError):
        c.check_launch(row, 49)


def test_old_build():
    prior = {"commit": c.PREVIOUS, "dirty": False}
    old = {"kernel": prior, "kernel-builder": {"commit": "a" * 40, "dirty": False}}
    doc = {
        "previous": old,
        "build": {
            c.ev.HERE.name: {**old, "kernel": {"commit": "e" * 40, "dirty": False}}
        },
    }
    c.builds(doc)
    prior["dirty"] = True
    with pytest.raises(ValueError):
        c.builds(doc)
