"""Audit mutations should fail before producing any W2/W3 recovery tables."""

import copy

import pytest

import residual_check as rc


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("spec", rc.cyclic.PARTS)
def test_actual_storage(bits, spec):
    _, m, k = spec
    sizes = rc.sizes(bits, m, k)
    assert sizes["sign"] == sizes["full"] == sizes["walsh"]
    assert sizes["trim"] == sizes["walsh24"]
    assert 8 * sizes["trim"] / m / k < bits + 1
    assert sizes["trim"] < sizes["direct"]
    assert 8 * sizes["full"] / m / k > bits + 1.25


def test_replay_rejects_dropped_rows_mutations_and_reordering():
    part = rc.cyclic.PARTS[0]
    vals = {name: [f"{j:064x}" for j in range(40)] for name in rc.METHODS}
    rows = [
        {
            "part": part[0],
            "bits": 2,
            "layer": i,
            "eager": {k: t[i] for k, t in vals.items()},
        }
        for i in range(40)
    ]
    sample = {
        "part": part[0],
        "bits": 2,
        "tiles": {
            name: list(rc.TRITON[part[0], 2, trim])
            for name, trim in (("triton", False), ("triton24", True))
        },
        "initial": vals,
        "final": copy.deepcopy(vals),
        "us": [[name, 1 if name.startswith("rust") else 2] for name in rc.ORDER],
    }

    def verify(obj, rows=rows):
        return rc.validate_stream(obj, part, 2, rows)

    assert len(rc.ORDER) == 72 and all(
        d["pairs"] == d["wins"] == 12 and d["median_ratio"] == 2 for d in verify(sample)
    )
    with pytest.raises(ValueError):
        verify(sample, rows[:-1])
    for target in ("initial", "final"):
        z = copy.deepcopy(sample)
        z[target]["rust"].reverse()
        with pytest.raises(ValueError):
            verify(z)
    for field in ("drop", "swap", "tile", "nan", "bool"):
        z = copy.deepcopy(sample)
        if field == "drop":
            z["us"].pop()
        elif field == "swap":
            z["us"][:2] = z["us"][:2][::-1]
        elif field == "tile":
            z["tiles"]["triton24"][1] += 64
        elif field == "bool":
            z["us"][0][1] = True
        else:
            z["us"][0][1] = float("nan")
        with pytest.raises(ValueError):
            verify(z)


def test_panel_gate():
    old = rc.ev.read(rc.PRIOR)["rows"][0]
    _, m, k = rc.cyclic.PARTS[0]
    q = old["values"] // 128
    row = {
        key: old[key]
        for key in (
            "layer",
            "expert",
            "bits",
            "values",
            "part",
            "input_sha256",
            "energy",
            "weighted_energy",
        )
    }
    row["stable_sha256"] = old["stable_sha256"][-1]
    h = old["decoded_sha256"][-1]
    row.update(
        prior="0" * 64, methods={}, eager=dict.fromkeys(rc.METHODS, h), panels={}
    )
    for name, size in rc.sizes(2, m, k).items():
        item = {
            "bytes": size,
            "decoded": h,
            "sse": old["sse"][-1],
            "weighted_sse": old["weighted_sse"][-1],
        }
        if name not in ("direct", "base"):
            item.update(
                mode_counts=[q, 0] + [0] * 14 if name == "sign" else [0, q] + [0] * 14,
                code="1" * 64,
                tag="2" * 64,
                rust=h,
                disabled=0,
            )
            item["weighted_sse"] *= 0.5
        row["methods"][name] = item
    for a, b in rc.PAIRS:
        row["panels"][f"{a}-{b}"] = [q, 0, 0] if a in ("base", "direct") else [0, q, 0]
    rc.sample(row, old, m, k)
    for field, bad in (
        ("decoded", "f" * 64),
        ("bytes", 1),
        ("mode_counts", [q] * 16),
        ("disabled", -1),
        ("sse", 0),
        ("weighted_sse", 100 * old["weighted_sse"][-1]),
    ):
        z = copy.deepcopy(row)
        z["methods"]["full"][field] = bad
        with pytest.raises(ValueError):
            rc.sample(z, old, m, k)
    row["panels"]["base-sign"] = [q - 1, 0, 1]
    with pytest.raises(ValueError):
        rc.sample(row, old, m, k)
