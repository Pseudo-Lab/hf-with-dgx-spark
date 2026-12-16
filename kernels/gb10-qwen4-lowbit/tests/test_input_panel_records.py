from copy import deepcopy

import pytest

import input_panel_check as check


@pytest.mark.parametrize("layer", (0, 3, 37, 39))
def test_counts_and_times(layer):
    query = layer % 4 == 3
    sizes = [8192] if query else [8192, 4096]
    row = {
        "layer": layer,
        "kind": "query" if query else "joint",
        "channels": sizes,
        "rows": 128,
        "inputs": "a" * 64,
        "weights": ["b" * 64] * len(sizes),
        "digests": {k: ["c" * 64] * len(sizes) for k in check.NAMES},
        "us": {"one": [0.5] * 12, "two": [1.0] * 12},
    }
    table = check.verify_layer(row, layer)
    assert (
        table["median_ratio"] == 2
        and table["wins"] == 12
        and table["values"] == 128 * sum(sizes)
    )
    for key, value in [
        ("kind", "other"),
        ("rows", 128.0),
        ("channels", [4096]),
        ("layer", float(layer)),
        ("weights", []),
        ("inputs", "0"),
    ]:
        with pytest.raises(ValueError):
            check.verify_layer({**row, key: value}, layer)
    for part in check.NAMES:
        bad = deepcopy(row)
        bad["digests"][part][0] = "d" * 64
        with pytest.raises(ValueError):
            check.verify_layer(bad, layer)
    for t in [False, 0, float("inf"), float("nan")]:
        bad = deepcopy(row)
        bad["us"]["two"][-1] = t
        with pytest.raises(ValueError):
            check.verify_layer(bad, layer)
