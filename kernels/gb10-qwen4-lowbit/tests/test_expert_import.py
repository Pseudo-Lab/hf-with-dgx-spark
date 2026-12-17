"""CPU-only checks on the paired resident import measurements."""

import pytest

import expert_import_check as check


def test_rotate_each_shape():
    for i in range(80):
        keys = check.order(i)
        assert keys == keys[::-1] and sorted(keys[:3]) == list("ABC")
        assert {check.order(i + j)[0] for j in (0, 2, 4)} == set("ABC")
        assert check.order(i ^ 1) == keys


def row(key):
    return {
        "path": key,
        "clone_ns": int(key == "A"),
        "transfer_ns": int(key != "B"),
        "encode_ns": 3,
        "encode_cuda_ns": 2,
        "major": 0,
        "read_bytes": 0,
    }


@pytest.mark.parametrize("method", list("ABC"))
def test_reject_io_and_wrong_path(method):
    sample = row(method)
    check.validate_timing(sample, method)
    for k, v in (
        ("read_bytes", 4096),
        ("major", 1),
        ("encode_ns", False),
        ("encode_cuda_ns", 0),
        ("path", "D"),
        ("clone_ns", int(method != "A")),
        ("transfer_ns", int(method == "B")),
    ):
        with pytest.raises(ValueError):
            check.validate_timing({**sample, k: v}, method)


def test_pairs():
    runs = [(i, j, row(k)) for i in range(80) for j, k in enumerate(check.order(i))]
    d = {
        "views_ns": 8,
        "cases": [{"pages": 3, "before": 1, "populate_ns": 10, "attempts": [3]}] * 80,
    }
    data = check.summary(d, runs)
    for k, cost in zip(check.PATHS, (5, 3, 4), strict=True):
        stats = data["all"][k]
        assert (
            stats["forward_s"]
            == stats["reverse_s"]
            == stats["total_s"]
            == 80 * cost / 1e9
        )
        assert (
            data["gate_up"][k]["total_s"]
            == data["down"][k]["total_s"]
            == 40 * cost / 1e9
        )
    assert data["total_pages"] == 240 and data["initial_pages"] == 80
    assert data["extra_populates"] == 0
    for seq, n in zip(check.ORDERS, (28, 26, 26), strict=True):
        assert data["by_order"][seq] == {
            "cases": n,
            "median_ms_per_gib": [{"A": 7.5, "B": 4.5, "C": 6.0}[k] / 1e6 for k in seq],
        }


def test_require_first_complete_mapping():
    check.readiness([7], 7)
    check.readiness([2, 3, 2, 7], 7)
    for bad in ([], [0, 1], [1, 2, 3, 4, 7], [7, 7], [8, 7], [6, 7.0], [False, 7]):
        with pytest.raises(ValueError):
            check.readiness(bad, 7)
