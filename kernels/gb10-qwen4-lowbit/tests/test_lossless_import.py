"""Fail closed on missing segments, shifted literals and inconsistent counters."""

import pytest

import lossless_import_check as c


def layout():
    rows, tables = [], []
    for n, copies in c.REGIONS.items():
        if n == 160003584:
            tables.append([n * copies, copies])
            rows.extend([n, i, 1] for i in range(copies))
            continue
        for _ in range(copies):
            count = (n + c.PIECE - 1) // c.PIECE
            tables.append([n, count])
            rows.extend([min(n - i * c.PIECE, c.PIECE), i, 1] for i in range(count))
    return {
        "tables": tables,
        "segments": rows,
        "reconstructed": c.N,
        "signature": c.SIGNATURE,
        "reads": c.READS,
        "readers": ["clone", "mmap", "pread"],
        "input_bytes": c.BYTES,
        "bytes": c.sizes(len(rows)),
    }


def test_layout():
    d = layout()
    assert c.coverage(d) == 522
    assert len(d["tables"]) == 354
    assert sum(n for n, _, _ in d["segments"]) == c.N
    assert sum(d["bytes"].values()) == c.N * 49 // 32 + 128 * 522


@pytest.mark.parametrize(
    "damage",
    [
        lambda d: d["segments"].pop(),
        lambda d: d["tables"].pop(),
        lambda d: d["segments"][-1].__setitem__(1, 0),
        lambda d: d["segments"][165].__setitem__(1, 0),
        lambda d: d["segments"][170].__setitem__(2, -1),
        lambda d: d["readers"].pop(),
        lambda d: d.update(input_bytes=c.BYTES - 1),
        lambda d: d.update(bytes=c.sizes(521)),
        lambda d: d.update(signature="0" * 64),
    ],
)
def test_coverage(damage):
    d = layout()
    damage(d)
    with pytest.raises(ValueError):
        c.coverage(d)


def test_order():
    rows = []
    for i, k in enumerate(c.ORDER):
        assert c.options(str(i))["direct_read"] == c.MODES[k][1]
        t = {
            "load_ns": (i + 1) * 10**9,
            "prepare_ns": 10**9,
            "peak_load": 5,
            "peak_both": 7,
        }
        for j, key in enumerate(("before", "loaded", "prepared")):
            t[key] = {
                "major": j,
                "minor": j + 1,
                "read_bytes": j * 4096,
                "swap_kib": 0,
                "rss_kib": 20,
            }
        c.timestamps(t)
        rows.append(t)
    data = c.summary(rows)
    assert data["B"]["load_s"] == [2, 7]
    assert data["D"]["ready_s"] == [5, 6]
    assert data["C"]["median_ready_s"] == 5.5
    assert data["A"]["read_bytes_load"] == [4096, 4096]
    rows[-1]["peak_both"] = 2
    with pytest.raises(ValueError):
        c.timestamps(rows[-1])
