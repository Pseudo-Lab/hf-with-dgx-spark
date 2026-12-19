"""Verify weight-only FP3/IF3, block selection, P4 and cyclic W3 estimates."""

import argparse
import math
import re
from pathlib import Path

import evidence as ev
import p4_fit
import summarize

OUT = ev.OUT.parent / "adaptive-blocks"
INPUTS = [
    *p4_fit.INPUTS,
    "954ec95892e369a5507545ab5cdfb64fc254585f6c1ce778a3f476726975fbcc",
]
W3 = "c61077ed77034389e21f8a72deae5463674a5c6f89fc66ee0fcde822bb839c57"
SOURCES = {
    name: ev.HERE / name
    for name in (
        "fit_p4.rs",
        "adaptive_blocks.rs",
        "p4_fit.py",
        "adaptive_run.py",
        "adaptive_check.py",
    )
}
SOURCES["tc_matrix.py"] = ev.HERE / "torch-ext" / "gb10_qwen4_lowbit" / "tc_matrix.py"
STEPS = (0, 4, 8, 16, 24, 32)
GRID = {
    "p4": "a77b97aaebc7eb913be05e2aeec034bd8077d6a6fd226393db847d353ced7503",
    "fit16": p4_fit.FIT,
    "fit32": "2a813fd88c870e20d3863a8973357523032d4bb2c61825c97d5c95fcda444d97",
    "pair32": "a69cb42a8631f8e7e4790d3d3caee26ac29b39a67fdc0bbd9c4e6f98a70ef1c6",
}
SAMPLES = "f979ba329bcc33bbca22ccd62b1c467f0c6b876eacd21f2d088a11b8cd9b975b"
BLOCKS = {
    f"{name}{bits}x{width}": width
    for bits, width in [(3, 8), (3, 16), (4, 16)]
    for name in ("if", "fp", "search", "mid")
    if bits == 3 or name != "mid"
}
BLOBS = {tag: w for tag, w in BLOCKS.items() if tag.startswith(("mid3", "search3"))}
TAGS = set(BLOCKS) | set(GRID) | {"ring"}
SIZES = (64 * 2048, 64 * 512) * 40


def finite(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def stream_size(w, n):
    return 4 + (1 + 3 * w // 8) * (n // w)


def per_table(keys):
    ev.check(set(keys) == set(map(str, range(9))), "Expected nine initial grids")
    powers = None
    results = []
    for k in sorted(keys):
        rows = keys[k]
        ev.check(len(rows) == len(STEPS), "Missing P4 comparison")
        for step, (t, p, e, q, f) in zip(STEPS, rows, strict=True):
            ev.check(
                step == t and all(map(finite, (p, e, q, f))) and e < p and f < q,
                "Invalid search observation",
            )
            if powers is None:
                powers = (p, q)
            ev.check(powers == (p, q), "Changed training or screening sample")
        results.append([int(k), e / p, f / q])
    ev.check(
        min(results, key=lambda v: v[2])[0] == 8,
        "Report selected the wrong initialization",
    )
    return results


def validate_streams(streams):
    expected = {
        f"{tag}-{i}.raw": stream_size(w, n)
        for tag, w in BLOBS.items()
        for i, n in enumerate(SIZES)
    }
    ev.check(streams.keys() == expected.keys(), "Changed stream inventory")
    digests = set()
    for name, size in expected.items():
        length, digest = streams[name]
        ev.sha(digest)
        ev.check(
            length == size and digest not in digests,
            "Changed block length or repeated stream",
        )
        digests.add(digest)
    return {
        tag: sum(stream_size(w, n) for n in SIZES) for tag, w in sorted(BLOBS.items())
    }


def parts(rows):
    p, e, r, n, s, m = [math.fsum(col) for col in zip(*rows, strict=True)]
    return {
        "nmse": e / p,
        "energy": r / p,
        "blocks": int(n),
        "second": s / n if n else None,
        "moved": m / n if n else None,
    }


def totals(rows):
    ev.check(rows.keys() == TAGS, "Missing quantizer")
    columns = {}
    for tag in sorted(rows):
        group = rows[tag]
        w = BLOCKS.get(tag)
        for i, (n, row) in enumerate(zip(SIZES, group, strict=True)):
            power, error, restored, blocks, second, moved = row
            ev.check(
                all(map(finite, row[:3])) and error < power and restored < 2 * power,
                "Invalid distortion",
            )
            ev.check(
                math.isclose(power, rows["p4"][i][0], rel_tol=1e-11),
                "Changed test matrix",
            )
            ev.check(
                all(type(x) is int and 0 <= x <= blocks for x in row[3:])
                and blocks == (n // w if w else 0),
                "Incorrect grouping",
            )
            if tag.startswith("fp"):
                ev.check(second == 0, "Not a fixed FP codebook")
            if tag.startswith(("fp", "if")):
                ev.check(moved == 0, "Changed max scale")
        columns[tag] = {
            name: parts(subset)
            for name, subset in [
                ("all", group),
                ("up", group[::2]),
                ("down", group[1::2]),
            ]
        }
    for suffix in ("3x8", "3x16", "4x16"):
        for a, b, c in zip(
            *(rows[t + suffix] for t in ("fp", "if", "search")), strict=True
        ):
            ev.check(c[1] <= b[1] <= a[1], "Selection error rose on a panel")
    return columns


def contrast(rows, left, right):
    old, new = rows[left], rows[right]
    n = sum(a[1] > b[1] for a, b in zip(old, new, strict=True))
    return {"improved": n, "fraction": 1 - parts(new)["nmse"] / parts(old)["nmse"]}


def audit(d, *, git):
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Changed result",
    )
    ev.check(
        re.fullmatch("[0-9a-f]{40}", d["revision"])
        and d["source"].keys() == SOURCES.keys(),
        "Unknown sources",
    )
    ev.check(
        d["platform"] == "aarch64" and d["compiler"].startswith("rustc "),
        "Changed environment",
    )
    ev.check(
        d["model"] == ev.REVISION
        and d["inputs"] == INPUTS
        and d["cache"] == W3
        and ev.fingerprint(d["samples"]) == SAMPLES,
        "Different inputs",
    )
    for name, path in SOURCES.items():
        ev.sha(d["source"][name])
        if git:
            ev.check(
                summarize.historical(d["revision"], path) == d["source"][name],
                "Source changed " + name,
            )
    ev.check(
        {k: p4_fit.check_grid(v) for k, v in d["grids"].items()} == GRID,
        "P4 grid changed",
    )
    out = {
        "values": sum(SIZES),
        "screen": per_table(d["screen"]),
        "stream_bytes": validate_streams(d["streams"]),
        "columns": totals(d["rows"]),
    }
    pairs = [
        ("p4", "fit16"),
        ("fit16", "fit32"),
        ("fit32", "pair32"),
        ("ring", "mid3x16"),
        ("p4", "mid3x8"),
        ("pair32", "if4x16"),
    ]
    for s in ("3x8", "3x16", "4x16"):
        pairs.extend([("fp" + s, "if" + s), ("if" + s, "search" + s)])
        if s[0] == "3":
            pairs.append(("search" + s, "mid" + s))
    out["paired"] = {a + "-" + b: contrast(d["rows"], a, b) for a, b in pairs}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    s = audit(ev.read(a.folder / "result.json"), git=a.git)
    ev.check(s == ev.read(a.folder / "summary.json"), "Stale table")
    print("Adaptive block study", s["values"], len(s["columns"]), "methods")


if __name__ == "__main__":
    main()
