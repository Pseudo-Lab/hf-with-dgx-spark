"""Validate bitwise and paired whole-model measurements without GPU imports."""

from statistics import median

import evidence as ev

SOURCES = {"signed_probe.py", "signed_check.py", "ranked_panel_run.py"}
WIDTHS = {2048: (1, 2, 3, 4, 5, 6, 7, 8, 13, 14, 15, 16), 4096: tuple(range(3, 17))}
ARMS = ("lane", "signed")
ORDER = (ARMS + ARMS[::-1]) * 4
REPLIES = (ARMS + ARMS[::-1] + ARMS[::-1] + ARMS) * 2
# 30 pairs of 8192 + 4096 input rows, and 40 output projections.
BYTES = (30 * 12288 * 2048 + 40 * 2048 * 4096) * 130 // 128


def calls(names):
    return [s for s in names if s.startswith(("sq_", "z_sq_"))]


def expect(captured):
    expected = []
    for n in range(1, 9):
        d = 1 if n == 1 else n + n % 2
        for layer in range(40):
            if layer % 4 != 3:
                expected.append(f"z_sq_2048_{d}")
            if n >= 3:
                expected.append(f"sq_4096_{d}")
    ev.check(captured == expected, "Wrong signed projection capture")


def gate(data, k, n):
    inputs = k == 2048
    layers = 30 if inputs else 40
    hashes = data["hashes"]
    ev.check(
        (data["k"], data["width"]) == (k, n)
        and data["layers"] == layers
        and data["outputs"] == n * layers * (12288 if inputs else 2048)
        and len(set(hashes)) == len(hashes) == (60 if inputs else 40),
        "Unverified layer or width",
    )
    for digest in hashes:
        ev.sha(digest)
    items = data["us"]
    ev.check(
        tuple(arm for arm, _ in items) == ORDER
        and all(ev.finite(t) and t > 0 for _, t in items),
        "Changed clock pairing",
    )
    a, b = (median(t for key, t in items if key == arm) / layers for arm in ARMS)
    return {"k": k, "positions": n, "lane_us": a, "signed_us": b, "speedup": a / b}


def table(data, control):
    expect(data["captured"])
    ev.check(
        data["bytes"] == BYTES and data["control_calls"] == [],
        "Wrong private storage or baseline",
    )
    cold = [
        gate(row, k, n)
        for row, (k, n) in zip(
            data["cold"],
            ((k, n) for k, widths in WIDTHS.items() for n in widths),
            strict=True,
        )
    ]
    refs = control["traces"]
    ev.check(
        data["traces"] == {arm: refs for arm in ARMS}
        and tuple(r["arm"] for r in data["runs"]) == REPLIES,
        "Changed graph result or order",
    )
    times = {(arm, task): [] for arm in ARMS for task in refs}
    for row in data["runs"]:
        ev.check(row["samples"].keys() == refs.keys(), "Missing prompt")
        for task, entry in row["samples"].items():
            rate = entry["decode_tok_s"]
            first = entry["ttft_ms"]
            wall = entry["total_ms"]
            ev.check(
                entry["ids"] == refs[task]["output"]
                and len(entry["ids"]) == 128
                and all(ev.finite(x) and x > 0 for x in (rate, first, wall))
                and first + 127000 / rate <= wall + 1e-6,
                "Changed 128-token response or clock",
            )
            times[row["arm"], task].append(entry)
    rows = []
    for task in refs:
        a, b = ([e["decode_tok_s"] for e in times[arm, task]] for arm in ARMS)
        rows.append(
            {
                "task": task,
                "lane": median(a),
                "signed": median(b),
                "speedup": median(b) / median(a),
                "wins": sum(y > x for x, y in zip(a, b, strict=True)),
                "pairs": len(a),
                "total_ms": {
                    arm: median(r["total_ms"] for r in times[arm, task]) for arm in ARMS
                },
            }
        )
    return {"bytes": BYTES, "cold": cold, "replies": rows}
