"""Check fused BF16 gate and K/V arithmetic and every token of a 32-slot decode."""

import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import evidence as ev
import predicated_check as base
import state_vector_check as state
import vocab32_check as wide32

OUT = wide32.OUT.parent / "gate-round"
ORDER = ("previous", "fma")
TRIALS = ORDER + ORDER[::-1]
SOURCES = base.SOURCES | state.SOURCES | {"gate_round_check.py", "gate_round_run.py"}
options = base.options
inputs = base.inputs
PREVIOUS = "680a82b5a74a7e582b3455b1c8acc187807ec22e"
BEFORE = "3ab90fe6010f1dd950e6d0dd0d3fe9f79060f9d8b082f940f81d509b2034f784"
AFTER = "d7c2dff3c2c3b40eb5d60d6880c0014b251685e1ac9e08d8b3166f9ff3d62ea7"
TUNED = "a4f0b8ef136f719c4ab8406023b4eb7c4e8d14e5b24904dc8e68baae5918a136"
EXCHANGE = "071bd02e60ff4f6f2e1fba01419686f3b986515d302f792c190ebd361b05878a"
RETUNED = "3842848e23d644a044fa76faa3f29163ac6d7d42"
WIDTHS = (1, 2, 4, 6, 8, 10, 12, 14, 16)
SIZES = (1152, 1664)
ASSEMBLERS = {
    "13.0.88": "a1941a04ca4fd233b2fbe50c625b1e72b3d5f79ebe80209a272c85482dfbb487",
    "13.1.80": "39c5a1275fd0809d5f1f009497f3f78fd5e7c7450361e6902ecfdb8b42780b07",
    "13.5.79": "196f761da287c2a8fa631c5e762c22e725a6af610c23a52bdd6d9cc5aa19a066",
}
VERSIONS = ("driver", *ASSEMBLERS)


def rounded(x, divisor):
    y, r = divmod(x, divisor)
    return y + int(2 * r > divisor or (2 * r == divisor and y % 2 == 1))


def edge_value(scale, terms, *, fused):
    # Products in half-units of the smallest FP32 subnormal. Use only
    # integer arithmetic until the result is a raw signed BF16 word.
    acc = 0
    for term in terms:
        y = scale * term
        acc = rounded(2 * acc + y, 2) if fused else acc + rounded(y, 2)
    mag = rounded(abs(acc), 65536)
    return mag - 32768 if acc < 0 else mag


def values(fused):
    return [
        [
            edge_value(x, p, fused=fused)
            for p in itertools.permutations((2, 1, 65536, -2))
        ]
        for x in (1, -1, 2, -2)
    ]


def edge_errors(rows):
    a, b = values(True), values(False)
    errors = [
        sum(x[j % 24] != y[j % 24] for j in range(rows))
        for x, y in zip(a, b, strict=True)
    ]
    return [sum(errors[i % 4] for i in range(n)) for n in WIDTHS]


def edge_audit(traces, *, exchange=False):
    outcomes = {}
    for ver in VERSIONS:
        outcomes[ver] = {}
        for key in ORDER:
            counts = []
            for n in SIZES:
                if key == "fma" or exchange:
                    counts.append([0] * len(WIDTHS))
                elif ver in ("driver", "13.0.88"):
                    counts.append([edge_errors(n)[0]] + [0] * (len(WIDTHS) - 1))
                else:
                    counts.append(edge_errors(n))
            outcomes[ver][key] = counts
    ev.check(traces == outcomes, "Changed underflow case, PTX path or compiler")
    return {
        v: {k: sum(map(sum, rows)) for k, rows in d.items()} for v, d in traces.items()
    }


def launches(tag, grid, *, tuned=False):
    warps = 4 if tag == "previous" else 8
    large = 4 if tuned else warps
    expected = Counter(
        {(16, 1280 // large, 32 * large): 80, (8, 1152 // warps, 32 * warps): 40}
    )
    ev.check(
        Counter(map(tuple, grid)) == expected,
        "Wrong count, projection size or warp geometry",
    )


def micro(measures, *, exchange=False):
    widths = {"1", "8", "16"}
    if exchange:
        widths.add("4")
    result = {}
    for mode, runs in measures.items():
        ev.check(mode in widths, "Different width")
        a, b = [], []
        for i, steps in enumerate(runs):
            expected = ORDER if i % 2 == 0 else ORDER[::-1]
            ev.check(
                len(steps) == 2 and [p[0] for p in steps] == list(expected),
                "Changed measurement order",
            )
            for tag, x in steps:
                ev.check(wide32.positive(x), "Expected a positive time")
                (a if tag == ORDER[0] else b).append(x)
        ev.check(len(a) == len(b) == 16, "Missing projection times")
        pairs = [sum(a[i : i + 2]) / sum(b[i : i + 2]) for i in range(0, 16, 2)]
        result[mode] = {
            "us": [sum(t) / 16000 for t in (a, b)],
            "speedup": sum(a) / sum(b),
            "wins": sum(z > 1 for z in pairs),
            "pairs": pairs,
        }
    ev.check(set(result) == widths, "Missing projection width")
    return result


def summary(runs):
    result = base.summary(runs, order=ORDER)
    for name in ORDER:
        spans = []
        for v in runs:
            if v["layout"] != name:
                continue
            times = [(e["first_ns"], e["last_ns"]) for e in v["events"]]
            ev.check(
                len(times) == wide32.N and len(set(times)) == 1,
                "Unequal synchronous windows",
            )
            a, b = times[0]
            ev.check(0 < a < b <= v["ns"], "Invalid time interval")
            spans.append(b - a)
        result[name]["decode_ns"] = spans
        result[name]["decode_tps"] = wide32.N * (wide32.LIMIT - 1) * 2e9 / sum(spans)
    result["decode_speedup"] = (
        result["fma"]["decode_tps"] / result["previous"]["decode_tps"]
    )
    return result


def audit(d, source, git, *, tuned=False, exchange=True):
    predecessor, before, selected = (
        (RETUNED, TUNED, EXCHANGE)
        if exchange
        else (PREVIOUS, BEFORE, TUNED if tuned else AFTER)
    )
    rows = base.target(d, source, git, SOURCES, ORDER)
    for tag in ORDER:
        v = d["arms"][tag]
        wide32.arm(
            v,
            wide32.settings("p8-wide"),
            vector=True,
            tiles=True,
            mixed=False,
        )
        state.validate_gather(v["gather_grid"], True)
        state.modes("vector", v["steps"])
        wide32.proof(rows, v["proof"])
        launches("fma" if exchange else tag, v["gate_grid"], tuned=tuned or exchange)
    for run in d["runs"]:
        wide32.timing(rows, run)
    result = summary(d["runs"])
    ev.check(
        d["ptx"] == dict(zip(ORDER, (before, selected), strict=True))
        and d["predecessor"] == predecessor,
        "Unexpected builds",
    )
    if git:
        base.ptx(predecessor, before)
        base.ptx(d["build"][ev.HERE.name]["kernel"]["commit"], selected)
    ev.check(d["assemblers"] == ASSEMBLERS, "Wrong SBSA assemblers")
    result["edge_mismatches"] = edge_audit(d["edge"], exchange=exchange)
    result["projection"] = micro(d["micro"], exchange=exchange)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", type=Path, nargs="?")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--exchange",
        action="store_true",
        help="Compare two exact projection kernels with the same block sizes",
    )
    mode.add_argument(
        "--tuned",
        action="store_true",
        help="Recheck the retuned grid and exponent decoder",
    )
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.folder is None:
        a.folder = (
            OUT.parent / "gate-exchange"
            if a.exchange
            else (OUT.parent / "gate-tuned")
            if a.tuned
            else OUT
        )
    result = audit(
        ev.read(a.folder / "result.json"),
        inputs(a),
        a.git,
        tuned=a.tuned,
        exchange=a.exchange,
    )
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Stale gate comparison")
    print("Gate FMA", result)


if __name__ == "__main__":
    main()
