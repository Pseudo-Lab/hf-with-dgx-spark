"""Audit mixed BF16 operands with full FP32 accumulation on signed panels."""

import argparse
import json
from pathlib import Path

import evidence as ev
import paired_panel_check as panels
import predicated_check as base
import state_vector_check as state
import vocab32_check as wide32

OUT = wide32.OUT.parent / "mixed-panel"
ORDER = ("widen", "direct")
TRIALS = ORDER + ORDER[::-1]
SOURCES = base.SOURCES | state.SOURCES | {"mixed_panel_check.py", "mixed_panel_run.py"}
options = base.options
inputs = base.inputs


def grid(key):
    k, threads = (4096, 32) if key == "output" else (2048, 64)
    blocks = panels.ROWS[key] * 8 // threads
    return [
        [f"panel_i8_{tag}_{k}_32", blocks, threads]
        for tag in ("paired", "mixed")
        for _ in range(panels.COUNTS[key])
    ]


def controls(matched, projections):
    ev.check(set(matched) == set(panels.ROWS), "Missing grid control")
    result = {}
    for key, v in matched.items():
        ev.check(
            v["grid"] == grid(key)
            and v["expected"] == projections["timing"][key]["expected"],
            "Changed matched grid or activation",
        )
        result[key] = panels.compare(v, key)
    return result


def summary(runs, *, order=ORDER):
    result = base.summary(runs, order=order)
    for name in order:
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
        result[order[1]]["decode_tps"] / result[order[0]]["decode_tps"]
    )
    return result


def audit(d, source, git):
    rows = base.target(d, source, git, SOURCES, ORDER)
    for tag in ORDER:
        v = d["arms"][tag]
        wide32.arm(
            v,
            wide32.settings("p8-wide"),
            vector=True,
            tiles=True,
            mixed=tag == "direct",
        )
        state.validate_gather(v["gather_grid"], True)
        state.modes("vector", v["steps"])
        wide32.proof(rows, v["proof"])
    for run in d["runs"]:
        wide32.timing(rows, run)
    result = summary(d["runs"])
    result["projections"] = panels.check(d["projections"], source[2])
    result["matched"] = controls(d["matched"], d["projections"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = audit(ev.read(a.folder / "result.json"), inputs(a), a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Stale direct operand comparison")
    print("Signed panel with BF16 inputs", result)


if __name__ == "__main__":
    main()
