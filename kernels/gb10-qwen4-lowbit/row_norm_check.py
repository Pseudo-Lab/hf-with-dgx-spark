"""Audit residual injection and the single-use normalized output on GB10."""

import argparse
import json
from pathlib import Path

import evidence as ev
import group_ple_check as ple
import mixed_panel_check as panels
import predicated_check as base
import state_vector_check as state
import vocab32_check as wide

OUT = wide.OUT.parent / "row-norm"
ORDER = ("separate", "fused")
TRIALS = ORDER + ORDER[::-1]
SOURCES = ple.SOURCES | {"row_norm_check.py", "row_norm_run.py"}
options = base.options
inputs = base.inputs
AFTER = "b512e1071184219e9a83826b12c87bef8dbd5ba71e29373d7881bebd9b3976fb"


def layout(row, enabled):
    ple.layout(row["ple"], True)
    # All 40 attention outputs and 39 MLP outputs. The lexical
    # update between layers zero and one invalidates an early norm.
    expected = [["residual_decode", 128, 1, 128, 6]] * 79
    ev.check(
        row["residual"] == (expected if enabled else []), "Different residual grid"
    )


def micro(d, width):
    ev.check(
        d["calls"] == 48 and d["shape"] == [width, 1, 8192] and width in (32, 128),
        "Wrong capture size",
    )
    ev.check(
        len(d["trials"]) == len(d["proof"]) == 16,
        "Expected 16 independent observations",
    )
    samples = {k: [] for k in ORDER}
    for i, (trial, proof) in enumerate(zip(d["trials"], d["proof"], strict=True)):
        ple.same(proof, 2)
        for expected, (k, t) in zip(
            ORDER[:: 1 if i % 2 == 0 else -1], trial, strict=True
        ):
            ev.check(k == expected and wide.positive(t), "Changed order or time")
            samples[k].append(t)
    a, b = samples.values()
    pairs = [sum(a[j : j + 2]) / sum(b[j : j + 2]) for j in range(0, 16, 2)]
    return {
        "us": [sum(t) / (16000 * d["calls"]) for t in (a, b)],
        "pairs": pairs,
        "wins": sum(v > 1 for v in pairs),
        "speedup": sum(a) / sum(b),
    }


def audit(d, source, git):
    gold = base.target(d, source, git, SOURCES, ORDER)
    if git:
        base.ptx(d["build"][ev.HERE.name]["kernel"]["commit"], AFTER)
    for tag in ORDER:
        row = d["arms"][tag]
        wide.arm(row, wide.settings("p8-wide"), vector=True, tiles=True, mixed=True)
        layout(row, tag == "fused")
        state.validate_gather(row["gather_grid"], True)
        state.modes("vector", row["steps"])
        wide.proof(gold, row["proof"])
    for trial in d["runs"]:
        wide.timing(gold, trial)
    result = panels.summary(d["runs"], order=ORDER)
    result["micro"] = {str(n): micro(d["micro"][str(n)], n) for n in (32, 128)}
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
    ev.check(ev.read(path) == result, "Stale residual results")
    print("Residual RMSNorm", result)


if __name__ == "__main__":
    main()
