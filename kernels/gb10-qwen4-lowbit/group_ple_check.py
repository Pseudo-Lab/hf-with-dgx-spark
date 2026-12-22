"""Audit the 32 independent token histories and both generated sequences."""

import argparse
import json
from pathlib import Path

import evidence as ev
import mixed_panel_check as panels
import predicated_check as base
import state_vector_check as state
import vocab32_check as wide

OUT = wide.OUT.parent / "group-ple"
ORDER = ("slots", "grouped")
TRIALS = ORDER + ORDER[::-1]
SOURCES = (
    state.SOURCES
    | base.SOURCES
    | {"group_ple_check.py", "group_ple_run.py", "mixed_panel_check.py"}
)
options = base.options
inputs = base.inputs
AFTER = "4e04e941f49257c7a3959ed4034141f51c2c76d3df7cd736fbd4f11440cd9f88"


def layout(launches, group):
    expected = [
        ["ple_independent_ids", 32, 1, 16, 6],
        ["ple_independent_filter", 1024, 1, 256, 7],
    ]
    ev.check(launches == (expected if group else []), "Different PLE grid")


def rotary(record):
    ev.check(
        record["shape"] == [64, 2, 32, 1, 64]
        and record["per_slot"] == record["grouped"],
        "Changed rotary bits",
    )
    ev.sha(record["grouped"])
    return 2048 * 2 * 64


def same(row, n):
    ev.check(len(row) == n, "Missing tensor fingerprints")
    for a, b in row:
        ev.sha(a)
        ev.check(a == b, "Changed PLE state or output")


def micro(d):
    same(d["before"], 2)
    ev.check(
        len(d["trials"]) == len(d["proof"]) == 16,
        "Expected 16 independent observations",
    )
    samples = {k: [] for k in ORDER}
    for i, (trial, proof) in enumerate(zip(d["trials"], d["proof"], strict=True)):
        # Four embeddings, four pairs of cos/sin, four PLE outputs and
        # the packed token history and convolution history of all slots.
        same(proof, 18)
        for expected, (k, t) in zip(
            ORDER[:: 1 if i % 2 == 0 else -1], trial, strict=True
        ):
            ev.check(k == expected and wide.positive(t), "Changed order or time")
            samples[k].append(t)
    a, b = samples.values()
    pairs = [sum(a[j : j + 2]) / sum(b[j : j + 2]) for j in range(0, 16, 2)]
    return {
        "us": [sum(t) / 16000 for t in (a, b)],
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
        layout(row["ple"], tag == "grouped")
        state.validate_gather(row["gather_grid"], True)
        state.modes("vector", row["steps"])
        wide.proof(gold, row["proof"])
    for trial in d["runs"]:
        wide.timing(gold, trial)
    result = panels.summary(d["runs"], order=ORDER)
    result["rotary_elements"] = rotary(d["rotary"])
    result["micro"] = micro(d["micro"])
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
    ev.check(ev.read(path) == result, "Stale PLE results")
    print("Independent PLE histories", result)


if __name__ == "__main__":
    main()
