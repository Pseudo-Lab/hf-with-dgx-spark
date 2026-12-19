"""Check gate, attention and vocabulary reductions on the same GB10 replay."""

import argparse
import itertools
import json
from pathlib import Path

import evidence as ev
import gate_round_check as gate
import mixed_panel_check as signed
import predicated_check as base
import state_vector_check as state
import vocab32_check as wide

OUT = wide.OUT.parent / "row-exchange"
SOURCES = (
    gate.SOURCES | signed.SOURCES | {"row_exchange_check.py", "row_exchange_run.py"}
)
options = base.options
inputs = base.inputs
ORDER = ("leader", "body", "all")
TRIALS = ORDER + ORDER[::-1]
BEFORE = gate.TUNED
PREVIOUS = gate.RETUNED
AFTER = "9529b78fc019e54af1c8a5c296a3af10ea1113aefe6e358fe4af288c32013ced"
BODY = tuple(f"gate_kv_d{n}" for n in (4, 8, 16)) + tuple(
    f"panel_i8_mixed_{n}_32" for n in (2048, 4096)
)
HEAD = ("vocab4_d32",)
REPLACED = {"leader": BODY + HEAD, "body": HEAD, "all": ()}


def projection(data):
    # Also compare with the independently collected pre-exchange vocabulary
    # fixture. Different input packing must not be hidden by equal scores.
    ev.check(
        data["input"]
        == "b67c7302ef9da341f29e04647f9ef2f69015d0f9b361d05537a787c429575984"
        and data["linear"]
        == data["new"]
        == "94b42a085979a206b01e052c6664a7ad4520ee291d431fcff00472079b3138bb",
        "Changed full vocabulary scores or input",
    )
    return wide.projection(data, labels=("leader_ms", "exchange_ms"))


def identities(d, git):
    ev.check(
        d["predecessor"] == PREVIOUS and d["ptx"] == [BEFORE, AFTER],
        "Changed retuned or exchange PTX",
    )
    for tag in ORDER:
        ev.check(
            d["arms"][tag]["previous_functions"] == sorted(REPLACED[tag]),
            "Incorrect kernel substitution",
        )
    if git:
        base.ptx(PREVIOUS, BEFORE)
        base.ptx(d["build"][ev.HERE.name]["kernel"]["commit"], AFTER)


def summary(runs):
    ev.check(
        [item["layout"] for item in runs] == list(TRIALS), "Changed symmetric order"
    )
    result = {}
    for pair in itertools.combinations(ORDER, 2):
        subset = [z for z in runs if z["layout"] in pair]
        result["-".join(pair)] = signed.summary(subset, order=pair)
    return result


def audit(d, source, git):
    rows = base.target(d, source, git, SOURCES, ORDER)
    identities(d, git)
    for tag in ORDER:
        v = d["arms"][tag]
        wide.arm(v, wide.settings("p8-wide"), vector=True, tiles=True, mixed=True)
        gate.launches("fma", v["gate_grid"], tuned=True)
        state.validate_gather(v["gather_grid"], True)
        state.modes("vector", v["steps"])
        wide.proof(rows, v["proof"])
    for row in d["runs"]:
        wide.timing(rows, row)
    result = summary(d["runs"])
    result["projection"] = projection(d["projection"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = audit(ev.read(args.folder / "result.json"), inputs(args), args.git)
    path = args.folder / "summary.json"
    if args.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Stale exchange summary")
    print("Same-grid reductions", result)


if __name__ == "__main__":
    main()
