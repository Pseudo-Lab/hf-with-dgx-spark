"""Audit the independent width rerun and require identical numerical work."""

import argparse
import json
from pathlib import Path

import cycle_width_check as width
import evidence as ev


def compare(original, rerun):
    """Only allocator peak, clock readings and the record digest can vary."""

    def stable(d):
        return {
            k: v for k, v in d.items() if k not in {"peak", "trials", "verified"}
        } | {
            "timed": [
                {
                    k: v
                    for k, v in row.items()
                    if k not in {"first_ns", "last_ns", "total_ns"}
                }
                for row in d["trials"]
            ]
        }

    ev.check(
        ev.fingerprint(stable(original)) == ev.fingerprint(stable(rerun)),
        "Different environment, build, settings, proof, dispatch or timed work",
    )
    ev.check(
        ev.fingerprint(original["trials"]) != ev.fingerprint(rerun["trials"]),
        "Expected a new set of timing records",
    )


def audit(inputs, git, *, fixed=False):
    names = (
        ("cycle-fixed", "cycle-fixed-isolated")
        if fixed
        else ("cycle-width", "cycle-isolated")
    )
    first, repeat = (inputs / s for s in names)
    data = width.report(repeat, inputs, git, fixed=fixed)
    expected = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ev.check(
        expected == (repeat / "summary.json").read_text(), "Stale width rerun summary"
    )
    width.report(first, inputs, git, fixed=fixed)
    for mode in width.KEYS:
        compare(ev.read(first / (mode + ".json")), ev.read(repeat / (mode + ".json")))
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=width.ROOT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument(
        "--fixed", action="store_true", help="Recheck fixed 256/512 verification"
    )
    a = p.parse_args()
    for mode, result in audit(a.inputs, a.git, fixed=a.fixed).items():
        print(mode, result["total"])
