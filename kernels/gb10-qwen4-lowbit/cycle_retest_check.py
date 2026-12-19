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


def audit(inputs, git):
    first, repeat = (inputs / s for s in ("cycle-width", "cycle-isolated"))
    data = width.report(repeat, inputs, git)
    expected = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ev.check(
        expected == (repeat / "summary.json").read_text(), "Stale width rerun summary"
    )
    width.report(first, inputs, git)
    for mode in width.KEYS:
        compare(ev.read(first / (mode + ".json")), ev.read(repeat / (mode + ".json")))
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=width.ROOT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    for mode, result in audit(a.inputs, a.git).items():
        print(mode, result["total"])
