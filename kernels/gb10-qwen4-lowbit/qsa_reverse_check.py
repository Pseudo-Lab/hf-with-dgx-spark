"""Audit both BF16 QSA crossover orders. Keep every observation in pooled sums."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import evidence as ev
import pipelined_qsa_check as protocol
from delta_repeat_check import pool

OUT = protocol.OUT.parent / "qsa-reverse"
MODEL = "lossless-plus"


def characterize(sample):
    return {
        key: max((r["first_ns"], i, r["arm"]) for i, r in enumerate(s["runs"], 1))
        for key, s in sample["cases"].items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    protocol.args(parser)
    parser.add_argument("folder", type=Path, nargs="?", default=OUT)
    parser.add_argument("--original", type=Path, default=protocol.OUT)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    initial, repeat = (ev.read(p / (MODEL + ".json")) for p in (a.original, a.folder))
    refs, ctrl = protocol.references(a, MODEL)
    first = protocol.audit(initial, refs, ctrl, MODEL, a.git)
    reverse = protocol.ORDER.translate(str.maketrans("AB", "BA"))
    with patch.object(protocol, "ORDER", reverse):
        second = protocol.audit(repeat, refs, ctrl, MODEL, a.git)
    for k in ("sources", "build", "settings", "control", "model_cache"):
        ev.check(initial[k] == repeat[k], "Different model or code")
    by_length = {}
    for key in protocol.PROMPTS:
        for layer in protocol.LAYERS:
            x, y = (d["cases"][key]["operators"][str(layer)] for d in (initial, repeat))
            ev.check(
                x["operands"] == y["operands"] and x["bits"] == y["bits"],
                "Changed operator",
            )
        raw = [r for d in (initial, repeat) for r in d["cases"][key]["runs"]]
        ev.check(
            all(u != v for u, v in zip(protocol.ORDER, reverse, strict=True)),
            "Not a mirrored run",
        )
        ev.check(
            len({(r["arm"], r["first_ns"], r["total_ns"]) for r in raw}) == 24,
            "Duplicated time",
        )
        by_length[key] = pool(first["by_length"][key], second["by_length"][key])
    report = {
        "base_sha": ev.fingerprint(initial),
        "orders": [protocol.ORDER, reverse],
        "repeat": second,
        "combined": pool(first, second),
        "by_length": by_length,
        "slowest_first_ns_position_arm": [characterize(x) for x in (initial, repeat)],
    }
    path = a.folder / "summary.json"
    s = json.dumps(report, allow_nan=False, sort_keys=True, indent=2) + "\n"
    if a.write:
        path.write_text(s)
    ev.check(s == path.read_text(), "Stale crossover summary")
    print(report["combined"])


if __name__ == "__main__":
    main()
