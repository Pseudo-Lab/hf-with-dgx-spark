"""Verify both complete runs of the 31-bit parity kernel and compare every payload."""

import argparse
from pathlib import Path

import evidence as ev
import pair_model_check as model

MEASUREMENTS = {"ns", "encode_ns", "validation_ns", "prepare_ns", "peak", "runs"}


def stable(value):
    if isinstance(value, dict):
        return {k: stable(v) for k, v in value.items() if k not in MEASUREMENTS}
    if isinstance(value, list):
        return [stable(x) for x in value]
    return value


def compare(first, repeat):
    ev.check(
        first["verified"] != repeat["verified"], "Expected two independent records"
    )

    def without_signature(record):
        return stable({k: v for k, v in record.items() if k != "verified"})

    ev.check(
        without_signature(first) == without_signature(repeat),
        "Different model, packed bytes, launches, prompts, logits, cache or answers",
    )


def check(inputs, git):
    refs = model.references(inputs, git, 3, scheme="sign128")
    records = []
    ratios = []
    for folder in ("sign128-model", "sign128-repeat"):
        d = ev.read(inputs / folder / "model3.json")
        result = model.audit(d, refs, git, 3, scheme="sign128")
        ev.check(
            result == ev.read(inputs / folder / "summary3.json"), "Stale timing report"
        )
        records.append(d)
        ratios.append(result["speedup"]["both"]["all"])
    compare(*records)
    return ratios


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=model.OUT.parent)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    print(*check(a.folder, a.git))
