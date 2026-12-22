"""Verify one exhaustive device-side comparison per DeltaNet decay channel."""

import argparse
import hashlib
import subprocess
from pathlib import Path

import evidence as ev

OUT = ev.OUT.parent / "prompt-gate.json"
SOURCES = (
    "prompt_gate_run.py",
    "prompt_gate_check.py",
    "src/prompt_gate.rs",
    "torch-ext/gb10_qwen4_lowbit/prompt_gate.py",
    "torch-ext/gb10_qwen4_lowbit/device.ptx",
)
COEFFICIENTS = "5f34cef6cf7eac1d20030f8eea0a21edcfbbb071e4644cdfff808672a284ee60"


def source(rev=None):
    def read(path):
        if rev is None:
            return (ev.HERE / path).read_bytes()
        return subprocess.check_output(
            ["git", "show", rev + ":kernels/gb10-qwen4-lowbit/" + path], cwd=ev.ROOT
        )

    return {p: hashlib.sha256(read(p)).hexdigest() for p in SOURCES}


def verify(data, git=False):
    ev.check(
        set(data) == {"layers", "source", "checkpoint", "revision"}
        and data["checkpoint"] == ev.REVISION,
        "Wrong model",
    )
    rev = data["revision"]
    ev.check(
        len(rev) == 40 and all(c in "0123456789abcdef" for c in rev), "Invalid commit"
    )
    ev.check(set(data["source"]) == set(SOURCES), "Expected matching program files")
    for s in data["source"].values():
        ev.sha(s)
    if git:
        ev.check(data["source"] == source(rev), "Changed gate code")
    rows = data["layers"]
    ev.check(
        set(rows) == {str(i) for i in range(40) if i % 4 != 3}, "Wrong DeltaNet layers"
    )
    ev.check(
        ev.fingerprint({k: v["source"] for k, v in rows.items()}) == COEFFICIENTS,
        "Different coefficient bytes",
    )
    for r in rows.values():
        ev.check(
            set(r) == {"source", "count", "compact", "scale"}
            and all(
                type(r[k]) is int and r[k] == v
                for k, v in (
                    ("count", 32 * 65536),
                    ("compact", 32 * 10240 * 4),
                    ("scale", 65536 * 2),
                )
            ),
            "Wrong table size or code domain",
        )
    count = sum(r["count"] for r in rows.values())
    return {
        "comparisons": count,
        "full": count * 4,
        "compact": sum(r["compact"] for r in rows.values()),
        "sigmoid": rows["0"]["scale"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--file", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    print(verify(ev.read(a.file), a.git))
