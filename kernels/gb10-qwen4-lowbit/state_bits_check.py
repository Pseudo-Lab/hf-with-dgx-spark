"""Validate reversible FP32 exponent windows, state transitions and ABBA timings."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import evidence as ev
import mixed_panel_check as panels
import predicated_check as base
import row_norm_check as norm
import state_period_check as period
import state_vector_check as state
import vocab32_check as wide

OUT = wide.OUT.parent / "state-bits"
ORDER = ("vector", "packed")
TRIALS = ORDER + ORDER[::-1]
SOURCES = norm.SOURCES | period.SOURCES | {"state_bits_run.py", "state_bits_check.py"}
options = base.options
inputs = base.inputs
PATH = "kernels/gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/device.ptx"
ATTN = "6b5fb6253d67935882501c6436d3f8218cab2c15d3730db62c8b9c27a0207e4a"
LOWBIT = "f89312a2b9d8b7815ec4f6b9dab8d94c0a9908b179a1d20a70f5debf292a1782"
GROUPS = 30 * wide.N * 32 * 64
UPDATES = wide.LIMIT - 1
COMMITS = UPDATES // 8


def volume(raw):
    """Logical state traffic for updates only, excluding final layout restore.

    A tag covers 256 words. Count each tag once per read or write,
    irrespective of sector fan-out or cache effects. The first eight
    reads are in the ordinary layout. The last write feeds seven reads.
    """
    ev.check(
        len(raw) == COMMITS and all(type(n) is int and 0 <= n <= GROUPS for n in raw),
        "Wrong number of literal groups",
    )
    encoded = [GROUPS - n for n in raw]
    traffic = (UPDATES + COMMITS) * GROUPS * 1024
    tags = (UPDATES - 8 + COMMITS) * GROUPS
    payload = sum(
        count * 128 * (1 + min(8, UPDATES - i * 8))
        for i, count in enumerate(encoded, 1)
    )
    return {
        "commits": COMMITS,
        "groups": GROUPS * COMMITS,
        "compact": sum(encoded),
        "fraction": sum(encoded) / (GROUPS * COMMITS),
        "vector_bytes": traffic,
        "tag_bytes": tags,
        "packed_bytes": traffic - payload + tags,
        "fraction_saved": (payload - tags) / traffic,
    }


def micro(d, ref, n):
    steps = period.series(extended=True)[0]
    calls = steps * period.LAYERS
    ev.check(
        d["positions"] == ref["positions"] == n
        and d["counts"] == ref["counts"] == period.counts(n, steps)
        and d["inputs"] == ref["inputs"]
        and d["reference"] == ref["reference"]
        and set(d["checks"]) == set(ORDER)
        and len(d["trials"]) == 16,
        "Changed sequence or reference",
    )
    for k, symbol in zip(ORDER, ("batch_delta16_v8", "batch_delta16_e8"), strict=True):
        item = d["checks"][k]
        ev.check(
            item["calls"] == {symbol: calls}
            and item["observed"] == ref["reference"]
            and item["extra_bytes"] == 4 + 7 * period.LAYERS * n * 32 * 260 * 4
            and item["matches"] == 16,
            "Unexpected output, FP32 state or graph",
        )
    samples = {k: [] for k in ORDER}
    for i, trial in enumerate(d["trials"]):
        for expected, (k, t) in zip(
            ORDER[:: 1 if i % 2 == 0 else -1], trial, strict=True
        ):
            ev.check(k == expected and period.valid(t), "Changed order or time")
            samples[k].append(t)
    a, b = samples.values()
    pairs = [sum(a[j : j + 2]) / sum(b[j : j + 2]) for j in range(0, 16, 2)]
    return {
        "us": [sum(t) / (16000 * calls) for t in (a, b)],
        "pairs": pairs,
        "wins": sum(v > 1 for v in pairs),
        "speedup": sum(a) / sum(b),
    }


def audit(d, source, git):
    gold = base.target(d, source, git, SOURCES, ORDER)
    ev.check(d["attention_ptx"] == ATTN, "Wrong attention device module")
    if git:
        rev = d["build"][period.summarize.ATTN.name]["kernel"]["commit"]
        obj = subprocess.check_output(["git", "show", rev + ":" + PATH], cwd=ev.HERE)
        ev.check(hashlib.sha256(obj).hexdigest() == ATTN, "Changed attention module")
        base.ptx(rev, LOWBIT)
    for tag in ORDER:
        row = d["arms"][tag]
        wide.arm(
            row,
            wide.settings("p8-wide"),
            vector=True,
            tiles=True,
            mixed=True,
            pack_exponents=tag == "packed",
        )
        norm.layout(row, True)
        state.validate_gather(row["gather_grid"], True)
        state.modes("vector", row["steps"])
        wide.proof(gold, row["proof"])
    for trial in d["runs"]:
        wide.timing(gold, trial)
    result = panels.summary(d["runs"], order=ORDER)
    result["traffic"] = volume(d["raw"])
    root = period.OUTPUT.parent
    horizon = ev.read(root / "state-horizon/result.json")
    period.audit(horizon, root, git, extended=True)
    result["micro"] = {
        str(n): micro(item, ref, n)
        for n, item, ref in zip(
            period.SLOTS, d["micro"], horizon["groups"], strict=True
        )
    }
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
    ev.check(ev.read(path) == result, "Stale exponent results")
    print("Lossless state", result)


if __name__ == "__main__":
    main()
