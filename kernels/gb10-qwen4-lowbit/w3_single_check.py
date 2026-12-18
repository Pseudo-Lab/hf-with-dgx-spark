"""Check one-row W3 expert launches and unchanged 128-prompt prefill outputs."""

import argparse
import json
from pathlib import Path
from statistics import median

import evidence as ev
import predicated_check
import prefill_chunk_check as chunk
import retrieval_check

OUT = chunk.OUT.parent / "w3-single"
SOURCES = chunk.SOURCES | {
    "w3_single_run.py",
    "w3_single_check.py",
    "src/single_down.rs",
    "src/w3.rs",
    "src/prefill.rs",
    "torch-ext/gb10_qwen4_lowbit/kernels.py",
    "torch-ext/gb10_qwen4_lowbit/dense.py",
    "torch-ext/gb10_qwen4_lowbit/front.py",
}
LOWBIT = "3a3fcdfc872bd7ea661952df065f8f35e0a46a4f34724e0ccd25027e56130fd4"
PROFILES = {f"{name}{n}": (n, "chunk") for n in (8, 16) for name in ("triton", "rust")}
ORDER = (list(PROFILES) + list(reversed(PROFILES))) * 2
CALLS = chunk.CALLS + ("w3_one_down",)
KINDS = ("triton", "rust")
MICRO = (KINDS + KINDS[::-1]) * 4
options = chunk.options
inputs = chunk.inputs


def scope(api, mode):
    return api.front.w3_single_down(mode.startswith("rust"))


def expected(mode):
    width, _ = PROFILES[mode]
    return chunk.expected(f"chunk{width}") | {
        "w3_one_down": (128 // width) * 40 if mode.startswith("rust") else 0
    }


def trial(row, mode, prior, proof=False):
    ev.check(row["mode"] == mode, "Wrong projection mode")
    previous = "chunk" + str(PROFILES[mode][0])
    item = dict(row, mode=previous)
    if proof:
        ev.check(
            row["calls"] == expected(mode)
            and all(type(v) is int for v in row["calls"].values()),
            "Missing projection calls",
        )
        item["calls"] = {k: row["calls"][k] for k in chunk.CALLS}
    chunk.trial(item, previous, prior, proof)


def measured(m):
    ev.check(len(m["layers"]) == 40 and m["ptx"] == LOWBIT, "Wrong code or layer count")
    count = 0
    for row in m["layers"]:
        for key in ("input", "slots", "reference"):
            ev.sha(row[key])
        ev.check(
            row["reference"] == row["triton"] == row["rust"]
            and chunk.group.positive(row["active"])
            and chunk.group.positive(row["jobs"])
            and row["active"] <= min(256, row["jobs"])
            and row["jobs"] <= 8 * row["active"],
            "Incomplete job coverage or changed output",
        )
        count += row["jobs"]
    values = {k: [] for k in KINDS}
    for (method, elapsed), kind in zip(m["times"], MICRO, strict=True):
        ev.check(
            kind == method
            and type(elapsed) in (int, float)
            and 0 < elapsed < float("inf"),
            "Invalid event time or order",
        )
        values[kind].append(elapsed)
    a, b = (values[k] for k in KINDS)
    return {
        "jobs": count,
        "elements": count * 2048,
        "ms": [median(a), median(b)],
        "ratio": median(a) / median(b),
        "wins": sum(x > y for x, y in zip(a, b, strict=True)),
    }


def audit(d, source, git):
    refs, prior, cuts = source
    retrieval_check.provenance(
        d, refs[0], SOURCES, git, builds=chunk.group.search_check.BUILDS
    )
    ev.check(
        d["parents"] == [prior["verified"], cuts["verified"]]
        and d["input_hash"] == ev.fingerprint(prior["inputs"])
        and d["source"] == prior["source"]
        and d["limit"] == chunk.group.LIMIT
        and d["settings"] == prior["settings"]
        and d["calls"] == prior["calls"]
        and chunk.group.positive(d["peak"])
        and d["peak"] < 74 * 2**30,
        "Different decoder or source",
    )
    if git:
        predicated_check.ptx(d["build"][ev.HERE.name]["kernel"]["commit"], LOWBIT)
    for row, mode in zip(d["proofs"], PROFILES, strict=True):
        trial(row, mode, prior, True)
    for row, mode in zip(d["runs"], ORDER, strict=True):
        trial(row, mode, prior)
    result = {
        mode: chunk.group.stats([r for r in d["runs"] if r["mode"] == mode])
        for mode in PROFILES
    }
    for width in (8, 16):
        a, b = (result[name + str(width)] for name in KINDS)
        b["speedup"] = a["seconds"] / b["seconds"]
        b["pairs"] = [x / y for x, y in zip(a["runs"], b["runs"], strict=True)]
    result["rust8"]["micro"] = measured(d["micro"])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    options(p)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = audit(ev.read(a.folder / "result.json"), inputs(a), a.git)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(result == ev.read(path), "Stale singleton measurements")
    print(result["rust8"]["micro"])


if __name__ == "__main__":
    main()
