"""Rebuild short code conversations locally. Store hashes, never source solutions.

See Magnitude 0.3.20, inference/evaluation/fixtures/src/magnitude_fixtures/
bigcodebench.py at the revision below for the lane convention and system prompt.
The history selector below is an independent linear scan. The local Transformers
tokenizer renders the inputs. The last task's answer is never served.
"""

import argparse
import hashlib
import json
from pathlib import Path

import evidence as ev

VERSION = "85dcc5a8670583b4e03d831deba66f7184b13335"
DATASET = "b74c0d0bf70d2c0bc459be537895cca163007f1a"
PATH = "data/v0.1.4-00000-of-00001.parquet"
SHA = "d9a4965821c9507ebdfb551c288656b2d5fe553234f5183044333ca8a4018267"
SYSTEM = "Coding session {lane}. For each request, write only the self-contained Python implementation in a single fenced ```python block, with no explanation."
BUDGET = 4096
LIMIT = 1024
LANES = 4
OUT = ev.OUT.parent / "code4k"
STAMP = "96103e9c8a5d73dcbfcc9097c465b735ba2ed4acf045b776221800e0185b4de8"


def tasks(folder):
    path = folder / PATH
    ev.check(
        hashlib.sha256(path.read_bytes()).hexdigest() == SHA, "Wrong BigCodeBench file"
    )
    import pyarrow.parquet as pq

    return pq.read_table(
        path,
        columns=["task_id", "instruct_prompt", "code_prompt", "canonical_solution"],
    ).to_pylist()


def turn(t):
    user = t["instruct_prompt"].strip()
    code = t["code_prompt"] + t["canonical_solution"].rstrip()
    return [
        {"role": "user", "content": user},
        {"role": "assistant", "content": "```python\n" + code + "\n```"},
    ]


def fit(source, lane, render, budget=BUDGET):
    """Size with the scored answer, then strip it before generation."""
    ev.check(type(lane) is int and 0 <= lane < len(source) - 1, "Invalid conversation")
    probe = len(source) - 1 - lane
    system = {"role": "system", "content": SYSTEM.format(lane=lane)}
    span = turn(source[probe])
    size = len(render([system, *span], False))
    ev.check(0 < size <= budget, "Probe does not fit")
    for earlier in range(probe - 1, -1, -1):
        candidate = turn(source[earlier]) + span
        expanded = len(render([system, *candidate], False))
        ev.check(expanded > size, "Expected increasing history lengths")
        if expanded > budget:
            break
        span = candidate
        size = expanded
    else:
        raise ValueError("Insufficient history")
    messages = [system, *span[:-1]]
    ev.check(messages[-1]["role"] == "user", "Leaked a solution")
    ids = render(messages, True)
    ev.check(0 < len(ids) <= budget, "Served prompt is too long")
    meta = {
        "lane": lane,
        "task": source[probe]["task_id"],
        "history": len(span) // 2 - 1,
        "length": len(ids),
        "sized": size,
        "next": expanded,
        "prefix": ev.fingerprint(messages),
        "input": ev.fingerprint(ids),
    }
    return ids, meta


def examples(tok, folder):
    source = tasks(folder)

    def render(messages, generate):
        return tok.apply_chat_template(
            messages,
            enable_thinking=False,
            tokenize=True,
            add_generation_prompt=generate,
            return_dict=True,
        )["input_ids"]

    groups = [fit(source, i, render) for i in range(LANES)]
    meta = {
        "template": "code:4k",
        "limit": LIMIT,
        "version": VERSION,
        "dataset": DATASET,
        "file": PATH,
        "sha": SHA,
        "checkpoint": ev.REVISION,
        "thinking": False,
        "rows": [x[1] for x in groups],
    }
    return [x[0] for x in groups], meta


def validate(meta):
    ev.check(
        ev.fingerprint(meta) == STAMP, "Changed input selection, tokenizer or source"
    )
    ev.check(len(meta["rows"]) == LANES, "Missing lane")
    for i, r in enumerate(meta["rows"]):
        ev.check(
            r["lane"] == i
            and 0 < r["length"] < r["sized"] <= BUDGET < r["next"]
            and r["history"] > 0,
            "Wrong length",
        )
        ev.sha(r["input"])
        ev.sha(r["prefix"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rebuild", nargs=2, metavar=("ROOT", "DATA"), type=Path)
    p.add_argument("--output", type=Path, default=OUT / "inputs.json")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.rebuild:
        from transformers import AutoTokenizer

        root, folder = a.rebuild
        tok = AutoTokenizer.from_pretrained(
            root / "tokenizer-compat", local_files_only=True
        )
        _, meta = examples(tok, folder)
        validate(meta)
        if a.write:
            a.output.parent.mkdir(parents=True, exist_ok=True)
            a.output.write_text(json.dumps(meta, indent=2) + "\n")
        ev.check(ev.read(a.output) == meta, "Stale workload")
    elif a.write:
        p.error("--write requires --rebuild")
    data = ev.read(a.output)
    validate(data)
    print(
        "checked",
        len(data["rows"]),
        "coding prompts",
        sum(x["length"] for x in data["rows"]),
    )


if __name__ == "__main__":
    main()
