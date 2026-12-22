"""Run the linked lossless CLI on the original 98-token Basalt JSON request."""

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import accuracy
import evidence as ev
import generate
import linked_dense_check as check


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "fixtures", "folder"):
        p.add_argument(key, type=Path)
    opt = p.parse_args()
    d = ev.read(opt.folder / "measure.json")
    tokens = check.dense.bench.tokens(opt.fixtures)["struct"]
    content = (opt.fixtures / "struct.ids").read_text()
    ids = generate.parse_prompt_ids(content, 32768)
    ev.check(ids == list(tokens), "Changed 98 input IDs")
    sys.argv = [
        "generate.py",
        str(opt.root),
        "--profile",
        "lossless-plus",
        "--engine",
        "stream",
        "--jsonl",
        "--prompt-ids",
        "--reserve-gib",
        "20",
        "--rust-pack",
        "--mapped-grams",
        "--rust-attn-proj",
        "--rust-ple",
        "--rust-delta",
        "--rust-mtp7",
        "--rust-shortlist",
        "--window-limit",
        "16",
        "--periodic-fields",
        "--linked-bf16",
        "--linked-state",
        "--linked-vocab128",
        "--linked-qsa",
        "--expert-tile",
        "32",
        "--attn-tile",
        "32",
        "--rust-mixer",
        "--max-new-tokens",
        "8192",
        "--capacity",
        "32768",
        content,
    ]
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        generate.main()
    (row,) = [
        json.loads(x) for x in output.getvalue().splitlines() if x.startswith("{")
    ]
    pred = d["proof"]["struct"]
    ev.check(
        all(
            row[key] is True
            for key in (
                "prompt_ids",
                "linked_qsa",
                "linked_state",
                "linked_bf16",
                "linked_vocab32",
                "linked_vocab128",
                "rust_mixer",
            )
        )
        and row["paired_steps"] == d["route"]["struct"]["paired"]
        and not row["screen_head"]
        and row["screen_bits"] is None
        and row["prompt_tokens"] == len(ids)
        and row["eos"] == pred["eos"]
        and row["periodic_blocks"] == len(d["route"]["struct"]["cycles"])
        and len(row["generated_ids"]) == pred["tokens"]
        and accuracy.digest(row["generated_ids"]) == pred["output"],
        "Changed CLI settings or answer",
    )
    print(
        "verified CLI",
        len(ids),
        pred["tokens"],
        pred["output"],
        row["periodic_blocks"],
        len(row["paired_steps"]),
    )


if __name__ == "__main__":
    main()
