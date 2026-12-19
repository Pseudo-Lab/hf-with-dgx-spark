"""Exercise --rust-32k on four real prompts and check the public JSONL interface."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import long_answers_check as audit
from long_answers_check import ev, text


def validate(controls, row, cap):
    key = f"{cap}-table"
    proof = audit.outputs(controls, key)
    ids = row["generated_ids"]
    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    ev.check(
        row["engine"] == "stream"
        and row["profile"] == "lossless-plus"
        and row["rust_pack"] is True
        and row["capacity"] == audit.CAP
        and row["prompt_tokens"] == text.LENGTH[cap]
        and row["rust_mixer"] is True
        and row["expert_tile"] == row["attn_tile"] == 32
        and row["proposal_depth"] == 7
        and row["mtp_bits"] == [8, 4]
        and row["screen_bits"] == 4
        and row["rust_screen"] is True
        and row["prefill_dispatch"] == audit.expected(key, "B")
        and len(ids) == proof["tokens"]
        and digest == proof["output"]
        and row["eos"] is proof["eos"],
        f"Mismatch in generator settings, dispatch or output for {key}",
    )
    return {
        "positions": text.LENGTH[cap],
        "ids": len(ids),
        "sha256": digest,
        "calls": row["prefill_dispatch"],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Local Qwen4-35B-A3B snapshot")
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    a.records, a.ranked = ev.OUT, audit.old.OUT
    _, controls = audit.control(a)
    command = [
        sys.executable,
        "-B",
        str(Path(__file__).with_name("generate.py")),
        str(a.root),
        "--rust-32k",
        "--max-new-tokens",
        "512",
        "--jsonl",
        *(text.prompt(cap, "table") for cap in text.LENGTH),
    ]
    raw = subprocess.check_output(command, encoding="utf-8")
    rows = raw.splitlines()
    for cap, line in zip(text.LENGTH, rows, strict=True):
        print(json.dumps(validate(controls, json.loads(line), cap), sort_keys=True))


if __name__ == "__main__":
    main()
