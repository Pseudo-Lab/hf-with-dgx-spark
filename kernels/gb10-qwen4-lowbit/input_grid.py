"""Pinned community inputs. Parse only data, not external runners or model programs."""

import hashlib
import json
from pathlib import Path

import public_suite as suite

TENSORFOLD = "https://github.com/tonyd2wild/Qwen4-35B-A3B-DGX-Spark/blob/d7c3e1bf7fcf55a54570e03f47ed7ad4f0d4e986/tensorfold/prompts/suite.json"
NINFER = "https://github.com/Neroued/ninfer/blob/c64a4600f9603ab41c2455845907d754b33c495b/examples/cli/messages/scenario_structured_jsonl.json"
SOURCES = {
    "suite.json": (
        TENSORFOLD,
        "69a5140181578f4ad4254965e5dfc8eae4f829685540db2bd751e327b640b96c",
    ),
    "scenario_structured_jsonl.json": (
        NINFER,
        "2cf0c34853c8fe66851c2aabf57e8e3fa8e8c197b0c6c8305dac589e09900d2b",
    ),
}


def load(folder):
    def read(name):
        raw = (Path(folder) / name).read_bytes()
        if hashlib.sha256(raw).hexdigest() != SOURCES[name][1]:
            raise ValueError("Unexpected bytes in " + name)
        return json.loads(raw)

    rows = read("suite.json")["prompts"]
    if len(rows) != 16:
        raise ValueError("Expected 16 fixed TensorFold prompts")
    return rows + [
        {
            "messages": read("scenario_structured_jsonl.json"),
            "type": "SATURATION",
            "id": "scenario_structured_jsonl",
        }
    ]


def encode(tok, prompt):
    return tok.apply_chat_template(
        prompt["messages"],
        tools=prompt.get("tools"),
        enable_thinking=False,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )["input_ids"]


def size(task):
    return 8192 if task == "SATURATION" else 1024 if task in ("CODE", "MATH") else 512


def grid(tok, folder):
    for row in load(folder):
        ids = encode(tok, row)
        yield (
            row,
            ids,
            {
                "name": row["id"],
                "category": row["type"],
                "prompt_tokens": len(ids),
                "ids_sha256": suite.ids_sha(ids),
                "max_tokens": size(row["type"]),
            },
        )


EXPECTED = "d5f104721e83e8c9f5471a9e18001bad33631330a675ea503c6909f85e90b3f7"


def audit(rows):
    import evidence as ev

    if len(rows) != 17 or ev.fingerprint(rows) != EXPECTED:
        raise ValueError("Different prompt IDs, order, tokenization or decoding limits")
    return rows


if __name__ == "__main__":
    import argparse

    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(
        args.root / "tokenizer-compat", local_files_only=True
    )
    inputs = audit([row for _, _, row in grid(tokenizer, args.folder)])
    for row in inputs:
        print(row["name"], row["prompt_tokens"], row["max_tokens"], row["ids_sha256"])
    print("verified", EXPECTED)
