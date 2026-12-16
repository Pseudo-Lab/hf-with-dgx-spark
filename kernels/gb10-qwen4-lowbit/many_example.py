"""Check the two fixed-Qwen4 CLI examples in many-plan.md using only Python."""

import argparse
import json
import math
from pathlib import Path

from verify_example import digest, require

EXPECTED = "f0862e911b59c360aa6c3955c5f55273ca3113a8c15667aa95c85edb94638b34"
TIMING = (
    "batch_tok_s",
    "ttft_seconds",
    "total_seconds",
    "finished_seconds",
    "decode_tok_s",
)


def check(path, width):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    require(len(rows) == 81, "Expected the same 81 prompts")
    for start in range(0, len(rows), width):
        group = rows[start : start + width]
        count = sum(len(r["generated_ids"]) for r in group)
        for slot, row in enumerate(group):
            require(
                row["request_index"] == start + slot
                and row.pop("batch_size") == len(group)
                and row.pop("batch_index") == start // width
                and row.pop("slot") == slot
                and row.pop("batch_tokens") == count,
                "Invalid slot or batch",
            )
            require(
                all(math.isfinite(row[k]) and row[k] > 0 for k in TIMING)
                and row["ttft_seconds"]
                <= row["finished_seconds"]
                <= row["total_seconds"],
                "Invalid timing",
            )
            for key in TIMING:
                del row[key]
    require(digest(rows) == EXPECTED, "CLI output changed")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sixteen", type=Path)
    parser.add_argument("sixty_four", type=Path)
    args = parser.parse_args()
    original = check(args.sixteen, 16)
    require(original == check(args.sixty_four, 64), "Changed answer or engine")
    print(
        len(original),
        "requests and",
        sum(len(r["generated_ids"]) for r in original),
        "IDs match",
    )
