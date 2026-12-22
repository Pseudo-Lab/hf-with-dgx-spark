"""Recheck the two public channel4 examples without loading model weights."""

import argparse
import json
import math
from pathlib import Path

from verify_example import digest, require

EXAMPLES = {
    None: (
        "43c7c8b4f35c167149079ec03258f06e7cf6504a67d687d675f918bedde0d4a3",
        "adbecb6ab0175d439b27e986b8d3a56ee6acb5f8e05d4b61287107e53fd439cc",
    ),
    32768: (
        "1cedd207d30868ac7c649ac386972c1dc6ab89781e9c1fabc869b6717a6ce6b7",
        "1bd17322b0dae357e1242acbd815a8caf0a6e6d55e5c1be9acb01b6cb623fe30",
    ),
}


def stable(row, *, cached, prefix):
    """Timing varies. Keep text, IDs, device options, byte counts and proposals."""
    item = dict(row)
    for field in ("ttft_seconds", "decode_tok_s", "total_seconds"):
        x = item.pop(field, None)
        require(
            type(x) in (int, float) and math.isfinite(x) and x > 0,
            "Missing or invalid timing",
        )
    require(
        item["profile"] == ("user-cache" if cached else "channel4"),
        "Choose --cached only with a cached run",
    )
    require(
        prefix in EXAMPLES and item.get("draft_ko_prefix") == prefix,
        "Unexpected draft vocabulary",
    )
    item["profile"] = "user-cache"
    return item


def verify(path, *, cached, prefix):
    rows = [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines()]
    expected = EXAMPLES[prefix]
    require(len(rows) == len(expected), "Use both channel4 examples in order")
    for i, (row, fingerprint) in enumerate(zip(rows, expected, strict=True), 1):
        actual = digest(stable(row, cached=cached, prefix=prefix))
        require(
            actual == fingerprint,
            f"Changed channel4 output or proposal count on request {i}",
        )
    print("Both channel4 responses, token IDs and proposal counts match")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--cached", action="store_true")
    parser.add_argument("--draft-ko-prefix", type=int, choices=(32768,))
    args = parser.parse_args()
    verify(args.path, cached=args.cached, prefix=args.draft_ko_prefix)
