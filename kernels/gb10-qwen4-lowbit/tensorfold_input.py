"""Build a private raw token deck common to the GB10 comparisons."""

import argparse
import json
from pathlib import Path

import evidence as ev
import peer_text
import velo_score


def deck(common, sources, tok):
    data = json.loads(Path(common).read_text())
    ev.check(
        ev.fingerprint(data) == velo_score.INPUT,
        "Different public, Korean, JSON or fixed requests",
    )
    data["cases_peer"] = []
    for _, tokens, case in peer_text.inputs(sources, tok):
        data["cases_peer"].append(
            {
                "ids": tokens,
                "n": case["max_tokens"],
                "ids_sha256": case["ids_sha256"],
                "tag": case["name"],
            }
        )
    return data


if __name__ == "__main__":
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("common", type=Path)
    ap.add_argument("sources", type=Path)
    ap.add_argument("private", type=Path)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(
        a.checkpoint / "tokenizer-compat", local_files_only=True
    )
    data = deck(a.common, a.sources, tok)
    print(ev.fingerprint(data), len(data["cases_peer"]))
    a.private.write_text(json.dumps(data, sort_keys=True, allow_nan=False))
