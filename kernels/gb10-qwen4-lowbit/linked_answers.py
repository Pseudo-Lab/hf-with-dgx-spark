"""Post-generation checks for four deterministic structured responses.

Only strict equality to these answer forms is tested. A different but
equivalent program, or extra whitespace, does not pass this check.
This module never runs inside a decoder and imports no CUDA libraries.
"""

import argparse
import hashlib
import json
from pathlib import Path

import evidence as ev
import linked_int8_check as check

TOKENIZER = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
EOS = 248046


def digits(n):
    return [15 + int(c) for c in str(n)]


def fixtures():
    # Token IDs for the fixed separators permit checking the stored SHA
    # without weights, network or a tokenizer. --tokenizer also checks
    # *both* directions on whole strings, including all line boundaries.
    words = (("north", [9828, 2287]), ("east", [21863, 544]), ("west", [11, 10717]))
    lines = []
    for i in range(91, 171):
        word, suffix = words[(i - 91) % 3]
        lines.append((f"{i},{2 * i},{word}", [*digits(i), 11, *digits(2 * i), *suffix]))
    yield "csv", lines
    # This is one accepted answer form, chosen after inspecting the
    # recorded digest. Match every assignment, never execute model code.
    lines = []
    for i in range(96):
        ids = [
            1938,
            58,
            *digits(i),
            60,
            283,
            220,
            20,
            348,
            220,
            *digits(i),
            478,
            220,
            18,
        ]
        lines.append((f"table[{i}] = 5 * {i} + 3", ids))
    yield "series", lines
    lines = []
    for i in range(1, 76):
        code, token = ("A", 357) if i % 2 else ("B", 417)
        count = 10 + 2 * i
        lines.append(
            (
                f"{i} | {code} | {count}",
                [*digits(i), 735, token, 735, 220, *digits(count)],
            )
        )
    yield "korean", lines


def check_answers(data, tokenizer=None):
    proof = data["proof"]
    ev.check(
        proof["struct"]["structured"]["complete"] is True,
        "Expected all 200 JSON objects",
    )
    result = {"struct": 200}
    for name, lines in fixtures():
        text = "\n".join(s for s, _ in lines)
        ids = [value for _, row in lines for value in [*row, 198]]
        ids[-1] = EOS
        if tokenizer is not None:
            ev.check(
                tokenizer.encode(text, add_special_tokens=False).ids == ids[:-1]
                and tokenizer.decode(ids, skip_special_tokens=True) == text,
                "Recheck tokenization",
            )
        answer = proof[name]
        ev.check(
            answer["eos"] is True
            and answer["tokens"] == len(ids)
            and hashlib.sha256(json.dumps(ids).encode()).hexdigest()
            == answer["output"],
            "Changed answer " + name,
        )
        result[name] = len(lines)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--tokenizer", type=Path, help="Optional tokenizer-compat/tokenizer.json"
    )
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    tokenizer = None
    if a.tokenizer:
        from tokenizers import Tokenizer

        ev.check(
            hashlib.sha256(a.tokenizer.read_bytes()).hexdigest() == TOKENIZER,
            "Unknown tokenizer",
        )
        tokenizer = Tokenizer.from_file(str(a.tokenizer))
    data = ev.read(check.ROOT / "pair.json")
    check.report(data, check.ROOT.parent, a.git)
    print(check_answers(data, tokenizer))


if __name__ == "__main__":
    main()
