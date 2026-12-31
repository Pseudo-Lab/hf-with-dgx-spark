"""Verify completions on the pinned JSONL fixture. Never run generated code or tools."""

import json
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from itertools import pairwise

NUMBERS = ("prompt_tokens", "completion_tokens", "decode_tok_s", "mtp_acceptance")
KEYS = {"id", "model", "status", "tags", *NUMBERS}


def unique(pairs):
    if len({k for k, _ in pairs}) != len(pairs):
        raise ValueError("Duplicate field")
    return dict(pairs)


def bad(value):
    raise ValueError("Non-JSON value " + value)


def fixture(text):
    """Check strict records and the explicitly stated ordering independently.

    The prompt does not prescribe initial numbers, steps or which model to
    put first. Accept either phase of a two-model alternation. Check each
    five-record block for a 4:1 status split, independent of its phase.
    """
    rows = text.removesuffix("\n").split("\n") if text else []
    parsed = schema = ordered = status = alternate = prefix = 0
    first = None
    docs = []
    for i, line in enumerate(rows):
        try:
            d = json.loads(
                line, object_pairs_hook=unique, parse_constant=bad, parse_float=Decimal
            )
        except (ValueError, InvalidOperation, RecursionError):
            continue
        parsed += 1
        if (
            type(d) is not dict
            or d.keys() != KEYS
            or type(d["id"]) is not str
            or d["model"] not in ("synthetic-model-a", "synthetic-model-b")
            or d["status"] not in ("ok", "warn")
            or d["tags"] != ["synthetic", "fixture"]
            or any(type(d[k]) is not int or d[k] < 0 for k in NUMBERS[:2])
            or any(
                type(d[k]) not in (int, Decimal)
                or not Decimal(d[k]).is_finite()
                or abs(Decimal(d[k]).adjusted()) > 256
                or len(Decimal(d[k]).as_tuple().digits) > 128
                for k in NUMBERS
            )
        ):
            continue
        schema += 1
        if first is None:
            first = i, d["model"]
        m = (d["model"] == first[1]) == ((i - first[0]) % 2 == 0)
        alternate += int(m)
        right = d["id"] == f"RUN-{i + 1:04d}" and i < 160
        ordered += int(right)
        if m and right and prefix == i:
            prefix += 1
        docs.append(d)
    blocks = len(docs) // 5
    for j in range(0, 5 * blocks, 5):
        status += int(sum(d["status"] == "ok" for d in docs[j : j + 5]) == 4)

    def progression(k):
        ns = [Fraction(d[k]) for d in docs]
        return len(ns) >= 3 and all(b - a == ns[1] - ns[0] for a, b in pairwise(ns))

    progressions = {k: progression(k) for k in NUMBERS}
    return {
        "lines": len(rows),
        "parsed": parsed,
        "schema": schema,
        "ordered": ordered,
        "alternating": alternate,
        "prefix": prefix,
        "status_blocks": status,
        "progressions": progressions,
        "complete": len(rows) == prefix == 160
        and status == 32
        and all(progressions.values()),
    }


def valid(result):
    """Audit arithmetic invariants without needing the private answer file."""
    if not isinstance(result, dict) or result.keys() != fixture("").keys():
        return False
    nums = [
        "lines",
        "parsed",
        "schema",
        "ordered",
        "alternating",
        "prefix",
        "status_blocks",
    ]
    if any(type(result[k]) is not int or result[k] < 0 for k in nums):
        return False
    prog = result["progressions"]
    if (
        not isinstance(prog, dict)
        or prog.keys() != set(NUMBERS)
        or not all(type(v) is bool for v in prog.values())
    ):
        return False
    full = (
        result["lines"] == result["prefix"] == 160
        and result["status_blocks"] == 32
        and all(prog.values())
    )
    return (
        result["prefix"] <= result["ordered"] <= min(result["schema"], 160)
        and result["prefix"]
        <= result["alternating"]
        <= result["schema"]
        <= result["parsed"]
        <= result["lines"]
        and result["status_blocks"] <= result["schema"] // 5
        and (result["schema"] >= 3 or not any(prog.values()))
        and result["complete"] is full
    )
