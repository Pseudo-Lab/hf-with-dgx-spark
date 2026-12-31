"""A fixed independent Korean addition panel, balanced by both carries."""

import hashlib
import re
from math import comb

import queue_arithmetic_check as original


def questions():
    buckets = {(t, u): [] for t in (False, True) for u in (False, True)}
    for a in range(10, 100):
        for b in range(a + 1, 100):
            if 19 in (a, b):
                continue
            key = hashlib.sha256(f"gb10-add-v1|{a}|{b}".encode("ascii")).digest()
            buckets[(a + b >= 100, a % 10 + b % 10 >= 10)].append((key, a, b))
    groups = [sorted(block)[:64] for block in buckets.values()]
    result = []
    for i, items in enumerate(zip(*groups, strict=True)):
        for _, a, b in items:
            result.append((a, b) if i % 2 == 0 else (b, a))
    return result


def prompt(a, b):
    return f"{a} 더하기 {b}의 값을 아라비아 숫자로만 답해 주세요."


def ids(anchor, a, b):
    # The number slots in the locked, non-thinking 42-token chat template.
    return (
        anchor[:16]
        + original.digits(str(a))
        + anchor[18:21]
        + original.digits(str(b))
        + anchor[23:]
    )


def number(a, b, text, eos):
    if not eos:
        return None
    # Entire string, exact operands when an expression is present. Never
    # accept a stray correct substring or evaluate generated text.
    pattern = rf"(?:{a}\s*(?:\+|더하기)\s*{b}\s*=\s*)?(?:([0-9]+)|\*\*([0-9]+)\*\*)"
    m = re.fullmatch(pattern, text.strip())
    return int(m[1] or m[2]) if m else None


def paired(reference, other):
    changed = [(a, b) for a, b in zip(reference, other, strict=True) if a != b]
    wins = sum(b for _, b in changed)
    n = len(changed)
    losses = n - wins
    p = min(1.0, (2 * sum(comb(n, i) for i in range(min(wins, losses) + 1))) / (1 << n))
    return {
        "wins": wins,
        "losses": losses,
        "difference_pp": 100 * (wins - losses) / len(reference),
        "p_two_sided": p,
    }
