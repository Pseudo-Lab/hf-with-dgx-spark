"""Operator, operand order and matched numbers on fresh Korean additions."""

import hashlib

import addition

LEFT = (33, 42, 43, 44, 53, 92, 93, 94)
NAMES = ("word", "reversed", "symbol", "reversed-symbol")


def rights():
    old = {tuple(sorted(item)) for item in addition.questions()}
    choices = [
        y
        for y in range(10, 100)
        if y not in LEFT
        and y != 19
        and all(tuple(sorted((x, y))) not in old for x in LEFT)
    ]
    return sorted(
        choices,
        key=lambda y: (hashlib.sha256(f"gb10-op-v1|{y}".encode("ascii")).digest(), y),
    )[:16]


def cells():
    return [(x, y, name) for y in rights() for x in LEFT for name in NAMES]


def pair(x, y, name):
    if name not in NAMES:
        raise ValueError("Unknown addition template")
    return (y, x) if name.startswith("reversed") else (x, y)


def prompt(x, y, name):
    left, right = pair(x, y, name)
    term = addition.prompt(left, right)
    return term.replace(" 더하기 ", " + ") if name.endswith("symbol") else term
