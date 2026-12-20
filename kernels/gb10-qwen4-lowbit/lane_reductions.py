"""Audit FP32 reduction orders on the four measured Qwen4 table switches.

Terms are squared differences in units of 2**-266. No floating point is
needed to identify the nearest entry or the exact sum. The replay rounds
the subtraction, square and each addition to IEEE binary32, ties to even.
Only aggregate counts, margins and fingerprints leave the local checkpoint.
"""

import argparse
import json
from collections import Counter
from functools import lru_cache
from math import comb, prod
from pathlib import Path

import evidence as ev
import lane_order_check as prior

check = ev.check
OUT = ev.OUT.parent / "lane-order" / "reductions.json"
PROOF = "f6a312ea5512c68766d6140d6910f25918d47f3b8a5b52a97fd9f78441eb8b01"


def units(word):
    """A finite BF16 as a signed multiple of its smallest subnormal."""
    check(type(word) is int and 0 <= word < 65536, "Expected a BF16 word")
    exp = word >> 7 & 255
    check(exp != 255, "Expected a finite BF16")
    magnitude = (word & 127) if not exp else (128 + (word & 127)) << (exp - 1)
    return -magnitude if word & 32768 else magnitude


def binary32(n, scale=266):
    """Round n * 2**-scale to binary32, returning the same integer units.

    Use only for nonnegative quantities. For a negative difference the
    sign is irrelevant because the very next operation is a square.
    """
    check(type(n) is int and n >= 0 and scale in (133, 266), "Bad fixed-point operand")
    drop = max(n.bit_length() - 24, scale - 149, 0)
    q, r = divmod(n, 1 << drop)
    half = 1 << drop
    if 2 * r > half or (2 * r == half and q & 1):
        q += 1
    result = q << drop
    check(result.bit_length() <= scale + 128, "FP32 overflow")
    return result


def terms(raw, grid):
    """Return the exact nearest error and the FP32 errors for each tag."""
    x = [units(w) for w in raw]
    check(len(x) == 8 and len(grid) == 16, "Expected eight inputs and 16 tags")
    exact = []
    rounded = []
    for row in grid:
        levels = [units(w) for w in row]
        check(len(levels) in (4, 8), "Bad grid width")
        d = [min(abs(a - b) for b in levels) for a in x]
        exact.append(sum(z * z for z in d))
        # Rounding and squaring are monotone on nonnegative numbers.
        rounded.append(tuple(binary32(binary32(z, 133) ** 2) for z in d))
    return exact, rounded


def splits(mask, ordered):
    """Choose the side with the least significant leaf to break symmetry."""
    if ordered:
        left = 0
        while mask:
            first = mask & -mask
            left |= first
            mask ^= first
            if mask:
                yield left, mask
        return
    first = mask & -mask
    part = (mask - 1) & mask
    while part:
        if part & first:
            yield part, mask ^ part
        part = (part - 1) & mask


def total(n, ordered):
    return comb(2 * n - 2, n - 1) // n if ordered else prod(range(1, 2 * n - 2, 2))


def bounds(terms):
    """Exact extrema for each row over all labeled addition trees."""

    @lru_cache(None)
    def visit(mask):
        if mask.bit_count() == 1:
            z = terms[mask.bit_length() - 1]
            return z, z
        choices = [(visit(a), visit(b)) for a, b in splits(mask, False)]
        return (
            binary32(min(x[0] + y[0] for x, y in choices)),
            binary32(max(x[1] + y[1] for x, y in choices)),
        )

    try:
        return visit((1 << len(terms)) - 1)
    finally:
        visit.cache_clear()


def distribution(x, y, *, ordered):
    """Use the same tree for both tags. Marginal ranges alone cannot count wins."""
    check(1 <= len(x) == len(y) <= 8, "Unexpected length")

    @lru_cache(None)
    def visit(mask):
        if mask.bit_count() == 1:
            j = mask.bit_length() - 1
            return Counter({(x[j], y[j]): 1})
        sums = Counter()
        for a, b in splits(mask, ordered):
            for (u, v), m in visit(a).items():
                for (w, z), n in visit(b).items():
                    sums[binary32(u + w), binary32(v + z)] += m * n
        return sums

    try:
        dist = visit((1 << len(x)) - 1)
        check(sum(dist.values()) == total(len(x), ordered), "Lost reduction tree")
        return dist
    finally:
        visit.cache_clear()


def counts(s, t, terms, ordered):
    d = distribution(terms[s], terms[t], ordered=ordered)
    a = sum(n for (x, y), n in d.items() if x < y)
    b = sum(n for (x, y), n in d.items() if x > y)
    ties = sum(d.values()) - a - b
    return {
        "serial_lower": a,
        "tree_lower": b,
        "tie": ties,
        "changed": b + ties * (s > t),
    }


def dyadic(n):
    """Return [odd coefficient, exponent] for n * 2**-266."""
    if not n:
        return [0, 0]
    d = (abs(n) & -abs(n)).bit_length() - 1
    return [n >> d, d - 266]


def probe(raw, grid, p, bits):
    check(
        all(p[k] == v for k, v in prior.observe(raw, grid).items()), "Different witness"
    )
    exact, fp = terms(raw, grid)
    serial, _, tree = p["tags"]
    # Replay two reference orders and cross-check all tags against the
    # independent scalar implementation that uses struct.pack('f').
    older = prior.scores(raw, grid)
    for tag, terms_ in enumerate(fp):
        v = 0
        for e in terms_:
            v = binary32(v + e)
        row = list(terms_)
        while len(row) > 1:
            row = [binary32(a + b) for a, b in zip(row[::2], row[1::2], strict=True)]
        for mode, score in (("serial_fp32", v), ("tree_fp32", row[0])):
            check(
                prior.as_bits(score * 2.0**-266) == older[mode][tag],
                "FP32 replay differs",
            )
    extrema = [bounds(t) for t in fp]
    other = [i for i in range(16) if i not in (serial, tree)]
    max_pair = max(extrema[i][1] for i in (serial, tree))
    margin = min(extrema[i][0] for i in other) - max_pair
    check(
        margin > 0 and min(exact[i] for i in other) > max(exact[serial], exact[tree]),
        "A third tag may win",
    )
    return {
        "bits": bits,
        "matrix": p["matrix"],
        "group": p["group"],
        "input": p["input_sha256"],
        "scores": p["result_sha256"],
        "serial": serial,
        "tree": tree,
        "exact": min(range(16), key=exact.__getitem__),
        "difference": dyadic(exact[tree] - exact[serial]),
        "margin": dyadic(margin),
        "fixed": counts(serial, tree, fp, True),
        "any_order": counts(serial, tree, fp, False),
    }


def verify_counts(c, ordered, s, t):
    check(
        set(c) == {"serial_lower", "tree_lower", "tie", "changed"}
        and all(type(v) is int and v >= 0 for v in c.values()),
        "Invalid counts",
    )
    check(
        c["serial_lower"] + c["tree_lower"] + c["tie"] == total(8, ordered)
        and c["changed"] == c["tree_lower"] + int(t < s) * c["tie"]
        and 0 < c["changed"] < total(8, ordered),
        "Contradictory switches",
    )


def references(inputs, git):
    rows = []
    for b in 2, 3:
        refs, _, cpu = prior.read(inputs, b, git)
        for p in prior.sites(cpu, b):
            rows.append((b, refs[4]["grids"][str(b)], p))
    check(len(rows) == 4, "Expected all four switches")
    return rows


def audit(data, refs):
    for row, (b, _, p) in zip(data, refs, strict=True):
        s, _, t = p["tags"]
        check(
            (
                row["bits"],
                row["matrix"],
                row["group"],
                row["serial"],
                row["tree"],
                row["input"],
                row["scores"],
            )
            == (
                b,
                p["matrix"],
                p["group"],
                s,
                t,
                p["input_sha256"],
                p["result_sha256"],
            ),
            "Wrong input or tag",
        )
        for k in ("difference", "margin"):
            coefficient, exp = row[k]
            check(
                type(coefficient) is int
                and type(exp) is int
                and coefficient % 2 == 1
                and -266 <= exp < 128,
                "Expected a nonzero dyadic",
            )
        check(
            row["margin"][0] > 0
            and row["exact"] == (t if row["difference"][0] < 0 else s),
            "Conflicting exact order",
        )
        verify_counts(row["fixed"], True, s, t)
        verify_counts(row["any_order"], False, s, t)
        check(
            all(row["fixed"][k] <= row["any_order"][k] for k in row["fixed"]),
            "Missing ordered subtrees",
        )
    check(ev.fingerprint(data) == PROOF, "Different aggregate counts")
    return data


def reproduce(model, refs):
    return audit(
        [
            probe(prior.extract(model, p["matrix"], p["group"]), grid, p, b)
            for b, grid, p in refs
        ],
        refs,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="Recompute with four rows of the original local model",
    )
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", type=Path, help="Save a fresh replay in a new file")
    a = p.parse_args()
    refs = references(a.inputs, a.git)
    if a.write and not a.checkpoint:
        p.error("--write requires --checkpoint")
    if a.checkpoint:
        data = reproduce(a.checkpoint, refs)
        if a.write:
            with a.write.open("x") as f:
                json.dump(data, f, indent=2, allow_nan=False)
                f.write("\n")
        else:
            check(
                data == ev.read(a.inputs / "lane-order" / OUT.name),
                "Different model replay",
            )
    else:
        data = audit(ev.read(a.inputs / "lane-order" / OUT.name), refs)
    for r in data:
        print(
            r["matrix"],
            r["exact"],
            r["difference"],
            r["fixed"]["changed"],
            r["any_order"]["changed"],
        )


if __name__ == "__main__":
    main()
