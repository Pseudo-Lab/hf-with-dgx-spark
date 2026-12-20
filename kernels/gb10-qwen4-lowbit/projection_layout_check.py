"""Independent checks for projection rounding and BF16 address controls."""

import argparse
import hashlib
import re
from collections import Counter
from pathlib import Path

import evidence as ev
import summarize
from evidence import check
from gate_round_check import values

from projection_layout import OFFSETS, SHAPES, WIDTHS, order, packed, triples, words

BEFORE = (
    "487ab31eccbfc0fe22b6fec38077c9233aee31bf",
    "3c76e0253e105a7c8b7d040d43e72614398a31647f76e8215a31320b0b0e21a9",
)
AFTER = (
    "85fc84421e9ea595f22fb723d37b2719549f0031",
    "781eafb848495898eb4ec9047cc521387c864fb0f48ca66a1a00e9b89294ae44",
)
PROBE = "4444dda9174573d72d743fb434522624995678bcd00ae4fcae649894be298f31"
PREVIOUS = "94dae7a3cfd1f3c95ea3bbfb7f237b9f769c3cfdf0107a468f1959d033840f47"
OUT = ev.OUT.parent / "projection-layout"


def tiny(corrected):
    """Recreate the printed mismatch counts under both arithmetic policies."""
    a, b = values(True), values(False)
    lines = []

    def add(*x):
        lines.append(" ".join(map(str, x)))

    for m, k in SHAPES:
        errors = [
            sum(x[j % 24] != y[j % 24] for j in range(m))
            for x, y in zip(a, b, strict=True)
        ]
        control = sum(errors) * 4
        first = 0 if corrected else errors[0]
        curve = [first] + [0] * 15
        add("tiny_control", m, k, control)
        for address in (0, 2):
            add("tiny_torch", m, k, address, 0, control)
        for vec in (False, True):
            for use in (False,) if vec else (False, True):
                add("tiny_projection", m, k, vec, use, curve)
            if k == 4096:
                add("tiny_noshare", m, k, vec, first)
            if m == 8192:
                add("tiny_qkv", vec, curve)
    add("tiny complete")
    return lines


def controls(before, after):
    check(hashlib.sha256(before).hexdigest() == PREVIOUS, "Wrong unmodified run")
    left = before.decode("ascii").splitlines()
    right = after.decode("ascii").splitlines()
    for lines, fixed in ((left, False), (right, True)):
        check(
            [s for s in lines if s.startswith("tiny")] == tiny(fixed),
            "Subnormal rounding changed",
        )

    def other(seq):
        return [s for s in seq if not s.startswith("tiny")]

    check(
        other(right) == other(left) and right[-1] == "order complete",
        "Changed address traces or incomplete run",
    )
    # Every reported mismatch belongs to one of the offset controls.
    # Each coordinate is printed once, at the shortest disagreeing prefix.
    seeds = Counter()
    for s in right:
        if s.startswith("elt "):
            e = re.fullmatch(
                r"elt (\d+) O (\d+) (\d+) (\d+) \{'unaligned': '(0x\w+)', 'aligned': '(0x\w+)', 'old': '(0x\w+)', 'new': '(0x\w+)'\} fma \('(0x\w+)', '(0x\w+)'\) mad \('(0x\w+)', '(0x\w+)'\)",
                s,
            )
            check(e is not None, "Bad witness")
            seed, n, i, j = map(int, e.groups()[:4])
            bad, ref, old, new, fma, u, mad, v = [int(x, 16) for x in e.groups()[4:]]
            rounded = (fma + 32767 + ((fma >> 16) & 1)) >> 16
            check(
                n == i + 1
                and 0 <= i < 8
                and 0 <= j < 2048
                and bad != ref == old == new == u == v == rounded
                and mad == fma,
                "Unexpected arithmetic cause",
            )
            seeds[seed] += 1
    check(seeds == {741: 4, 742: 3, 1261: 2}, "Missing witnesses")
    return {
        (int(t[1]), int(t[3])): (int(t[4]), t[5], int(t[6]))
        for s in right
        if s.startswith("order ") and s != "order complete"
        for t in [s.split()]
    }


def unpack(stream, m):
    check(
        isinstance(stream, str)
        and re.fullmatch("[0-9a-f]+", stream)
        and len(stream) * 4 == m,
        "Invalid sequence",
    )
    return [(b >> i) & 1 for b in bytes.fromhex(stream) for i in range(8)]


def audit(data, old):
    check(set(data["records"]) == {str(m) for m, _ in SHAPES}, "Missing projection")
    summary = {}
    for (m, k), cols in triples():
        part = data["records"][str(m)]
        refs = [order(t, 16) for t in cols]
        ref = words(refs)
        seq = {}
        for key, bits in part["sequences"].items():
            vals = unpack(bits, m)
            check(
                words(vals) == key and packed(vals) == bits, "Damaged projection values"
            )
            seq[key] = vals
        check(ref in seq and seq[ref] == refs, "Missing canonical aligned reduction")
        table = part["rows"]
        checks = 2 * len(WIDTHS)
        pairs = [(w, a) for w in OFFSETS for a in OFFSETS]
        check(
            len(table) == len(pairs) and {z[2] for z in table} == set(seq),
            "Missing offsets",
        )
        for (w, a), row in zip(pairs, table, strict=True):
            check(
                row[:2] == [w, a] and len(row) == 4 and row[3] == [0] * checks,
                "GB10 Rust address mismatch",
            )
            key = row[2]
            vals = seq[key]
            if not w % 8 and not a % 8:
                check(key == ref, "Changed aligned control")
            if w == 0 and a != 7:
                delta = sum(x != y for x, y in zip(refs, vals, strict=True))
                check((sum(vals), key, delta) == old[m, a], "Changed activation probe")
            if w == 0 and a % 2:
                prediction = [order(t, 32 if m == 2048 else 16) for t in cols]
                check(vals == prediction, "Changed odd-offset arithmetic")
        summary[str(m)] = {
            "ordered_pairs": len(pairs),
            "different": sum(r[2] != ref for r in table),
            "unique": len(seq),
            "match": ref,
            "rust_comparisons": len(pairs) * checks,
            "rust_elements": len(pairs) * 2 * sum(WIDTHS) * m,
            "aligned_weight": [
                sum(x != y for x, y in zip(refs, seq[r[2]], strict=True))
                for r in table[: len(OFFSETS)]
            ],
        }
    return summary


def verify(folder, git):
    for name, key in (("projection_edge_run.py", PROBE),):
        check(
            hashlib.sha256((ev.HERE / name).read_bytes()).hexdigest() == key,
            "Changed edge probe",
        )
    if git:
        for revision, sha in (BEFORE, AFTER):
            check(
                summarize.historical(
                    revision, ev.HERE / "torch-ext/gb10_qwen4_lowbit/device.ptx"
                )
                == sha,
                "Different historical PTX",
            )
    d = ev.read(folder / "measure.json")
    check(d["ptx"] == AFTER[1] and "GB10" in d["gpu"], "Wrong build or GPU")
    for name, key in (
        ("projection_layout.py", "inputs"),
        ("projection_layout_run.py", "run"),
    ):
        check(
            hashlib.sha256((ev.HERE / name).read_bytes()).hexdigest() == d[key],
            "Different layout source",
        )
    old = controls(
        (folder / "before.txt").read_bytes(), (folder / "after.txt").read_bytes()
    )
    return audit(d, old)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    print(verify(a.folder, a.git))
