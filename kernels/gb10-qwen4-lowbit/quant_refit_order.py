"""Re-encode the fourth Qwen4 expert sample without calling the Rust encoder.

Only --measure uses NumPy and the local BF16 checkpoint. The offline audit
checks the saved counts and hashes against the pinned CPU measurements.
"""

import argparse
import hashlib
import itertools
import json
import os
import tempfile
from pathlib import Path

import evidence as ev
import lane_fit
import lane_fit_check as ref
import quant_refit as fit

OUT = ev.OUT.parent / "quant-order.json"
N = sum(ref.base.SIZES) // 8
POLICIES = ("serial", "pairwise", "last", "double")


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def payload(blob, bits):
    ev.check(
        len(blob) == 4 * N and digest(blob) == ref.WORDS[bits],
        "Changed comparison codes",
    )


def floats(np, raw, dtype):
    return (raw.astype("<u4") << 16).view("<f4").astype(dtype)


def encode(groups, levels, policy):
    import numpy as np

    # Each row represents eight weights from a single MMA lane.
    dtype = np.float64 if policy == "double" else np.float32
    symbols = np.unique(groups)
    code = floats(np, levels, dtype)
    values = floats(np, symbols, dtype)
    squared = np.square(values[:, None, None] - code[None, :, :])
    ev.check(np.isfinite(squared).all(), "Nonfinite cost")
    last = policy == "last"

    def choose(x):
        return (
            (x.shape[-1] - 1 - np.argmin(x[..., ::-1], axis=-1))
            if last
            else np.argmin(x, axis=-1)
        )

    # Independent lookup tabulated over the distinct input bit patterns.
    cost = np.zeros((65536, len(levels)), dtype=dtype)
    cost[symbols] = np.min(squared, axis=-1)
    digit = np.zeros(cost.shape, dtype=np.uint8)
    digit[symbols] = choose(squared)
    values = np.zeros(65536, dtype=np.float64)
    values[symbols] = floats(np, symbols, np.float64)
    words = np.empty(len(groups), dtype="<u4")
    restored = np.empty_like(groups)
    tag_ties = 0
    sse = 0.0
    block = 16384
    for start in range(0, len(groups), block):
        stop = min(start + block, len(groups))
        x = groups[start:stop]
        if policy == "pairwise":
            a, b, c, d = [cost[x[:, p]] + cost[x[:, p + 1]] for p in (0, 2, 4, 6)]
            distance = (a + b) + (c + d)
        else:
            distance = cost[x[:, 0]].copy()
            for j in range(1, 8):
                distance += cost[x[:, j]]
        tags = choose(distance)
        tag_ties += int(
            np.count_nonzero(
                (distance == np.min(distance, axis=1, keepdims=True)).sum(axis=1) > 1
            )
        )
        indices = digit[x, tags[:, None]]
        restored[start:stop] = levels[tags[:, None], indices]
        w = np.zeros(len(x), dtype="<u4")
        for j in range(8):
            nibble = indices[:, j] | ((tags >> j & 1) << 3)
            w |= nibble.astype("<u4") << (4 * j)
        words[start:stop] = w
        sse += float(
            np.square(values[x] - floats(np, restored[start:stop], np.float64)).sum()
        )
    return words, restored, tag_ties, sse


def inspect(groups, bits, book):
    import numpy as np

    levels = np.array(book, dtype="<u2")
    tables = {}
    for policy in POLICIES:
        words, restored, ties, sse = encode(groups, levels, policy)
        buf = bytearray(words.tobytes())
        if policy == "serial":
            payload(buf, bits)
            anchor = words
            original = restored
        delta = words ^ anchor
        changed = restored != original
        counts = np.column_stack(
            [
                delta != 0,
                (delta & 0x88888888) != 0,
                (delta & 0x77777777) != 0,
                changed.sum(axis=1),
            ]
        )
        bounds = np.cumsum([0, *[n // 8 for n in ref.base.SIZES]])
        per = [
            counts[i:j].sum(axis=0).astype(int).tolist()
            for i, j in itertools.pairwise(bounds)
        ]
        tables[policy] = {
            "sha": digest(buf),
            "counts": counts.sum(axis=0).astype(int).tolist(),
            "by_matrix": per,
            "tied_tags": ties,
            "sse": sse,
        }
        if policy == "serial":
            damaged = {}
            for off in (0, len(buf) // 2, len(buf) - 1):
                buf[off] ^= 1
                try:
                    payload(buf, bits)
                except ValueError:
                    damaged[str(off)] = digest(buf)
                else:
                    raise AssertionError("Missed one changed code bit")
                buf[off] ^= 1
            payload(buf, bits)
        print(bits, policy, tables[policy]["counts"], ties, sse, flush=True)
    return {"modes": tables, "one_bit": damaged}


def measure(root, reference):
    import numpy as np

    with tempfile.TemporaryDirectory() as td:
        files, sample = lane_fit.prepare(root, Path(td))
        originals = np.fromfile(files[3], dtype="<u2")
    groups = originals.reshape(-1, 4, 4, 2).transpose(0, 2, 1, 3).reshape(-1, 8)
    ev.check(groups.shape == (N, 8), "Wrong number of groups")
    data = {
        "model": ev.REVISION,
        "reference": reference["verified"],
        "sample": sample["inputs"][-1],
        "source": fit.sha(Path(__file__)),
        "numpy": np.__version__,
        "groups": N,
        "bits": {
            b: inspect(groups, b, table) for b, table in reference["grids"].items()
        },
    }
    data["verified"] = ev.fingerprint(data)
    return data


def check_counts(rows):
    ev.check(len(rows) == len(ref.base.SIZES), "Missing matrix")
    for n, row in zip(ref.base.SIZES, rows, strict=True):
        ev.check(
            len(row) == 4 and all(type(k) is int and k >= 0 for k in row),
            "Invalid counts",
        )
        words, tags, indices, restored = row
        ev.check(
            max(tags, indices) <= words <= min(tags + indices, n // 8)
            and restored <= 8 * words,
            "Impossible mismatch counts",
        )
    return list(map(sum, zip(*rows, strict=True)))


def audit(data, reference):
    ev.check(
        data["verified"]
        == ev.fingerprint({k: v for k, v in data.items() if k != "verified"}),
        "Different order record",
    )
    ev.check(
        data["model"] == ev.REVISION
        and data["reference"] == reference["verified"]
        and data["sample"] == ref.INPUTS[-1]
        and data["source"] == fit.sha(Path(__file__))
        and data["groups"] == N
        and data["bits"].keys() == ref.GRIDS.keys(),
        "Changed inputs",
    )
    rows = {}
    for b, obj in data["bits"].items():
        t = obj["modes"]
        ev.check(
            set(t) == set(POLICIES) and t["serial"]["sha"] == ref.WORDS[b],
            "Wrong oracle or controls",
        )
        damaged = obj["one_bit"]
        ev.check(
            set(damaged) == {str(i) for i in (0, 2 * N, 4 * N - 1)}
            and len(set(damaged.values()) | {ref.WORDS[b]}) == 4,
            "Incomplete bit checks",
        )
        for h in damaged.values():
            ev.sha(h)
        for v in t.values():
            ev.sha(v["sha"])
            n = check_counts(v["by_matrix"])
            ev.check(
                n == v["counts"] and (n[0] == 0) == (v["sha"] == ref.WORDS[b]),
                "Inconsistent totals or hash",
            )
            ev.check(
                type(v["tied_tags"]) is int
                and 0 <= v["tied_tags"] <= N
                and ev.finite(v["sse"])
                and v["sse"] > 0,
                "Bad objective",
            )
        ev.check(
            t["last"]["tied_tags"]
            == t["serial"]["tied_tags"]
            == t["last"]["counts"][1],
            "Wrong tie counts",
        )
        ev.check(
            abs(t["serial"]["sse"] - sum(row[1] for row in reference["rows"][b]))
            < 1e-8,
            "Different squared error",
        )
        rows[b] = {k: v["counts"] for k, v in t.items()}
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--git", action="store_true")
    p.add_argument("--measure", type=Path, metavar="SNAPSHOT")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    os.umask(0o077)
    d = fit.reference(a.git)
    if a.measure:
        if not a.output or a.output.exists():
            p.error("--measure needs a new --output file")
        r = measure(a.measure, d)
        print(audit(r, d))
        with a.output.open("x") as f:
            json.dump(r, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        print(audit(json.loads((a.output or OUT).read_bytes()), d))


if __name__ == "__main__":
    main()
