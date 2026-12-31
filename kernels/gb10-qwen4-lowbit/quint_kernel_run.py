"""Check all selectors and tags, then measure four K-ordered warp pairs."""

import argparse
from pathlib import Path

import dual_kernel_run as dual
import evidence as ev
import quint_kernel_check as check
import stripe_kernel_run as core
import torch


def ordered(raw, old, op):
    n, m, k = op.validate()
    p = n * m * k // 32
    width = k // 64
    head = width - width % 5
    ev.check(
        old.validate() == op.shape
        and old.low.nbytes == op.low.nbytes
        and torch.equal(old.low[: 2 * p], op.low.flatten()[: 2 * p])
        and torch.equal(old.table, op.table),
        "Changed selectors, scales or levels",
    )
    # Compare the data in canonical K order. Rebuild the integer polynomial
    # with tensor operations, without using either device packing routine.
    tiles = (
        raw.view(n, m // 16, 2, 8, width, 2, 4)
        .permute(0, 1, 4, 3, 6, 5, 2)
        .reshape(-1, width, 32, 4)
    )
    tags = torch.zeros_like(tiles)
    for j in range(7):
        tags |= ((tiles >> (4 * j + 3)) & 1) << j
    main = tags[:, :head].reshape(-1, 5, 32, 4).transpose(1, 2).reshape(-1, 5, 4)
    tail = tags[:, head:].reshape(-1, 4)
    last = torch.nn.functional.pad(tail, (0, 0, 0, -len(tail) % 5)).reshape(-1, 5, 4)
    actual = op.low[p // 2 :]
    ev.check(len(actual) == len(main) + len(last), "Wrong packet count")
    for q, blocks in ((actual[: len(main)], main), (actual[len(main) :], last)):
        # Integer powers of 84 are exact. Comparing as uint32 bit patterns
        # here also covers the last partially filled packet and high tags.
        for out, src in zip(q.split(65536), blocks.split(65536), strict=True):
            v = src[:, 4].long()
            for t in (3, 2, 1, 0):
                v = v * 84 + src[:, t]
            ev.check(torch.equal(v.int(), out), "Different K-ordered signed tag")


def load(folder, index, api, ref, table):
    old, _base, levels, raw, codes, row = dual.load(folder, index, api, ref, table)
    op = api.quintets(raw, codes, levels)
    ordered(raw, old, op)
    row["prior"] = row["packed"]
    row["packed"] = core.sha(op.low)
    return op, old, levels, raw, codes, row


def prepare(folder, idx, api, ref, table, inp):
    op, old, levels, raw, codes, row = load(folder, idx, api, ref, table)
    result = dual.literal(api, levels, raw, codes, inp)
    return (old, op, op, op, op), row, result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    core.run(
        p.parse_args(),
        profile=check.PROFILE,
        prepare_pair=prepare,
        fetch=check.dual.inputs,
    )
