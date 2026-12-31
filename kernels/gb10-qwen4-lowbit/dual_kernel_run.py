"""Compare matched one-bank projections, then test both banks against dense GEMV."""

import argparse
from pathlib import Path

import dual_kernel_check as check
import evidence as ev
import lane_model_run as build
import matrix_grid_check as matrix
import stripe_export as export
import stripe_kernel_run as core
import torch


def load(folder, index, api, ref, table, *, validate=True):
    """Load words directly assigned by the two-bank solver, outside capture."""
    m, k = check.core.GEO[index % 2]
    count, meta = export.sizes(index)
    words = ref["candidates"]["dual"]["words"]
    raw = core.read(folder, index, (256, m, k // 8), torch.int32, count, words)
    codes = core.read(folder, index, (256, m // 128), torch.uint8, meta, ref["scales"])
    # Only the first four levels are used for the tied control. The
    # five-digit packet stream does not depend on reconstruction values.
    first = [v for row in table for v in (row[:4], [x ^ 32768 for x in row[:4]])]
    enc = build.signed(
        api, {"grids": {"2": matrix.pad(first)}}, 2, walsh=True, sign128=True
    )
    base = enc.pack(raw, radix84=True)
    levels = (
        torch.tensor(table, device=raw.device, dtype=torch.int32)
        .short()
        .view(torch.bfloat16)
    )
    op = api.dual_stripes(base, codes, levels)
    if validate:
        build.complete(enc.levels, raw, base, walsh=True, sign128=True)
        ev.check(
            op.low.data_ptr() == base.low.data_ptr()
            and torch.equal(op.table[:168], levels.view(torch.int32).flatten())
            and torch.equal(op.table[168:].view(torch.uint8), codes.flatten()),
            "Changed split lookup",
        )
    row = {
        "matrix": index,
        "source": ref["input"],
        "words": words,
        "scales": ref["scales"],
        "table": core.sha(op.table),
        "packed": core.sha(op.low),
        "bytes": op.table.nbytes + op.low.nbytes,
    }
    return op, base, levels, raw, codes, row


def literal(api, levels, raw, codes, inp):
    # Expand to the existing independent eight-level Python reference.
    # Insert a third selector bit at j=4,5,6,7 before any permutation.
    # This path never reads the device dictionary or its packed packets.
    grid = torch.cat([levels, levels[:8], levels[:8], levels[:6]])
    table = torch.stack((grid, -grid), dim=1).reshape(128, 8)
    return core.dense(api, table, raw | 0x44440000, codes, inp)


def prepare(folder, idx, api, ref, table, inp):
    op, base, levels, raw, codes, row = load(folder, idx, api, ref, table)
    stripe = api.scale_stripes(base, codes)
    tied = api.dual_stripes(base, codes, levels[:, :4].repeat(1, 2))
    output = literal(api, levels, raw, codes, inp)
    return (stripe, tied, op), row, output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    core.run(
        p.parse_args(), profile=check.PROFILE, prepare_pair=prepare, fetch=check.inputs
    )
