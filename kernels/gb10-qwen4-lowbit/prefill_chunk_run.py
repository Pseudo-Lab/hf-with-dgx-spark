"""Time packed DeltaNet chunks against identical W3 projection cuts."""

import hashlib
from importlib import import_module
from pathlib import Path

import torch

import evidence as ev
import prefill_chunk_check as check
import prefill_join_run as joined


def observe(api, attention):
    filename = Path(attention.membership.__file__).with_name("device.ptx")
    ptx = hashlib.sha256(filename.read_bytes()).hexdigest()
    ev.check(ptx == check.ATTN, "Different CUDA Rust kernels")
    prefill = import_module(attention.__name__ + ".prefill")
    short = import_module(attention.__name__ + ".short_prefill")
    chunk = import_module(api.__name__ + ".prefill_chunk")
    device = torch.device("cuda", torch.cuda.current_device())
    report = []
    # The single-row and 8/16-row cumsums can select different CUDA trees.
    # Use two half-ULPs so the output at offset 33 distinguishes them.
    for rows in (8, 16):
        for n in range(33, 129):
            layout = chunk.plan([n] * rows, device)
            g = torch.zeros((1, rows * n, 32), dtype=torch.float32, device=device)
            g[:, ::n] = -1
            g[:, 32::n] = -(2.0**-24)
            if n > 33:
                g[:, 33::n] = -(2.0**-24)
            separate = prefill._cumulative(g[:, :n]).expand(rows, -1, -1, -1)
            naive = prefill._cumulative(g.view(rows, n, 32))
            got, _ = short.rates(g, g.bfloat16(), *layout)
            ev.check(
                torch.equal(separate.view(torch.int32), got.view(torch.int32)),
                "Changed decay",
            )
            vals = [
                f"{t[0, 0, 0, 33].view(torch.int32).item() & 0xFFFFFFFF:08x}"
                for t in (separate, naive, got)
            ]
            report.append(
                [rows, n, *vals, got.numel(), (naive != separate).sum().item()]
            )
    check.boundary(report)
    return {"attention_ptx": ptx, "boundaries": report}


if __name__ == "__main__":
    joined.main(check, observe=observe)
