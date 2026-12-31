"""CPU fault injection for the replay comparison reviewed in PR #2.

Use a local, reviewed checkout. This calls sweep.measure but never imports
a Hub kernel. The graph and clock are synthetic, so it reports no GPU times.
"""

import argparse
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch


def measure(sweep, replay):
    y = torch.ones(1, 1, 1, 64, dtype=torch.bfloat16)
    target = y.clone()
    lse = torch.zeros(1, 1, 1)
    index = torch.tensor([0])
    ref = (index, index, index, target.double(), lse.double())
    inputs = (target, target, target, False)
    case = {
        "id": "cpu",
        "shape": [1, 1, 1, 1, 1, 64, 64],
        "dtype": "bf16",
        "methods": ["hf_stock"],
    }

    class FakeGraph:
        def replay(self):
            y.fill_(replay)

    def raw(q, k, v, causal, with_lse):
        return y.clone(), lse.clone()

    def run(q, k, v, causal):
        return y

    with (
        patch.multiple(
            torch.cuda,
            CUDAGraph=FakeGraph,
            graph=lambda g: nullcontext(),
            synchronize=lambda: None,
            memory_allocated=lambda: 0,
            max_memory_allocated=lambda: 0,
            reset_peak_memory_stats=lambda: None,
        ),
        patch.multiple(
            sweep,
            make_reference=lambda *a: (inputs, ref),
            event_us=lambda *a: 200.0,
        ),
    ):
        row = sweep.measure(case, "eager", 42, 1, {"hf_stock": raw}, {"hf_stock": run})[
            "results"
        ]["hf_stock"]
    return (
        row["status"],
        row.get("output_relative_l2"),
        float((y.double() - target).norm() / target.double().norm()),
    )


def run(root):
    sys.path.insert(0, str(root / "kernels/flash-attn4-gb10"))
    import sweep

    identity = measure(sweep, 1.0)
    finite = measure(sweep, 0.0)
    nan = measure(sweep, float("nan"))
    print("replay", "status / recorded relative L2 / observed relative L2")
    for k, row in zip(
        ("unchanged", "zeros", "NaN"), (identity, finite, nan), strict=True
    ):
        print(k, *row)
    if identity != ("ok", 0.0, 0.0) or nan[0] == "ok" or finite[2] != 1.0:
        raise ValueError("Fault injection controls failed")
    if finite[0] == "ok":
        raise ValueError("A wrong but finite replay escaped validation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    run(parser.parse_args().checkout.resolve(strict=True))
