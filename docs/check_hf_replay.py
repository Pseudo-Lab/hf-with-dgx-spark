"""Reproduce an eager pass followed by a different CUDA graph output on GB10."""

import argparse
import json
from types import SimpleNamespace
from unittest.mock import patch

import kernels
import torch
from kernels._internals.cli import benchmark as cli


def exercise(*, error, correction, bitwise, alias=False, graph=True):
    instances = []
    expected = 0.0 if error == "zero" else 1.0
    captured = {"none": 1.0, "large": 1.25, "ulp": 1.0078125, "zero": -0.0}[error]

    class Example(cli.Benchmark):
        cuda_graph = graph
        bitwise_verification = bitwise

        def setup(self):
            instances.append(self)
            self.answer = torch.full(
                (4,), expected, dtype=torch.bfloat16, device=self.device
            )
            self.reference = self.answer.clone()
            self.storage = self.answer if alias else torch.empty_like(self.answer)

        def benchmark_rows(self):
            # Controlled fault. During ordinary eager verification all cases pass.
            value = captured if torch.cuda.is_current_stream_capturing() else expected
            self.storage.fill_(value)
            self.out = self.storage

        def verify_rows(self):
            return self.answer.copy_(self.reference)

    failed = False
    with patch.object(
        kernels,
        "get_local_kernel",
        return_value=SimpleNamespace(__name__="example_abc1234"),
    ):
        try:
            result, _ = cli.run_benchmark_class(Example, 3, 1, ".", True, "test")
        except RuntimeError as exc:
            if "Graph replay verification failed for rows" not in str(exc):
                raise
            failed = True
    if not failed:
        row = result["rows"]
        if (
            row.timing_mode != ("cuda_graph" if graph else "eager")
            or row.verified is not True
        ):
            raise RuntimeError("Missing recorded graph or eager verification")
    if len(instances) != 1:
        raise RuntimeError("Expected one independent workload")
    actual = instances[0].out.view(torch.int16).cpu()
    value = torch.tensor(captured if graph else expected, dtype=torch.bfloat16).view(
        torch.int16
    )
    if not actual.eq(value).all():
        raise RuntimeError("Did not observe the requested replay value")
    should_fail = (
        correction
        and graph
        and (error == "large" or (bitwise and error in ("ulp", "zero")))
    )
    if failed != should_fail:
        raise RuntimeError(
            f"Unexpected decision for {error}, alias={alias}, bitwise={bitwise}"
        )
    return {
        "fault": error,
        "shared": alias,
        "graph": graph,
        "exact": bitwise,
        "expected": f"{int(torch.tensor(expected, dtype=torch.bfloat16).view(torch.int16)) & 65535:04x}",
        "observed": f"{int(actual[0]) & 65535:04x}",
        "rejected": failed,
    }


def run(guard):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
        raise RuntimeError("Use a GB10 for this record")
    records = []
    for bitwise in (
        (False, True) if hasattr(cli.Benchmark, "bitwise_verification") else (False,)
    ):
        for fault in ("none", "large", "ulp", "zero"):
            for shared in (False, True):
                records.append(
                    exercise(
                        error=fault, correction=guard, bitwise=bitwise, alias=shared
                    )
                )
        records.append(
            exercise(error="large", correction=guard, bitwise=bitwise, graph=False)
        )
    return {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "calls": cli.GRAPH_CALLS,
        "records": records,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--guard", action="store_true")
    print(json.dumps(run(p.parse_args().guard), indent=2))
