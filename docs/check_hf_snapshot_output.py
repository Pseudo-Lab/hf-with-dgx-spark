"""Exercise eager reference aliasing in the Hugging Face benchmark CLI."""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import kernels
import torch
from kernels._internals.backends import CPU
from kernels._internals.cli import benchmark as cli

MODES = ("independent", "same", "overlap", "transpose", "rebind")
CASES = {
    "equal": (1.0, 1.0),
    "large": (1.0, 1.25),
    "ulp": (1.0, 1.0078125),
    "zero": (0.0, -0.0),
}


def word(value):
    return f"{int(torch.tensor(value, dtype=torch.bfloat16).view(torch.int16)) & 65535:04x}"


def exercise(device, mode, case, exact, fixed):
    reference, written = CASES[case]
    seen = []
    observed = []
    timers = []

    class Example(cli.Benchmark):
        bitwise_verification = exact

        def setup(self):
            seen.append(self.device)
            self.data = torch.empty(6, dtype=torch.bfloat16, device=self.device)
            self.out = self.data[:4].view(2, 2)
            if mode == "same":
                self.ref = self.out
            elif mode == "transpose":
                self.ref = self.out
                self.out = self.out.T
            elif mode == "overlap":
                self.ref = self.data[2:].view(2, 2)
            else:
                self.ref = torch.empty_like(self.out)

        def benchmark_rows(self):
            self.out.fill_(reference)
            self.out[1].fill_(written)
            if not observed:
                # Read before the reference is invoked. Outside timing.
                observed.append(self.out.view(torch.int16).cpu().clone().tolist())

        def verify_rows(self):
            self.ref.fill_(reference)
            if mode == "rebind":
                self.out = self.ref
            return self.ref

    def watch(func):
        def wrapped(*args, **kwargs):
            timers.append(func.__name__)
            return func(*args, **kwargs)

        return wrapped

    rejected = False
    with contextlib.ExitStack() as ctx:
        ctx.enter_context(
            patch.object(
                kernels,
                "get_local_kernel",
                return_value=SimpleNamespace(__name__="demo_abc1234"),
            )
        )
        if device == "cpu":
            ctx.enter_context(patch.object(cli, "_backend", return_value=CPU()))
        for attr in ("_time_fn", "_time_fn_device"):
            if hasattr(cli, attr):
                ctx.enter_context(patch.object(cli, attr, watch(getattr(cli, attr))))
        try:
            result, _ = cli.run_benchmark_class(Example, 2, 1, ".", True, "test")
        except RuntimeError as e:
            if str(e) != "Verification failed for rows":
                raise
            rejected = True
    expected = [word(reference)] * 2 + [word(written)] * 2
    if (
        seen != [device]
        or len(observed) != 1
        or [f"{v & 65535:04x}" for row in observed[0] for v in row] != expected
    ):
        raise RuntimeError("Wrong backend or missing controlled output")
    mismatch = case == "large" or (case != "equal" and exact)
    if rejected != (mismatch and (fixed or mode == "independent")):
        raise RuntimeError(f"Unexpected decision for {device} {case} {mode}")
    split = hasattr(cli, "_time_fn")
    if rejected:
        if timers:
            raise RuntimeError("Timed a failing benchmark")
    elif (
        result["rows"].verified is not True
        or (split and result["rows"].timing_mode != "eager")
        or (not split and result["rows"].ref_mean_ms is None)
        or len(timers) != ((4 if device == "cuda" else 2) if split else 0)
    ):
        raise RuntimeError(f"Missing eager timing or verification {timers}")
    return {
        "mode": mode,
        "case": case,
        "reference": word(reference),
        "observed": word(written),
        "rejected": rejected,
        "timers": timers,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("device", choices=("cuda", "cpu"))
    p.add_argument("--snapshot", action="store_true")
    args = p.parse_args()
    if args.device == "cuda" and (
        torch.cuda.get_device_capability() != (12, 1)
        or torch.cuda.get_device_name() != "NVIDIA GB10"
    ):
        raise RuntimeError("Use GB10 to reproduce the GPU results")
    exact = hasattr(cli.Benchmark, "bitwise_verification")
    data = {
        "torch": str(torch.__version__),
        "device": args.device,
        "snapshot": args.snapshot,
        "bitwise": exact,
        "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cli": hashlib.sha256(Path(cli.__file__).read_bytes()).hexdigest(),
        "rows": [
            exercise(args.device, mode, case, exact, args.snapshot)
            for mode in MODES
            for case in CASES
        ],
    }
    print(json.dumps(data, indent=2))


if __name__ == "__main__":
    main()
