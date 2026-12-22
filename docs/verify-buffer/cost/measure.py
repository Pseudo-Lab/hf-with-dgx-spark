"""Observe the lifetime of the output snapshot, then time only the extra operations."""

import argparse
import importlib.util
import json
import platform
import sys
import weakref
from contextlib import ExitStack
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import kernels
import torch
from kernels._internals.cli import benchmark as original
from kernels.benchmark import Benchmark

import audit as a


def load(path):
    a.require(
        a.fingerprint(Path(original.__file__)) == a.SOURCES["original"],
        "Use the pinned unmodified CLI",
    )
    a.require(
        a.fingerprint(path) == a.SOURCES["snapshot"], "Use the snapshot-only version"
    )
    spec = importlib.util.spec_from_file_location("_snapshot_cli", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return {"original": original, "snapshot": module}


def observe(module, device, version, case, graph):
    events = []
    refs = []
    storage = []
    released = []
    timing = False

    def mark(event):
        if not timing:
            events.append(event)

    class Probe(Benchmark):
        cuda_graph = graph

        def setup(self):
            a.require(self.device == device, "Unexpected backend")
            self.buffer = torch.empty(3, device=self.device)
            self.out = self.buffer[:2]

        def benchmark_rows(self):
            mark("benchmark")
            self.out.fill_(1)
            if case != "correct":
                self.out[1].fill_(2)

        def verify_rows(self):
            mark("reference")
            if case == "independent":
                return torch.ones_like(self.out)
            if case == "overlap":
                return self.buffer[1:].fill_(1)
            if case == "rebind":
                self.out = torch.ones_like(self.out)
            return self.out.fill_(1)

    if case == "unchecked":
        del Probe.verify_rows
    synchronize = module._synchronize
    clone = torch.Tensor.clone
    compare = torch.allclose

    def sync():
        mark("sync")
        synchronize()

    def copied(x, *args, **kwargs):
        other = clone(x, *args, **kwargs)
        if x.shape == (2,) and x.dtype == torch.float32:
            a.require(
                not timing and x.data_ptr() != other.data_ptr(),
                "Timed or aliased snapshot",
            )
            mark("copy")
            refs.append(weakref.ref(other))
            storage.append(other.untyped_storage().nbytes())
        return other

    def allclose(*args, **kwargs):
        mark("compare")
        return compare(*args, **kwargs)

    def timed(name, fn):
        def wrapped(*args, **kwargs):
            nonlocal timing
            timing = True
            events.append(name)
            released.append(all(r() is None for r in refs))
            return fn(*args, **kwargs)

        return wrapped

    with ExitStack() as stack:
        stack.enter_context(
            patch.object(
                kernels,
                "get_local_kernel",
                return_value=SimpleNamespace(__name__="demo_abc1234"),
            )
        )
        stack.enter_context(patch.object(torch.Tensor, "clone", copied))
        stack.enter_context(patch.object(torch, "allclose", allclose))
        stack.enter_context(patch.object(module, "_synchronize", sync))
        for label, key in (
            ("capture", "_capture_cuda_graph"),
            ("host", "_time_fn"),
            ("device", "_time_fn_device"),
        ):
            stack.enter_context(
                patch.object(module, key, timed(label, getattr(module, key)))
            )
        try:
            rows, _ = module.run_benchmark_class(Probe, 3, 1, ".", True, "local")
            result = rows["rows"]
            a.require(
                result.timing_mode == ("cuda_graph" if graph else "eager"),
                "Timing fallback",
            )
            verdict = {True: "verified", None: "unchecked"}[result.verified]
        except RuntimeError as e:
            if str(e) != "Verification failed for rows":
                raise
            verdict = "rejected"
    return {
        "source": version,
        "case": case,
        "graph": graph,
        "events": events,
        "released": released,
        "storage": storage,
        "result": verdict,
    }


def cost(spec, device):
    name, m, n, dtype, stride = spec
    x = torch.ones((m, n * stride), device=device, dtype=getattr(torch, dtype))[
        :, ::stride
    ]
    sync = original._synchronize
    for _ in range(5):
        y = x.detach().clone()
        sync()
        del y
    # Separate storage check, including a post-copy mutation of the original view.
    cuda = device == "cuda"
    baseline = torch.cuda.memory_allocated() if cuda else None
    y = x.detach().clone()
    sync()
    allocation = torch.cuda.memory_allocated() - baseline if cuda else None
    equal = torch.equal(y, x)
    x[0, 0].zero_()
    separate = x.data_ptr() != y.data_ptr() and y[0, 0].item() == 1
    size = y.untyped_storage().nbytes()
    del y
    x[0, 0].fill_(1)
    sync()
    after = torch.cuda.memory_allocated() - baseline if cuda else None
    observations = []
    for _ in range(a.RUNS):
        # The preceding sync is already present in the upstream verification.
        sync()
        start = perf_counter_ns()
        y = x.detach().clone()
        sync()
        observations.append(perf_counter_ns() - start)
        del y
    print(name, allocation, after, flush=True)
    return {
        "spec": list(spec),
        "bytes": size,
        "stride": list(x.stride()),
        "equal": equal,
        "separate": separate,
        "allocation": allocation,
        "held_after": after,
        "elapsed_ns": observations,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("patched_cli", type=Path)
    p.add_argument("device", choices=("cpu", "cuda"))
    p.add_argument("path", type=Path)
    args = p.parse_args()
    a.require(not args.path.exists(), "Choose a new output")
    torch.set_num_threads(1)
    device = args.device
    modules = load(args.patched_cli)
    traces = []
    for version, case, graph in a.trials(device):
        row = observe(modules[version], device, version, case, graph)
        print(
            version,
            case,
            graph,
            row["events"],
            row["released"],
            row["result"],
            flush=True,
        )
        a.trace(row, device, version, case, graph)
        traces.append(row)
    log = {
        "base": a.PIN,
        "runners": a.SOURCES,
        "collector": a.fingerprint(Path(__file__)),
        "threads": torch.get_num_threads(),
        "arch": platform.machine(),
        "device": device,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
        "traces": traces,
        "cost": [cost(s, device) for s in a.SIZES],
    }
    log["verified"] = a.digest(log)
    print(a.audit(log, device))
    with args.path.open("x") as out:
        json.dump(log, out, allow_nan=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
