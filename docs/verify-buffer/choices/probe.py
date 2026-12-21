"""Compare a memory-overlap check and an explicit output step for #1124."""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from kernels._internals.cli import benchmark as base
from kernels.benchmark import Benchmark

import kernels

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "compat"))
sys.path.insert(0, str(HERE.parent / "cost"))

import audit
import compat
import measure

require = audit.require
BASE = "c0ae4fccaca19b752ddecc217d9f1189357f0708a96ff499390e1cabf85c2ee7"
CANDIDATE = "b178c68b4415a74e57f7fcf32f2c577081105da93fce5b9090a96b760beec3cd"
DIFF = "46e46079111debe66198757d3fb73a93f00b5652d36170da02e912346c74659b"
EXPLICIT = "9dd74d055b22a81af650f0a2b4c7a42cbee7573099d6c37226e295897c12b1de"
MIGRATION = "3cebdcf2a98a6a23ebb24713fc8fef26c257f437aa6de9b141386d4ff91d37f2"
OPTIONS = (
    "wrap_prior",
    "wrap_ref",
    "same_object",
    "strided",
    "separate_result",
    "no_initial",
    "disjoint",
    "interleaved",
    "ambiguous",
    "copied_ref",
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path, mode):
    src, patch_sha = (CANDIDATE, DIFF) if mode == "candidate" else (EXPLICIT, MIGRATION)
    require(
        digest(base.__file__) == BASE
        and digest(path) == src
        and digest(HERE / (mode + ".diff")) == patch_sha,
        "Check source",
    )
    spec = importlib.util.spec_from_file_location("_runner_" + mode, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def assemble(key):
    def result(self):
        if key == "rotary":
            return torch.cat([self.out1, self.out2], dim=-1)
        if key == "aiter-rope":
            return torch.cat([self.q_out, self.k_out], dim=1)
        r, gather, _ = self._r
        selected = r.gate_scal[gather.dst_indx].view(-1, self.top_k)
        ordered = selected.sort(dim=1).values.flatten().float()
        return torch.cat([ordered, r.expt_hist.float()])

    return result


def public(module, root, mode):
    cases = {}
    for key, (sha, name, task) in compat.SPECS.items():
        data = compat.load(key, root / key / "benchmarks/benchmark.py", sha)
        cls = getattr(data, name)
        if mode == "explicit":
            cls = type("Prepared", (cls,), {"output_" + task: assemble(key)})
        cases[key] = (cls, task)
    for name in ("separate", "shared", "overlap", "rebind", "view", "new_view"):
        cases[name] = (None, "base")
    return compat.run(module, mode, cases)


def control(case, wrong, prepared):
    class Example(Benchmark):
        def setup(self):
            self.x = torch.empty(4, device=self.device)
            self.z = torch.empty(4, device=self.device)
            self.actual = torch.ones(2, device=self.device)
            self.actual[1] = 2 if wrong else 1
            if case in ("ambiguous", "no_initial"):
                self.out = None
            elif case == "strided":
                self.out = self.x[::2]
            else:
                self.out = self.x[:2]

        def benchmark_demo(self):
            if case in ("separate_result", "disjoint", "interleaved"):
                self.out.fill_(-4)
            elif self.out is not None:
                self.out.copy_(self.actual)

        def verify_demo(self):
            ref = torch.ones_like(self.actual)
            if case == "wrap_prior":
                self.out = torch.from_dlpack(self.x[1:3]).fill_(1)
            elif case == "wrap_ref":
                self.z.fill_(1)
                self.out = torch.from_dlpack(self.z[1:3])
                return self.z[:2]
            elif case == "same_object":
                self.out.set_(ref)
            elif case == "strided":
                self.out = self.x[::2].fill_(1)
            elif case in ("separate_result", "no_initial"):
                self.out = self.actual + 0
            elif case == "disjoint":
                self.z[:2].copy_(self.actual)
                self.out = self.z[:2]
                return self.z[2:].fill_(1)
            elif case == "interleaved":
                self.z[::2].copy_(self.actual)
                self.out = self.z[::2]
                return self.z[1::2].fill_(1)
            elif case == "ambiguous":
                self.out = ref
            elif case == "copied_ref":
                self.out = ref.clone()
            else:
                raise ValueError(case)
            return ref

    if prepared and case in (
        "no_initial",
        "ambiguous",
        "disjoint",
        "interleaved",
        "separate_result",
    ):

        def output_demo(self):
            return self.actual + 0

        Example.output_demo = output_demo
    return Example


def exercise(module, case, wrong, prepared=False):
    with patch.object(
        kernels,
        "get_local_kernel",
        return_value=SimpleNamespace(__name__="demo_abc1234"),
    ):
        try:
            data, _ = module.run_benchmark_class(
                control(case, wrong, prepared), 2, 1, ".", True, "local"
            )
        except RuntimeError as exc:
            if str(exc) != "Verification failed for demo":
                raise
            return "reject"
        require(data["demo"].verified is True, "Unexpected outcome")
        return "pass"


def assembly_calls(mod, graph, verify):
    events = []

    class Chunks(Benchmark):
        cuda_graph = graph

        def setup(self):
            self.parts = torch.zeros(4, device=self.device)
            self.out = None

        def benchmark_split(self):
            events.append("benchmark")
            self.parts.fill_(1)

        def output_split(self):
            events.append("output")
            return self.parts.reshape(2, 2).sum(-1)

        def verify_split(self):
            events.append("reference")
            return self.parts[:2].fill_(2)

    if not verify:
        del Chunks.verify_split
    with patch.object(
        kernels,
        "get_local_kernel",
        return_value=SimpleNamespace(__name__="demo_abc1234"),
    ):
        data, _ = mod.run_benchmark_class(Chunks, 3, 1, ".", True, "local")
    result = data["split"]
    require(
        result.timing_mode == ("cuda_graph" if graph else "eager"),
        "Unexpected fallback",
    )
    require(result.verified is (True if verify else None), "Wrong verification record")
    require(events.count("output") == int(verify), "Assembly timing leaked")
    if verify:
        require(events[:3] == ["benchmark", "output", "reference"], "Wrong order")
    return {
        "graph": graph,
        "verified": verify,
        "output_calls": events.count("output"),
        "start": events[:3] if verify else [events[0]],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runner", type=Path)
    ap.add_argument("explicit", type=Path)
    ap.add_argument("device", choices=("cpu", "cuda"))
    ap.add_argument("output", type=Path)
    ap.add_argument("--community", type=Path)
    args = ap.parse_args()
    gpu = args.device == "cuda"
    require(torch.cuda.is_available() == gpu, "Wrong device")
    torch.set_num_threads(1)
    if gpu:
        require(
            torch.cuda.get_device_capability() == (12, 1)
            and "GB10" in torch.cuda.get_device_name(),
            "GB10 only",
        )
    else:
        require(
            torch.version.cuda is None and args.community,
            "Use CPU installation with community checkout",
        )
        torch.use_deterministic_algorithms(True)
    data = {
        "device": args.device,
        "torch": str(torch.__version__),
        "patch": DIFF,
        "candidate": CANDIDATE,
        "explicit": EXPLICIT,
        "migration": MIGRATION,
        "base": BASE,
        "runner": digest(__file__),
    }
    candidates = {
        mode: load(path, mode)
        for mode, path in (("candidate", args.runner), ("explicit", args.explicit))
    }
    for mode, mod in candidates.items():
        if not gpu:
            records = public(mod, args.community, mode)
            for _, _, wrong, _, result in records:
                require(
                    result == ("reject" if wrong else "pass"),
                    "Legacy script rejected or error missed",
                )
            data[mode + "_public"] = records
        trace = []
        for version, case, graph in audit.trials(args.device):
            if version != "snapshot":
                continue
            entry = measure.observe(mod, args.device, mode, case, graph)
            audit.trace(
                {**entry, "source": "snapshot"}, args.device, "snapshot", case, graph
            )
            trace.append(entry)
        data[mode + "_trace"] = trace
    data["assembly"] = [
        assembly_calls(candidates["explicit"], graph, v)
        for graph in ([False, True] if gpu else [False])
        for v in (False, True)
    ]
    data["checks"] = []
    for case in OPTIONS:
        for wrong in (False, True):
            item = [case, wrong, exercise(base, case, wrong)]
            for name, mod in candidates.items():
                item.append(exercise(mod, case, wrong, prepared=name == "explicit"))
            data["checks"].append(item)
            print(item)
    with args.output.open("x") as out:
        json.dump(data, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
