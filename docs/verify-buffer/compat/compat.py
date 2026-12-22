"""Offline CPU control for the output-assembly contract, with stub operators."""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import kernels
import torch
from kernels._internals.cli import benchmark as base

SPECS = {
    "rotary": ("cdc40732641641e3a82d30aec2d8643fd7f3f31a", "RotaryBenchmark", "base"),
    "aiter-rope": (
        "a4802c64e398e663a84381caac962b8f6d967431",
        "AiterRopeBenchmark",
        "base",
    ),
    "triton-kernels": (
        "ed05b7358cd7d2b30156ec0efa9813a4d9dffa9c",
        "TritonKernelsMoEBenchmark",
        "routing_base",
    ),
    "gpt-oss-triton-kernels": (
        "34b00e92a5207acf6806c37c42829114371eb39e",
        "GptOssMoEBenchmark",
        "routing_base",
    ),
}


def check(ok, why):
    if not ok:
        raise ValueError(why)


def load(name, path, sha):
    blob = path.read_bytes()
    check(
        hashlib.sha1(b"blob " + str(len(blob)).encode() + b"\0" + blob).hexdigest()
        == sha,
        "Unexpected file",
    )
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def operators(wrong):
    def change(y):
        if wrong:
            y.flatten()[0] += 10
        return y

    def apply(x, y, c, s, a, b, conj):
        check(not conj, "Unexpected mode")
        q = x * c - y * s
        k = x * s + y * c
        a.copy_(q)
        b.copy_(k)
        change(a)

    def transformers(q, k, cos, sin):
        def rope(x):
            a, b = x.float().chunk(2, dim=-1)
            r = torch.cat((-b, a), dim=-1)
            return (
                x.float() * cos.float().unsqueeze(1) + r * sin.float().unsqueeze(1)
            ).half()

        return change(rope(q)), rope(k)

    def route(x, k):
        vals, ids = x.float().topk(k, dim=1)
        w = vals.softmax(-1).bfloat16().flatten()
        histogram = torch.bincount(ids.flatten(), minlength=x.shape[1])
        return (
            NS(gate_scal=change(w), expt_hist=histogram),
            NS(dst_indx=torch.arange(w.numel())),
            None,
        )

    return NS(
        __name__="demo_abc1234",
        apply_rotary=apply,
        apply_rotary_transformers=transformers,
        routing=NS(routing=route),
    )


def control(case, wrong):
    class Rows(base.Benchmark):
        def setup(self):
            self.buffer = torch.empty(3)
            self.out = self.buffer[:2]

        def benchmark_base(self):
            self.out.fill_(1)
            if wrong:
                self.out[1] = 2

        def verify_base(self):
            if case == "separate":
                return torch.ones_like(self.out)
            if case == "overlap":
                return self.buffer[1:].fill_(1)
            if case in ("rebind", "view"):
                self.out = torch.ones_like(self.out)
                return self.out if case == "rebind" else self.out.view(-1)
            if case == "new_view":
                self.out = self.out.fill_(1).view(-1)
                return torch.ones_like(self.out)
            return self.out.fill_(1)

    return Rows


def shares(a, b):
    # Only CPU tensors with nonempty native PyTorch storage in this experiment.
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


def observed(cls, task, guard, obs):
    # Limit discovery to one unmodified workload. Forward both real methods.
    bench = getattr(cls, "benchmark_" + task)
    verify = getattr(cls, "verify_" + task)

    def single(self):
        bench(self)
        if not obs:
            obs.append("none" if self.out is None else "tensor")
            if guard and self.out is not None:
                self.before = self.out
                self.saved = self.out.detach().clone()

    def compare(self):
        ref = verify(self)
        if (
            guard
            and len(obs) == 1
            and hasattr(self, "before")
            and (
                self.out is self.before
                or shares(self.out, self.before)
                or shares(self.out, ref)
            )
        ):
            self.out = self.saved
        if len(obs) == 1:
            obs.append("independent" if self.out is not ref else "same")
        return ref

    attrs = {key: None for key in dir(cls) if key.startswith("benchmark_")}
    attrs.update({"benchmark_" + task: single, "verify_" + task: compare})
    return type("Case", (cls,), attrs)


def run(source, name, cases):
    rows = []
    for key, (cls, task) in cases.items():
        for wrong in (False, True):
            obs = []
            script = observed(cls or control(key, wrong), task, name == "guard", obs)
            with patch.object(
                kernels, "get_local_kernel", return_value=operators(wrong)
            ):
                try:
                    data, _ = source.run_benchmark_class(
                        script, 2, 1, ".", True, "local"
                    )
                    check(data[task].verified is True, "Expected verification")
                    verdict = "pass"
                except RuntimeError as e:
                    if str(e) != "Verification failed for " + task:
                        raise
                    verdict = "reject"
                except AttributeError as e:
                    if str(e) != "'NoneType' object has no attribute 'detach'":
                        raise
                    verdict = "missing"
            row = [name, key, wrong, obs, verdict]
            print(row, flush=True)
            rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("community", type=Path)
    p.add_argument("snapshot", type=Path)
    p.add_argument("file", type=Path)
    args = p.parse_args()
    check(not torch.cuda.is_available() and torch.version.cuda is None, "CPU only")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    cases = {}
    for key, (sha, klass, task) in SPECS.items():
        path = args.community / key / "benchmarks" / "benchmark.py"
        cases[key] = (getattr(load(key, path, sha), klass), task)
    for key in ("separate", "shared", "overlap", "rebind", "view", "new_view"):
        cases[key] = (None, "base")
    check(
        hashlib.sha256(Path(base.__file__).read_bytes()).hexdigest()
        == "c0ae4fccaca19b752ddecc217d9f1189357f0708a96ff499390e1cabf85c2ee7",
        "Expected original CLI",
    )
    snap = load("snap", args.snapshot, "4db93f2a20b6dd5b12b83be66064a0238a6542d9")
    rows = (
        run(base, "original", cases)
        + run(snap, "snapshot", cases)
        + run(base, "guard", cases)
    )
    for version, name, wrong, info, outcome in rows:
        want = "reject" if wrong else "pass"
        if version == "original" and name not in SPECS and name != "separate":
            want = "pass"
        if version == "snapshot" and name in SPECS:
            want = "missing" if name == "rotary" else "reject"
        check(outcome == want, "Unexpected result")
    d = {
        "rows": rows,
        "torch": str(torch.__version__),
        "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with args.file.open("x") as out:
        json.dump(d, out, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
