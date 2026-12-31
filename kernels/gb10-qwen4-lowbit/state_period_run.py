"""Time a twelve-step sequence across six disjoint state matrices per slot.

Synthetic data only. The precomputed convolution result, AB values and all
coefficient tables are identical across candidates. Each timing starts at
the same FP32 state and ends with all factors committed.
"""

import argparse
from pathlib import Path

import kernels
import torch

import accuracy
import evidence as ev
import record as r
import retrieval_check
import state_period_check as check
import study


class Sequence:
    def __init__(self, api, n, *, extended=False):
        self.steps, self.params = check.series(extended)
        self.keys = [check.BASE, *self.params]
        self.api, self.n = api, n
        self.device = dev = torch.device("cuda", torch.cuda.current_device())
        generator = torch.Generator(device=dev).manual_seed(94730 + n)

        def bf(*args):
            return torch.randn(
                args, device=dev, dtype=torch.bfloat16, generator=generator
            )

        l, t = check.LAYERS, self.steps
        self.qkv = bf(t, l, n, 1, 8192)
        self.ab = bf(t, l, n, 2, 32)
        self.coeff = [api.decay._make(bf(32), bf(32)) for _ in range(l)]
        ev.check(all(v is not None for v in self.coeff), "Need validated tables")
        self.sigmoid = api.tables.lookup(dev)[1]
        self.initial = torch.randn(
            (l, n, 32, 128, 128), device=dev, generator=generator
        )
        self.state = self.initial.clone()
        self.states = self.state.unbind()
        self.outputs = self.ab.new_empty(t, l, n, 32, 128)
        self.targets = None

    def inputs(self):
        return {
            "qkv": accuracy.checksum(self.qkv),
            "ab": accuracy.checksum(self.ab),
            "initial": accuracy.checksum(self.initial),
            "lookup": accuracy.checksum(torch.stack([t for t, _ in self.coeff])),
            "codes": accuracy.checksum(self.coeff[0][1]),
            "sigmoid": accuracy.checksum(self.sigmoid),
        }

    def reset(self):
        self.state.copy_(self.initial)
        self.outputs.fill_(float("nan"))

    def launch(self, plan, ops):
        commits = 0
        for step in range(self.steps):
            if plan is not None and plan.period > 1:
                depth = step % plan.period
                end = depth + 1 == plan.period
                plan.command.fill_(depth + plan.limit * end)
            else:
                end = True
            commits += int(end)
            for i, s in enumerate(self.states):
                x = self.qkv[step, i]
                ab = self.ab[step, i]
                out = self.outputs[step, i]
                if plan is None:
                    self.api.window._batch_advance[(256, self.n)](
                        x,
                        ab,
                        s,
                        out,
                        *self.coeff[i],
                        self.sigmoid,
                        num_warps=1,
                        enable_fp_fusion=False,
                    )
                else:
                    ops[i].launch(x, ab, s, out, self.coeff[i], self.sigmoid)
        return commits

    def verify(self, graph):
        graph.replay()
        if self.targets is None:
            ev.check(
                torch.isfinite(self.outputs).all() and torch.isfinite(self.state).all(),
                "Invalid reference",
            )
            self.targets = self.outputs.clone(), self.state.clone()
        self.compare()
        return {
            "bf16": accuracy.checksum(self.outputs),
            "state": accuracy.checksum(self.state),
        }

    def compare(self):
        y, s = self.targets
        ev.check(
            torch.equal(self.outputs.view(torch.int16), y.view(torch.int16))
            and torch.equal(self.state.view(torch.int32), s.view(torch.int32)),
            "DeltaNet output or committed state changed",
        )

    def prepare(self, tag):
        plan, ops = None, None
        if tag != check.BASE:
            period, warps = self.params[tag]
            with self.api.rust_batch_state(period=period, warps=warps):
                plan = self.api.batch_delta.plan(self.device)
            ops = [plan.bind(s) for s in self.states]
        side = torch.cuda.Stream()
        self.reset()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self.launch(plan, ops)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            commits = self.launch(plan, ops)
        self.reset()
        info = {
            "observed": self.verify(graph),
            "matches": 0,
            "calls": dict(plan.calls) if plan else {},
            "commits": commits,
            "extra_bytes": plan.nbytes if plan else 0,
        }
        return graph, plan, info

    def trial(self):
        runs = {}
        panel = {
            "positions": self.n,
            "counts": check.counts(self.n, self.steps),
            "inputs": self.inputs(),
            "checks": {},
            "order": check.order(self.keys),
            "ns": [],
        }
        for k in self.keys:
            graph, plan, info = self.prepare(k)
            runs[k] = (graph, plan)
            panel["checks"][k] = info
        panel["reference"] = panel["checks"][check.BASE]["observed"]
        start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for key in panel["order"]:
            self.reset()
            start.record()
            runs[key][0].replay()
            stop.record()
            stop.synchronize()
            panel["ns"].append(round(start.elapsed_time(stop) * 1e6))
            self.compare()
            panel["checks"][key]["matches"] += 1
        return panel


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / "result.json"
    temp = dst.with_suffix(".pending")
    ev.check(not temp.exists() and not dst.exists(), "Choose a fresh directory")
    api = kernels.get_local_kernel(check.summarize.ATTN / "build")
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        build={p.name: study.experiment.check_build(p) for p in check.BUILDS},
        groups=[],
        test="synthetic",
        layers=check.LAYERS,
        steps=check.series(a.extended)[0],
    )
    torch.cuda.reset_peak_memory_stats()
    for n in check.SLOTS:
        row = Sequence(api, n, extended=a.extended).trial()
        d["groups"].append(row)
        print(
            n,
            {
                k: round(v["layer_us"], 3)
                for k, v in check.sweep(row, n, extended=a.extended).items()
            },
            flush=True,
        )
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(temp, d)
    result = check.audit(d, a.inputs, True, extended=a.extended)
    print(result["selected"], flush=True)
    temp.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "inputs"):
        p.add_argument(arg, type=Path)
    p.add_argument("--extended", action="store_true")
    run(p.parse_args())
