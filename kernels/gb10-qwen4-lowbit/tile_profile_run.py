"""Profile the full 32-slot model, then retime its actual final-step expert inputs.

The paired operator timings exclude the profiler, the router and logging.
The harness keeps strong references to captured tensors for this process only.
No activations, prompts, unaggregated traces or weights are exported.
"""

import argparse
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run as dash
import evidence as ev
import gpuwerk32_run as replay
import kernel_time
import packed_queue_check as queue
import record as r
import retrieval_check
import search_check
import study
import tile_profile_check as check


class Window:
    """Time from the start of the first decode graph to the end of the last one."""

    def __init__(self, graph):
        self.graph = graph
        self.window = kernel_time.Window(False)
        self.count = 0

    def replay(self):
        if not self.count:
            torch.cuda.synchronize()
            self.window.p.start()
            self.window.running = True
        self.graph.replay()
        self.count += 1
        if self.count == check.STEPS:
            self.window.finish()


def retain(api, runner):
    panels = []
    project = api.front._packed_tiles

    def capture(x, w, jobs, book, out):
        # Retaining the graph nodes' live inputs prevents their storage
        # from being reused by later operators in the graph pool.
        if torch.cuda.is_current_stream_capturing():
            panels.append((x, w, jobs, book, out))
        return project(x, w, jobs, book, out)

    with (
        patch.object(api.front, "_packed_tiles", capture),
        api.front.observe(graph_only=True) as names,
    ):
        worker = runner.batch(32, skip_idle=True, **queue.PANELS)
        worker.set_prefill_group(8)
    calls = [
        k
        for k in names
        if "panel_i8_" in k or k.startswith(("mixer_", "w3_", "p4_", "w2_"))
    ]
    study.equal(calls, check.wide.launches(), "Unexpected full graph")
    ev.check(len(panels) == 80, "Missing expert operands")
    return worker, panels, calls


def histogram(panels):
    rows = []
    for i in range(0, 80, 2):
        a, b = panels[i : i + 2]
        for row, (m, k) in zip((a, b), ((1024, 2048), (2048, 512)), strict=True):
            x, w, jobs, _, y = row
            ev.check(
                w.shape == (256, m, k)
                and w.bits == 3
                and jobs.shape == (256, 33)
                and x.shape == (32 if k == 2048 else 256, k)
                and y.shape == (256, m)
                and y.dtype == x.dtype == torch.bfloat16,
                "Wrong tile dimensions",
            )
        ev.check(a[2] is b[2], "Expected one job table per layer")
        raw = a[2].tolist()
        counts = check.histogram(raw)
        rows.append({"histogram": counts, "plan": ev.fingerprint(raw)})
    return rows


def capture(api, functions, side, panels, buffers, name):
    warps = int(name[1:])
    op = ("w3_planar" if name.startswith("p") else "w3") + "_tiles_" + side
    fn = functions[op]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for (x, w, jobs, book, _), y in zip(panels, buffers, strict=True):
            api.front._launch(
                fn,
                y.size(1) // (16 * warps),
                32 * warps,
                x,
                w.low,
                w.high,
                w.scale,
                w.column,
                book,
                jobs,
                y,
                rows=256,
            )
    return graph


def benchmark(api, panels, side, order):
    funcs = import_module(api.__name__ + ".parity")._functions(panels[0][0].device)
    expected = torch.stack([p[4] for p in panels])
    ev.check(
        torch.isfinite(expected).all() and expected.abs().max() > 0,
        "Invalid BF16 outputs",
    )
    target = torch.empty_like(expected)
    buffers = target.unbind(0)
    graphs = {k: capture(api, funcs, side, panels, buffers, k) for k in check.VARIANTS}
    hashes = {}
    for k, g in graphs.items():
        target.fill_(float("nan"))
        g.replay()
        ev.check(
            torch.equal(target.view(torch.int16), expected.view(torch.int16)),
            "Incorrect " + side + " " + k,
        )
        hashes[k] = accuracy.checksum(target)
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    times = []
    for k in order:
        target.fill_(float("nan"))
        start.record()
        graphs[k].replay()
        end.record()
        end.synchronize()
        times.append(round(start.elapsed_time(end) * 1e6))
        ev.check(
            torch.equal(target.view(torch.int16), expected.view(torch.int16)),
            "Timed outputs differ",
        )
    return {
        "order": order,
        "ns": times,
        "results": hashes,
        "expected": accuracy.checksum(expected),
    }


def sample(api, runner, model, worker, panels, work, start, folder):
    subset = work[start : start + 32]
    serial = [dash.proof(model, runner, x, check.STEPS + 1, False) for x in subset]
    ev.check(all(v["tokens"] == check.STEPS + 1 for v in serial), "Sample ended early")
    proxy = Window(worker.graph)
    try:
        with patch.object(worker, "graph", proxy):
            proof, schedule = replay.proof(
                worker, [x.input_ids for x in subset], check.STEPS + 1
            )
    finally:
        proxy.window.finish()
    ev.check(proxy.count == check.STEPS, "Wrong graph count")
    study.equal(proof, serial, "Changed scores, cache or greedy outputs")
    rec = proxy.window.aggregate(folder)
    print(start, rec["calls"], rec["kernel_ns"], flush=True)
    value = {
        "start": start,
        "serial": serial,
        "proof": proof,
        "schedule": schedule,
        "cuda": rec,
        "layers": histogram(panels),
    }
    for j, side in enumerate(("up", "down")):
        value[side] = benchmark(api, panels[j::2], side, check.order(start, j))
        print(start, side, value[side]["ns"][:8], flush=True)
    return value


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    dest = a.folder / "result.json"
    pending = dest.with_suffix(".pending")
    ev.check(not pending.exists() and not dest.exists(), "Use a new output folder")
    refs = queue.references(a, check.wide.PROFILE)
    path = a.private / (check.wide.PROFILE + ".safetensors")
    ev.check(study.file_hash(path) == refs[3], "Wrong W3 weights")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    work, meta = replay.render(tok, a.suite, cuda=True)
    check.wide.inputs(meta)
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        source=refs[3],
        inputs=meta,
        steps=check.STEPS,
        samples=[],
    )
    api, _, att, rms = dash.modules()
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        capacity=2048,
        accelerated=True,
        retain_prefill=True,
        rust_gate_kv=True,
        rust_delta=True,
    ) as runner:
        ev.check(
            runner.predictor is None and runner.head is None,
            "Need a full-vocabulary decoder",
        )
        worker, panels, d["calls"] = retain(api, runner)
        torch.cuda.reset_peak_memory_stats()
        for start in check.STARTS:
            d["samples"].append(
                sample(api, runner, model, worker, panels, work, start, a.folder)
            )
        d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(check.audit(d, refs, True), flush=True)
    pending.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.wide.options(p)
    for name in ("root", "private", "suite", "folder"):
        p.add_argument(name, type=Path)
    p.set_defaults(git=True)
    run(p.parse_args())
