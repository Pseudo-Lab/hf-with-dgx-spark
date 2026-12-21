"""Capture public W3 verifier operands and time full 40-layer projection replays."""

import argparse
import hashlib
from collections import Counter
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import basalt_speed_run as common
import dash_run
import evidence as ev
import narrow_experts_run as narrow
import record as r
import retrieval_check
import search_check
import study
import torch
import vector_draft_run as vectors
import w3_gate_trace_check as check
from transformers import AutoTokenizer

base = check.prior.base


def raw(t):
    return t.contiguous().view(torch.uint8).cpu().numpy().tobytes()


def hash_bits(t):
    return hashlib.sha256(raw(t)).hexdigest()


class Snapshot:
    """Private, capture-resident buffers. Only routing bytes and digests leave the GPU for the report."""

    def __init__(self, dev, n):
        self.n = n

        def allocate(*sizes):
            return torch.empty((check.LAYERS, *sizes), device=dev, dtype=torch.bfloat16)

        self.x = allocate(n, 2048)
        self.labels = torch.empty((check.LAYERS, n, 8), device=dev, dtype=torch.int64)
        self.mid = allocate(n * 8, 512)
        self.down = allocate(n * 8, 2048)
        self.panels = []
        self.done = 0
        self.columns = None

    def save(self):
        return tuple(v.clone() for v in (self.x, self.labels, self.mid, self.down))


def capture(api, runner):
    front = api.front
    moe = import_module(api.__name__ + ".moe")
    w3 = import_module(api.__name__ + ".w3")
    jobs, project = moe._jobs, w3.project
    by_width = {n: Snapshot(runner.device, n) for n in check.WIDTHS}

    def inputs(binding, op, x, labels):
        if torch.cuda.is_current_stream_capturing():
            b = by_width[x.size(0)]
            layer = len(b.panels)
            ev.check(
                layer == b.done
                and (b.columns is None or b.columns is front._W3_COLUMNS.get()),
                "Inconsistent W3 operands",
            )
            b.columns = front._W3_COLUMNS.get()
            b.panels.append((op.experts.up, op.experts.down))
            b.x[layer].copy_(x.view(b.n, 2048))
            b.labels[layer].copy_(labels)
        return jobs(binding, op, x, labels)

    def outputs(x, w, labels, *args, **kwargs):
        y = project(x, w, labels, *args, **kwargs)
        if torch.cuda.is_current_stream_capturing() and x.size(-1) == 512:
            b = by_width[labels.size(0)]
            ev.check(b.panels[b.done][1] is w, "Disordered down projection")
            b.mid[b.done].copy_(x)
            b.down[b.done].copy_(y)
            b.done += 1
        return y

    with patch.object(moe, "_jobs", inputs), patch.object(w3, "project", outputs):
        blocks, trace = narrow.capture(api, runner, "narrow", False)
    ev.check(
        all(
            b.done == len(b.panels) == check.LAYERS and b.columns is not None
            for b in by_width.values()
        ),
        "Missing captured tensors",
    )
    return blocks, trace, by_width


def collect(api, att, runner, inputs, tok, mtp, d):
    plan = runner.w3_prefill_plan()
    reference, events = check.prior.controls(mtp)
    blocks, d["capture"], by_width = capture(api, runner)
    cls = import_module(api.__name__ + ".target").Block
    verify = cls.verify
    saved = {key: [] for key in inputs}

    def retain(block, current, proposal):
        out = verify(block, current, proposal)
        ev.check(blocks[block.width] is block, "Wrong W3 block")
        snapshots.append(by_width[block.width].save())
        return out

    with vectors.select(runner, blocks):
        for key, x in inputs.items():
            snapshots = saved[key]
            with (
                common.session(api, att, runner, plan, check.prior.REPLAY) as calls,
                patch.object(cls, "verify", retain),
            ):
                proof = common.proof(runner, x, key, tok)
            study.equal(proof, reference[key], "Changed full-model result")
            seen = common.history(runner, check.prior.REPLAY, proof["tokens"]) | {
                "proof": ev.fingerprint(proof),
                "mixer": dict(calls),
            }
            study.equal(seen, events[key], "Changed generation history")
            widths = Counter(str(a.size(1)) for a, *_ in snapshots)
            study.equal(
                dict(widths),
                {k: v[0] for k, v in seen["widths"].items()},
                "Missing verification trace",
            )
            d["proof"][key] = proof
            d["events"][key] = seen
            print(
                "exact",
                key,
                proof["tokens"],
                len(snapshots),
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
    torch.cuda.synchronize()
    return by_width, saved


def build(api, runner, b, mode, stream):
    f = api.front
    w3 = import_module(api.__name__ + ".w3")
    moe = import_module(api.__name__ + ".moe")
    silu = runner.tables[0]

    def work():
        mid = []
        output = []
        with f.narrow_experts(), f._column_tiles(b.columns):
            for j, (up, down) in enumerate(b.panels):
                ids = b.labels[j]
                jobs, x = f._gather(runner.front, ids, activation=b.x[j])
                if mode == "split":
                    z = w3.project(x, up, ids, jobs, vectors=True)
                    y = x.new_empty((b.n * 8, 512))
                    moe._activate[(b.n * 32,)](z, silu, y, VECTORS=True, num_warps=1)
                else:
                    y = w3._gated(x, up, ids, jobs, silu, check.MODES[mode])
                mid.append(y)
                output.append(w3.project(y, down, ids, jobs, vectors=True))
        return mid, output

    for _ in range(3):
        work()
    graph = torch.cuda.CUDAGraph()
    with f.observe(graph_only=True) as calls, torch.cuda.graph(graph, stream=stream):
        mark = api.checks._CAPTURING.set(True)
        try:
            mid, output = work()
        finally:
            api.checks._CAPTURING.reset(mark)
    trace = dict(Counter(calls))
    study.equal(trace, check.expected(mode), "Changed Rust calls")
    return (graph, mid, output), trace


def measure(record, b, blocks, idx):
    x, labels, mid, down = record
    b.x.copy_(x)
    b.labels.copy_(labels)
    # Hold separate graph outputs through both sweeps. No stacking, checking,
    # file I/O or CPU transfers between the start and end events.
    plan = check.order(idx)
    timers = [
        (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
        for _ in plan
    ]
    for name, (start, end) in zip(plan, timers, strict=True):
        start.record()
        blocks[name][0].replay()
        end.record()
    marks = []
    for _, ys, zs in blocks.values():
        for actual, ref in ((ys, mid), (zs, down)):
            marks.append(
                torch.eq(
                    torch.stack(actual).view(torch.int16), ref.view(torch.int16)
                ).all()
            )
    ev.check(
        torch.stack(marks).all().item(), "Changed activated or projected BF16 word"
    )
    ev.check(
        torch.isfinite(mid).all().item() and torch.isfinite(down).all().item(),
        "Nonfinite trace",
    )
    ev.check(torch.equal(labels, labels.byte().long()), "Invalid expert index")
    elapsed = [s.elapsed_time(e) for s, e in timers]
    routes = raw(labels.byte())
    step = 8 * b.n
    return {
        "width": b.n,
        "routes": hashlib.sha256(routes).hexdigest(),
        "entries": sum(
            len(set(routes[i : i + step])) for i in range(0, len(routes), step)
        ),
        "activation": hash_bits(x),
        "mid": hash_bits(mid),
        "down": hash_bits(down),
        "matched": list(blocks),
        "order": plan,
        "ms": elapsed,
    }, routes


def compare(api, att, runner, tensors, tok, d, mtp):
    banks, saved = collect(api, att, runner, tensors, tok, mtp, d)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    routes = bytearray()
    blocks = {}
    count = 0
    with torch.cuda.stream(stream):
        for n, b in banks.items():
            blocks[n] = {}
            d["graphs"][str(n)] = {}
            for mode in check.MODES:
                blocks[n][mode], d["graphs"][str(n)][mode] = build(
                    api, runner, b, mode, stream
                )
            print("graphs", n, torch.cuda.max_memory_allocated(), flush=True)
        for key, items in saved.items():
            d["trace"][key] = []
            for record in items:
                n = record[0].size(1)
                row, labels = measure(record, banks[n], blocks[n], count)
                routes.extend(labels)
                d["trace"][key].append(row)
                count += 1
                if count % 50 == 0:
                    print("checked", count, flush=True)
    torch.cuda.current_stream().wait_stream(stream)
    return bytes(routes)


@torch.inference_mode()
def evaluate(a, keys, sources, callback):
    """Load one model, preflight a shared decoder and return its proof for auditing."""
    r.setup()
    _, mtp = check.prior.prior.control(a.inputs, True)
    raw = base.bench.tokens(a.fixtures)
    manifest = base.bench.manifest(raw)
    study.equal(manifest, mtp["fixtures"], "Different prompts")
    a.folder.mkdir(exist_ok=True, parents=True)
    target = a.folder / "measure.json"
    pending = target.with_suffix(".pending")
    ev.check(not target.exists() and not pending.exists(), "Use a new output")
    path = a.private / (base.PROFILE + ".safetensors")
    ev.check(study.file_hash(path) == mtp["source"], "Wrong W3 cache")
    d = r.environment([retrieval_check.source(n) for n in sorted(sources)])
    d.update(
        source=mtp["source"],
        fixtures=manifest,
        anchor=mtp["verified"],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    items = {k: raw[k] for k in keys}
    cfg = base.policy()
    torch.cuda.reset_peak_memory_stats()
    api, binary, att, rms = dash_run.modules()
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    draft = api.load_mtp(
        a.root, binary=binary, projection_bits=tuple(cfg["bits"]), **cfg["draft"]
    )
    tensors = {
        k: torch.tensor([v], device="cuda", dtype=torch.long) for k, v in items.items()
    }
    with (
        att.rust_window(),
        api.fused_residual(),
        api.front.narrow_int8(False),
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            capacity=cfg["capacity"],
            retain_prefill=True,
            draft=draft,
            window_limit=cfg["window"],
            **cfg["settings"],
        ) as runner,
        api.fused_residual(False),
    ):
        ev.check(runner.head is None, "Unscreened target required")

        result = callback(api, att, runner, tensors, tok, d, mtp)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    return pending, target, result


def run(a):
    def replay(api, att, runner, tensors, tok, d, mtp):
        d.update(config=check.config(), events={}, proof={}, trace={}, graphs={})
        return compare(api, att, runner, tensors, tok, d, mtp)

    pending, target, routes = evaluate(a, check.prior.CASES, check.SOURCE, replay)
    info = check.audit(ev.read(pending), routes, a.inputs, True)
    print(info["all"], flush=True)
    with (a.folder / "routes.bin").open("xb") as f:
        f.write(routes)
    pending.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "private", "inputs", "fixtures", "folder"):
        p.add_argument(arg, type=Path)
    run(p.parse_args())
