"""Measure sixteen-position sparse verification on native-confirmed continuations."""

import argparse
import importlib
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run as dash
import evidence as ev
import ranked_inputs as text
import ranked_panel_check as check
import ranked_suffix_check as ranked
import ranked_suffix_run as first
import record as r
import retrieval_check
import search_check
import study


def controls(runner, att, initial):
    blocks = {n: runner.blocks[n] for n in ranked.WIDE}
    other = {}
    with att.suffix.observe(split=True) as calls:
        for n, current in blocks.items():
            block = type(current)(
                runner,
                n,
                (),
                expert_tile=current.expert_tile,
                attn_tile=current.attn_tile,
                rust_mixer=current.rust_mixer,
            )
            runner._preflight(block)
            other[n] = block
    cap = runner.capacity
    evidence = {
        "joint": [initial.count((cap, n)) for n in (8, 16)],
        "split": [calls.count((cap, n)) for n in (8, 16)],
    }
    check.placement(evidence)
    return {"joint": blocks, "split": other}, evidence


def activate(runner, groups, arm):
    runner.blocks.update(groups[arm])
    runner.block = runner.blocks[128]
    first.select(runner, "mixer")


def parts_hash(parts):
    return ev.fingerprint([accuracy.checksum(t) for t in parts])


def state(buf, n):
    return parts_hash(
        (
            buf.keys[:, :, :n],
            buf.values[:, :, :n],
            buf.groups[:, : (n + 3) // 4],
            buf.tail,
            buf.unsafe[:n],
        )
    )


def fetch(api, runner, inputs, ids):
    """Save the real ten QSA calls as the target consumes the first 16 IDs."""
    prompt = inputs.input_ids
    n = prompt.size(1)
    cache = runner._prefill(prompt).cache
    runner._load(cache, n)
    del cache
    calls, signatures = [], []
    causal = runner.attention.causal
    append = causal.append
    forward = importlib.import_module(api.__name__ + ".target").forward
    layers = {id(p): i for i, p in runner.prefixes.items()}

    def record(prefix, op, query, kv, index, angles, offsets):
        ev.check(offsets.tolist() == list(range(n, n + 16)), "Wrong ranked positions")
        x = (
            prefix,
            op,
            query.clone(),
            kv.clone(),
            index.clone(),
            tuple(v.clone() for v in angles),
            offsets.clone(),
        )
        calls.append((prefix.tail.clone(), x))
        signatures.append(
            {
                "layer": layers[id(prefix)],
                "projections": parts_hash((query, kv, index, *angles, offsets)),
                "prefix": state(prefix, n),
            }
        )
        return append(*x)

    tokens = torch.tensor(ids[:16], device=runner.device, dtype=torch.long).view(16, 1)
    with patch.object(causal, "append", record):
        output = runner._score(forward(runner, tokens)[0])
    ev.check(output.numel() == 16 * ev.V, "Missing unfiltered scores")
    got = output.view(16, ev.V).argmax(-1).tolist()
    study.equal(got, ids[1:17], "Changed teacher-forced continuation")
    return calls, signatures


def probe(att, calls, signatures, cap):
    """Test every position against individual calls, then time both graphs."""
    append = att.causal.append
    n = text.LENGTH[cap]

    def one(pair):
        tail, args = pair
        # Prior K/V entries never change. Both paths overwrite all 16 new
        # positions, including the first partial group, before using them.
        args[0].tail.copy_(tail)
        return append(*args)

    def serial(pair):
        tail, (buf, op, q, kv, index, angles, pos) = pair
        buf.tail.copy_(tail)
        out = []
        for i in range(16):
            sl = slice(i, i + 1)
            out.append(
                append(
                    buf,
                    op,
                    q[sl],
                    kv[sl],
                    index[sl],
                    tuple(a[sl] for a in angles),
                    pos[sl],
                )
            )
        return tuple(torch.cat(v) for v in zip(*out, strict=True))

    def checksums(pair, result):
        return [parts_hash(result), state(pair[1][0], n + 16)]

    for record, pair in zip(signatures, calls, strict=True):
        record["serial"] = checksums(pair, serial(pair))
    graphs = {}
    outputs = {}
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    for name in check.ARMS:
        with att.suffix.observe(split=name == "split") as trace:
            with torch.cuda.stream(side):
                for pair in calls:
                    one(pair)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                outputs[name] = [one(pair) for pair in calls]
            graphs[name] = graph
        expected = [(cap, 8)] * 40 if name == "split" else [(cap, 16)] * 20
        study.equal(trace, expected, "Unexpected sparse graph")
        torch.cuda.current_stream().wait_stream(side)
        side.wait_stream(torch.cuda.current_stream())

    for _ in range(6):
        for graph in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    events = []
    for order in check.ORDERS:
        for arm in order:
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            for _ in range(check.REPEATS):
                graphs[arm].replay()
            end.record()
            events.append((arm, begin, end))
    torch.cuda.synchronize()
    times = {k: [] for k in graphs}
    for arm, begin, end in events:
        times[arm].append(1000 * begin.elapsed_time(end) / (len(calls) * check.REPEATS))
    for arm, graph in graphs.items():
        graph.replay()
        for rec, pair, output in zip(signatures, calls, outputs[arm], strict=True):
            rec[arm] = checksums(pair, output)
            study.equal(rec[arm], rec["serial"], "Changed attention output or state")
    return {"layers": signatures, "times_us": times}


def run(root, records, folder, cap):
    r.setup()
    base = ev.read(records / "reference.json")
    ev.validate(base, base)
    control = ev.read(folder / f"{cap}-reference.json")
    prior = ev.read(folder / f"{cap}-mixer.json")
    ranked.verify(control, base, None, cap, git=True)
    ranked.verify(prior, base, control, cap, git=True)
    path = folder / f"{cap}-panels.json"
    ev.check(not path.exists(), "Expected a new record")
    meta = text.metadata(cap)
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    prompts = {}
    for task, info in meta.items():
        x = r.q.encode(tok, text.prompt(cap, task))
        study.equal(
            accuracy.digest(x.input_ids[0].tolist()), info["ids"], "Changed prompt"
        )
        prompts[task] = x
    data = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    data.update(
        mode="mixer",
        capacity=cap,
        prompts=meta,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        reference=control["verified"],
        prior=prior["verified"],
        proof={},
        runs=[],
    )
    packages = dash.modules()
    api, _, att, _ = packages
    model, ctx, _ = dash.prepare(root, data, False, capacity=cap, packages=packages)
    ids = []
    with torch.inference_mode(), ExitStack() as stack:
        with att.suffix.observe() as initial:
            runner = stack.enter_context(ctx)
        groups, data["graphs"] = controls(runner, att, initial)
        print("capture", data["graphs"], flush=True)
        data["layout"] = first.layout(runner, initial)
        activate(runner, groups, "joint")
        traces = r.runner_stamp(runner, tok)
        study.equal(traces, base["traces"], "Fixed short traces")
        data["traces"] = ev.fingerprint(traces)
        torch.cuda.reset_peak_memory_stats()
        for arm in check.ARMS:
            activate(runner, groups, arm)
            results = {}
            for task, inputs in prompts.items():
                dst = ids if task == "table" and arm == "joint" else None
                results[task] = dash.proof(
                    model, runner, inputs, text.MAXIMUM[task], False, confirmed=dst
                )
                study.equal(
                    results[task],
                    control["proof"]["reference"][task],
                    "Changed FP32 logits, tokens or final state",
                )
                print("proof", cap, arm, task, results[task]["tokens"], flush=True)
            data["proof"][arm] = results
        for arm in check.PLAN:
            activate(runner, groups, arm)
            samples = {}
            for task, inputs in prompts.items():
                result = dash.timed(
                    runner,
                    inputs,
                    text.MAXIMUM[task],
                    "mixer",
                    data["proof"][arm][task],
                )
                samples[task] = result
                print(cap, arm, task, round(ranked.dash.rate(result), 2), flush=True)
            data["runs"].append({"arm": arm, "method": "mixer", "samples": samples})
        data["peak"] = torch.cuda.max_memory_allocated()
        activate(runner, groups, "joint")
        calls, signatures = fetch(api, runner, prompts["table"], ids)
        data["table_ids"] = ids
        data["probe"] = probe(att, calls, signatures, cap)
    data["verified"] = ev.fingerprint(data)
    check.verify(data, base, control, prior, cap, git=True)
    r.save(path, data)
    print("verified", data["verified"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "records", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("capacity", type=int, choices=text.LENGTH)
    a = p.parse_args()
    run(a.root, a.records, a.folder, a.capacity)
