"""Measure sixteen-position sparse verification on native-confirmed continuations."""

import argparse
import importlib
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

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
import torch
from transformers import AutoTokenizer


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


def set_layout(runner, striped):
    # Benchmark only. Both captures share one address per K cache, and
    # every request starts with a fresh prompt reset in the active layout.
    runner.rust_striped_k = runner._captured_striped_k = striped
    for buf in runner.prefixes.values():
        buf.striped = striped


def single(runner, api, *, switch_layout=False):
    """Capture the last unpaired step into the same buffers and check its state."""
    ev.check(not runner.cpu and not runner._only_ids, "Need the resident target")
    state = importlib.import_module(api.__name__ + ".checks")._CAPTURING
    ids = (torch.arange(17, device=runner.device) * 321 + 241).view(1, -1)
    cache = runner._prefill(ids).cache
    token = ids.new_full((1, 1), 121)

    def proof():
        runner._load(cache, 17)
        score = runner._step(token)
        return parts_hash(
            (score, runner.position, *(x for _, x, _ in runner._views(cache)))
        )

    expected = proof()
    if switch_layout:
        set_layout(runner, True)
    runner._load(cache, 17)
    side = torch.cuda.Stream(device=runner.device)
    side.wait_stream(runner.stream)
    with torch.cuda.stream(side):
        for _ in range(2):
            runner._body()
    runner.stream.wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    marker = state.set(True)
    try:
        with torch.cuda.graph(graph, stream=side):
            logits = runner._body()
    finally:
        state.reset(marker)
    runner.graph, runner.logits = graph, logits
    study.equal(proof(), expected, "Changed single-position target")
    return graph, logits


def index_controls(runner, api, att, initial, dots, stripes=None, gathered=None):
    """Compare all eleven verification widths and the final one-token graph."""
    blocks = dict(runner.blocks)
    blocks[1] = runner.graph, runner.logits
    other = {}
    gather = gathered is not None
    switch = stripes is not None and not gather
    compact = []
    inserts = []
    with (
        att.suffix.observe(stripes=inserts, previous=True, gathered=compact) as calls,
        att.ranking.observe(prior=not (switch or gather)) as off,
    ):
        other[1] = single(runner, api, switch_layout=switch)
        for n, current in runner.blocks.items():
            block = type(current)(
                runner,
                n,
                runner.predictor.taps,
                expert_tile=current.expert_tile,
                attn_tile=current.attn_tile,
                rust_mixer=current.rust_mixer,
            )
            # _preflight creates a screened-head graph for each small
            # width. Both paths use that same new graph, whose private
            # input is copied from the active verifier at replay time.
            if n <= 8:
                runner.head.graphs.pop(n)
            runner._preflight(block)
            other[n] = block
    cap = runner.capacity

    def counts(width, values):
        out = [values.count((width, n)) for n in check.WIDTHS]
        ev.check(sum(out) == len(values), "Unexpected ranked width")
        return out

    if gather:
        evidence = {
            "attention": {
                "striped": counts(cap, calls),
                "gather": counts(cap, initial),
            },
            "index": {
                "striped": counts(cap // 4, off),
                "gather": counts(cap // 4, dots),
            },
            "striped": {
                "striped": counts(cap, inserts),
                "gather": counts(cap, stripes),
            },
            "gathered": {
                "striped": gather_counts(cap, compact),
                "gather": gather_counts(cap, gathered),
            },
        }
        check.gather_placement(evidence, cap)
        return {"striped": other, "gather": blocks}, evidence
    if switch:
        evidence = {
            "attention": {"plain": counts(cap, initial), "striped": counts(cap, calls)},
            "index": {
                "plain": counts(cap // 4, dots),
                "striped": counts(cap // 4, off),
            },
            "striped": {"plain": counts(cap, stripes), "striped": counts(cap, inserts)},
        }
        check.index_placement(evidence, striped=True)
        return {"plain": blocks, "striped": other}, evidence
    evidence = {
        "attention": {"torch": counts(cap, calls), "rust": counts(cap, initial)},
        "index": {"torch": counts(cap // 4, off), "rust": counts(cap // 4, dots)},
    }
    check.index_placement(evidence)
    return {"rust": blocks, "torch": other}, evidence


def gather_counts(cap, logs):
    warps = {16384: 4, 32768: 2}[cap]
    counts = [logs.count((cap, n, warps)) for n in (1, 2, 3)]
    ev.check(sum(counts) == len(logs), "Unexpected grouped query")
    return counts


def activate(runner, groups, arm):
    if arm in (*check.STRIPED, "gather"):
        set_layout(runner, arm != "plain")
    for n, block in groups[arm].items():
        if n == 1:
            runner.graph, runner.logits = block
        else:
            runner.blocks[n] = block
    runner.block = runner.blocks[128]
    first.select(runner, "mixer")


def parts_hash(parts):
    return ev.fingerprint([accuracy.checksum(t) for t in parts])


def state(buf, n):
    return parts_hash(
        (
            buf.read_keys(n) if getattr(buf, "striped", False) else buf.keys[:, :, :n],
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


def alternate(att, calls, cap, n):
    # Only this isolated replay probe needs both live layouts at once.
    # Allocate it after the whole-model timing and peak-memory reading.
    out = []
    for tail, (buf, *args) in calls:
        ev.check(not buf.striped, "Expected serial calls in ordinary K order")
        other = att.bounded.Prefix(buf.keys.device, cap, striped=True)
        att.watch._write(other.keys[:, :, :n], buf.keys[:, :, :n])
        other.values[:, :, :n].copy_(buf.values[:, :, :n])
        other.unsafe[:n].copy_(buf.unsafe[:n])
        other.groups.copy_(buf.groups)
        other.tail.copy_(tail)
        out.append((tail, (other, *args)))
    return out


def probe(att, calls, signatures, cap, arms=check.ARMS):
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

    with att.ranking.observe(prior=True), att.suffix.observe(previous=True):
        for record, pair in zip(signatures, calls, strict=True):
            record["serial"] = checksums(pair, serial(pair))
    graphs = {}
    outputs = {}
    copies = {
        name: alternate(att, calls, cap, n)
        if name == "striped" and arms != check.GATHER
        else calls
        for name in arms
    }
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    for name in arms:
        rust = name in ("rust", "gather", *check.STRIPED)
        compact = []
        stripes = []
        with (
            att.suffix.observe(
                split=name == "split",
                stripes=stripes,
                previous=name != "gather",
                gathered=compact,
            ) as trace,
            att.ranking.observe(prior=not rust) as dots,
        ):
            with torch.cuda.stream(side):
                for pair in copies[name]:
                    one(pair)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                outputs[name] = [one(pair) for pair in copies[name]]
            graphs[name] = graph
        expected = [(cap, 8)] * 40 if name == "split" else [(cap, 16)] * 20
        study.equal(trace, expected, "Unexpected sparse graph")
        study.equal(
            stripes, expected if name in check.GATHER else [], "Unexpected K layout"
        )
        study.equal(
            dots,
            [(cap // 4, 16)] * 20 if rust else [],
            "Unexpected index calls",
        )
        if arms == check.GATHER:
            study.equal(
                gather_counts(cap, compact),
                check.inner(cap, [(16, 20)]) if name == "gather" else [0] * 3,
                "Unexpected gather replay",
            )
        torch.cuda.current_stream().wait_stream(side)
        side.wait_stream(torch.cuda.current_stream())

    for _ in range(6):
        for graph in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    events = []
    for order in check.orders(arms):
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
        for rec, pair, output in zip(
            signatures, copies[arm], outputs[arm], strict=True
        ):
            rec[arm] = checksums(pair, output)
            study.equal(rec[arm], rec["serial"], "Changed attention output or state")
    return {"layers": signatures, "times_us": times}


def prepare(root, data, cap, packages, *, gather=False):
    # "index" labels a measurement, while dash.prepare uses "mode" to
    # choose which widths and optimizations to install. Both comparisons
    # must retain the wide, linked, 32-row mixer layout.
    plan = {"mode": "mixer"}
    if gather:
        plan["striped"] = True
    model, ctx, _ = dash.prepare(root, plan, False, capacity=cap, packages=packages)
    data["draft_bytes"] = plan["draft_bytes"]
    return model, ctx


def run(root, records, folder, cap, *, index=False, striped=False, gather=False):
    arms, part = check.feature(index, striped, gather)
    if gather:
        ev.check(cap in check.LONG, "Gather comparison needs 16384 or 32768")
    r.setup()
    base = ev.read(records / "reference.json")
    ev.validate(base, base)
    control = ev.read(folder / f"{cap}-reference.json")
    prior = ev.read(folder / f"{cap}-mixer.json")
    ranked.verify(control, base, None, cap, git=True)
    ranked.verify(prior, base, control, cap, git=True)
    path = folder / f"{cap}-{part}.json"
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
        mode="mixer" if part == "panels" else part,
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
    model, ctx = prepare(root, data, cap, packages, gather=gather)
    ids = []
    with torch.inference_mode(), ExitStack() as stack:
        # Reproduce the original split/joint crossover with the corrected
        # PyTorch scorer. The index crossover keeps joint attention fixed.
        stripes = [] if striped or gather else None
        compact = [] if gather else None
        with (
            att.suffix.observe(stripes=stripes, gathered=compact) as initial,
            att.ranking.observe(prior=not (index or striped or gather)) as dots,
        ):
            runner = stack.enter_context(ctx)
        if index or striped or gather:
            groups, data["graphs"] = index_controls(
                runner, api, att, initial, dots, stripes, compact
            )
        else:
            with att.ranking.observe(prior=True):
                groups, data["graphs"] = controls(runner, att, initial)
        print("capture", data["graphs"], flush=True)
        data["layout"] = first.layout(runner, initial)
        activate(runner, groups, arms[1])
        traces = r.runner_stamp(runner, tok)
        study.equal(traces, base["traces"], "Fixed short traces")
        data["traces"] = ev.fingerprint(traces)
        torch.cuda.reset_peak_memory_stats()
        for arm in arms:
            activate(runner, groups, arm)
            results = {}
            for task, inputs in prompts.items():
                dst = ids if task == "table" and arm == arms[1] else None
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
        for arm in check.plan(arms):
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
        activate(runner, groups, arms[0] if striped else arms[1])
        with att.ranking.observe(prior=not (index or striped or gather)):
            calls, signatures = fetch(api, runner, prompts["table"], ids)
        data["table_ids"] = ids
        data["probe"] = probe(att, calls, signatures, cap, arms)
    data["verified"] = ev.fingerprint(data)
    check.verify(
        data,
        base,
        control,
        prior,
        cap,
        git=True,
        index=index,
        striped=striped,
        gather=gather,
    )
    if gather:
        check.matched_inputs(ev.read(folder / f"{cap}-striped.json"), data)
    if striped:
        check.matched_inputs(ev.read(folder / f"{cap}-index.json"), data)
    if index:
        check.matched_inputs(ev.read(folder / f"{cap}-panels.json"), data)
    r.save(path, data)
    print("verified", data["verified"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "records", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("capacity", type=int, choices=text.LENGTH)
    feature = p.add_mutually_exclusive_group()
    feature.add_argument(
        "--gather",
        action="store_true",
        help="Use gathered queries against the same striped K.",
    )
    feature.add_argument(
        "--striped",
        action="store_true",
        help="Replace only the physical K layout and its append routine.",
    )
    feature.add_argument(
        "--index",
        action="store_true",
        help="Replace only the index dots, including one-step fallback.",
    )
    a = p.parse_args()
    run(
        a.root,
        a.records,
        a.folder,
        a.capacity,
        index=a.index,
        striped=a.striped,
        gather=a.gather,
    )
