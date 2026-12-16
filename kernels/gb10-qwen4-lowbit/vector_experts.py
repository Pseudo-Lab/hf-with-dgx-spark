"""Replay real Qwen4 prompt and decode experts across eight held-out layers."""

import argparse
import importlib
from pathlib import Path
from unittest.mock import patch

import kernels
import torch

import accelerated
import accuracy
import boundary
import evidence as ev
import expert_run
import greedy_run
import lane_bench
import prefill_latency as trial
import prefill_latency_check as prior
import record as r
import retrieval_check
import study
import trace_check
import vector_experts_check as check


def collect(runner, x, n, ref, cls, keys, slots):
    saved = {key: [] for key in slots}
    prompt = {}
    step = runner._step
    grouped = cls.grouped

    def remember(token):
        logits = step(token)
        # Hold the first eight true post-prefill activations. The clones
        # inside the capture are overwritten by the following replay.
        for key, pair in slots.items():
            if len(saved[key]) < check.WIDTH:
                saved[key].append(tuple(v.clone() for v in pair))
        return logits

    def gather(w, value, plan):
        if w in keys:
            key = keys[w]
            ev.check(key not in prompt, "Repeated grouped prefill")
            prompt[key] = value.clone(), plan
        return grouped(w, value, plan)

    with patch.object(runner, "_step", remember), patch.object(cls, "grouped", gather):
        trace = boundary.candidate(runner, x, n)
    study.equal(trace, ref["trace"], "Raw logits, scores, IDs and cache")
    ev.check(
        set(slots) == set(prompt) == set(keys.values())
        and all(len(v) == check.WIDTH for v in saved.values()),
        "Missing captured activation",
    )
    ids, logits = runner.generate(x.input_ids, n, fixed=True)
    state = greedy_run.cache_after(runner, x.input_ids.size(1) + n - 1)
    ev.check(
        not logits
        and accuracy.digest(ids) == trace["output_sha256"]
        and state == trace["state"],
        "Different screened output",
    )
    proof = {
        "trace": ev.fingerprint(trace),
        "screened": ev.fingerprint([trace["output_sha256"], state]),
    }
    pairs = {}
    for key, values in saved.items():
        a, b = zip(*values, strict=True)
        routes = torch.cat(b).reshape(check.WIDTH, 8)
        ev.check(
            bool(((routes >= 0) & (routes < 256)).all())
            and bool((routes.sort(1).values.diff(dim=1) > 0).all()),
            "Bad selected experts",
        )
        pairs[key] = (torch.cat(a), routes)
    return proof, (prompt, pairs)


def capture(api, a, data, reference, control):
    att, rms = (kernels.get_local_kernel(p / "build") for p in prior.PACKAGES[1:])
    model = api.load_lossless(a.root, dense="extended")
    api.prepare_(model, rust_vector_experts=True, rust_attn_proj=True)
    cls = importlib.import_module(api.__name__ + ".exponent").Exponents
    keys = {}
    total = 0
    for i, layer in enumerate(model.model.language_model.layers):
        for suffix in ("up", "down"):
            w = getattr(layer.mlp.experts, suffix)
            ev.check(type(w) is cls and w.vectorized and w.paired, "Scalar weights")
            total += w.nbytes
            if i in check.LAYERS:
                keys[w] = (i, suffix)
    data["pairs"] = expert_run.paired_counts(model, True)
    data["experts"] = total
    project = cls.project
    slots = {}

    def tap(w, x, ids, *, mapped=None):
        if w in keys and torch.cuda.is_current_stream_capturing():
            ev.check(ids.numel() == 8 and keys[w] not in slots, "Unexpected capture")
            slots[keys[w]] = (x.clone(), ids.clone())
        return project(w, x, ids, mapped=mapped)

    accelerated.release()
    batches = []
    print("Loaded", total, flush=True)
    with (
        torch.inference_mode(),
        patch.object(cls, "project", tap),
        api.decoder(
            model,
            att,
            rms=rms,
            accelerated=True,
            router=True,
            rust_gate_kv=True,
            screen_head=True,
            screen_bits=4,
            retain_prefill=True,
            capacity=prior.CAPACITY,
        ) as runner,
    ):
        for (name, x, n), ref in zip(
            trial.prompts(a.root), reference["rows"], strict=True
        ):
            ev.check(
                name == ref["name"]
                and accuracy.digest(x.input_ids[0].tolist()) == ref["inputs"],
                "Wrong input",
            )
            proof, batch = collect(runner, x, n, ref, cls, keys, slots)
            data["proof"].append(dict(name=name, **proof))
            batches.append(batch)
            print("Matched", name, n, flush=True)
    del runner
    keys.clear()
    slots.clear()
    accelerated.release()
    data["weights"] = expert_run.verify(api, model, a, control)
    return batches


def replay(graph, count):
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(count):
        graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)


def inputs(api, w, values, d):
    if d == 0:
        x, plan = values
        expect = torch.nn.functional.grouped_mm(x, w.transpose(1, 2), offs=plan[0])
        return (x, plan[0], plan), expect
    v, ids = values
    ids = ids[:d]
    x = v[:d] if w.shape[-1] == 2048 else v[: 8 * d]
    vectors = x.repeat_interleave(8, 0) if w.shape[-1] == 2048 else x
    expect = torch.cat(
        [
            torch.bmm(w[k], vec[:, :, None]).squeeze(-1)
            for k, vec in zip(ids, vectors.split(8), strict=True)
        ]
    )
    mapped = api.kernels.fragments.coalesce(ids) if d > 1 else None
    return (x, ids, mapped), expect


def measure(api, raw, packed, samples, idx, d):
    data, expected = zip(
        *(inputs(api, w, x, d) for w, x in zip(raw, samples, strict=True)), strict=True
    )

    def op(item, w):
        x, ids, plan = item
        return w.project(x, ids, mapped=plan) if d else w.grouped(x, plan)

    # Timed graphs contain only the projections on eight different layers.
    # Both layouts get the same prepared input, job plan and gather index.
    order = check.order(idx, d)
    graphs = {}
    digest = lane_bench.digest(expected)
    runs = {}
    for tag in order[0]:
        graph, outputs = lane_bench.execute(
            op, list(zip(data, packed[tag], strict=True))
        )
        ev.check(
            all(
                torch.equal(o.view(torch.int16), e.view(torch.int16))
                for o, e in zip(outputs, expected, strict=True)
            ),
            "Changed projection",
        )
        runs[tag] = {"output": lane_bench.digest(outputs), "ms": []}
        graphs[tag] = graph, outputs

    for _ in range(check.WARMUPS):
        for graph, _ in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    count = check.replays(d)
    for pair in order:
        for tag in pair:
            runs[tag]["ms"].append(replay(graphs[tag][0], count))
    for _, outputs in graphs.values():
        ev.check(lane_bench.digest(outputs) == digest, "Changed graph replay")

    return {
        "name": prior.CASES[idx][0],
        "width": d,
        "input": lane_bench.digest(x for x, _, _ in data),
        "routes": lane_bench.digest(ids for _, ids, _ in data),
        "assignments": [
            int(ids.unique().numel())
            if d
            else int((ids.diff(prepend=ids.new_zeros(1)) > 0).sum())
            for _, ids, _ in data
        ],
        "jobs": [] if d else [list(plan[2]) for _, _, plan in data],
        "elements": sum(v.numel() for v in expected),
        "reference": digest,
        "order": order,
        "replays": count,
        "runs": runs,
    }


@torch.inference_mode()
def benchmark(api, reader, batches, name, side):
    shape = check.tiles.SHAPES[name]
    raw = [
        reader.tensor(
            f"model.language_model.layers.{i}.mlp.experts.{name}",
            (256, *shape),
            torch.bfloat16,
        ).cuda()
        for i in check.LAYERS
    ]
    mod = importlib.import_module(api.__name__ + ".exponent")
    packed = {}
    meta = {}
    for key in check.METHODS:
        vec = key == "vector"
        binding = mod.qualify(raw[0].device, paired=True, vectorized=vec)
        weights = [mod.Exponents(w, binding, paired=True, vectorized=vec) for w in raw]
        ev.check(
            all(w.paired and w.vectorized is vec for w in weights), "Wrong packing"
        )
        packed[key] = weights
        meta[key] = {
            "bytes": sum(w.nbytes for w in weights),
            "overflow": [w.overflow_pairs for w in weights],
            "restored": lane_bench.digest(w.restore() for w in weights),
        }
    rows = []
    for idx, (prompt, pairs) in enumerate(batches):
        for d in range(check.WIDTH + 1):
            values = [(pairs if d else prompt)[(i, side)] for i in check.LAYERS]
            row = measure(api, raw, packed, values, idx, d)
            rows.append(row)
            print(name, row["name"], d, *check.timing(row, idx, d), flush=True)
    return {
        "name": name,
        "weights": lane_bench.digest(raw),
        "formats": meta,
        "rows": rows,
    }


def run(a):
    path = a.folder / "vectors.json"
    ev.check(not path.exists(), "Use a new output folder")
    r.setup()
    base = ev.read(a.records / "reference.json")
    control = ev.read(a.records / "lossless-plus.json")
    ev.validate(control, base)
    ref = ev.read(a.traces / "reference.json")
    model = ev.read(a.traces / "model.json")
    prior.report(model, ref, base, control, True)
    data = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    data = dict(
        **data,
        reference=ref["verified"],
        model_trace=model["verified"],
        build={p.name: study.experiment.check_build(p) for p in prior.PACKAGES},
        layers=list(check.LAYERS),
        proof=[],
        groups=[],
        warmups=check.WARMUPS,
    )
    trace_check.environment(data, base)
    api = kernels.get_local_kernel(ev.HERE / "build")
    batches = capture(api, a, data, ref, control)
    accelerated.release()
    reader = api.loader._Shards(a.root)
    data["before"] = r.hardware()
    for name, side in zip(check.tiles.SHAPES, ("up", "down"), strict=True):
        data["groups"].append(benchmark(api, reader, batches, name, side))
        accelerated.release()
    data["after"] = r.hardware()
    data["verified"] = ev.fingerprint(data)
    r.save(path, data)
    check.report(data, ref, model, base, control, True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--traces", type=Path, default=prior.OUT)
    cli.add_argument("--private", type=Path, required=True)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    run(cli.parse_args())
