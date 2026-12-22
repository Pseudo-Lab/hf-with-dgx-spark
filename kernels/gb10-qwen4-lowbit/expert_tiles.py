"""Compare exact expert projections over the same eight real layers and routes."""

import argparse
from pathlib import Path

import kernels
import torch

import accuracy
import evidence as ev
import expert_tiles_check as check
import lane_bench
import record as r
import retrieval_check
import study


def variants(api, binding, raw, earlier, *, paired=False):
    if paired:
        return [
            api.exponent.Exponents(raw, binding, paired=flag) for flag in (False, True)
        ]
    a = api.lossless.encode(raw)
    api.kernels.loss_frag.transform(a)
    b = api.exponent.Exponents(raw, binding)
    weights = [a, b]
    if earlier is not None:
        old, old_binding = earlier
        original = old.exponent.Exponents(raw, old_binding)
        for first, second in zip(b.buffers(), original.buffers(), strict=True):
            ev.check(torch.equal(first, second), "Changed packed expert data")
        weights.append(original)
    for w in weights:
        ev.check(
            torch.equal(api.kernels.unpack(w).view(torch.int16), raw.view(torch.int16)),
            "Changed expert bits",
        )
    return weights


def inputs(api, binding, raw, spec, generator):
    phase, n, shared, size = spec
    e, _, k = raw.shape
    device = raw.device
    if phase == "prefill":
        labels = torch.arange(size // n, device=device).repeat_interleave(n)
        _, plan = api.kernels.schedule(labels)
        x = torch.randn(size, k, generator=generator, device=device, dtype=raw.dtype)
        expected = torch.nn.functional.grouped_mm(x, raw.transpose(1, 2), offs=plan[0])
        return (x, labels, plan), expected
    order = torch.randperm(e, generator=generator, device=device)
    tail = order[shared : shared + n * (8 - shared)].reshape(n, 8 - shared)
    ids = torch.cat([order[None, :shared].expand(n, shared), tail], dim=1)
    perm = torch.rand(n, 8, generator=generator, device=device).argsort(1)
    ids = ids.gather(1, perm)
    mapped = api.front._gather(binding, ids) if n > 1 else None
    x = torch.randn(
        n if k == 2048 else size, k, generator=generator, device=device, dtype=raw.dtype
    )
    vectors = x.repeat_interleave(8, 0) if k == 2048 else x
    # Use one reference BMM per position, matching independent decode steps.
    expected = torch.cat(
        [
            torch.bmm(raw[key], values[:, :, None]).squeeze(-1)
            for key, values in zip(ids, vectors.split(8), strict=True)
        ]
    )
    return (x, ids, mapped), expected


def paired_elapsed(graph):
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(check.PAIRED_REPLAYS):
        graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)


def measure(api, binding, spec, original, packed, seed, *, paired=False):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    data, control = zip(
        *(inputs(api, binding, w, spec, gen) for w in original), strict=True
    )
    phase = spec[0]
    order = check.TRIPLE if len(packed) == 3 else check.ORDER

    def project(item, w):
        x, ids, job = item
        if phase == "prefill":
            return api.kernels.grouped(x, w, job)
        if w.bits == 12:
            return api.kernels.loss_frag.project(x, w, ids, mapped=job)
        return w.project(x, ids, mapped=job)

    runs = {}
    graphs = {}
    # Mark grouped prefill active on the original Rust/Triton hybrid path.
    # Both layouts use exactly the same precomputed routing schedule.
    tokens = torch.arange(128, device="cuda").view(1, -1)
    with api.front.active(binding, tokens):
        for tag, weights in zip(order, packed, strict=True):
            graph, values = lane_bench.execute(
                project, list(zip(data, weights, strict=True))
            )
            for got, want in zip(values, control, strict=True):
                ev.check(
                    torch.equal(got.view(torch.int16), want.view(torch.int16)),
                    "Different BF16 output",
                )
            graphs[tag] = graph, values
            runs[tag] = {"output": lane_bench.digest(values), "ms": []}
        if paired:
            for _ in range(check.WARMUPS):
                for graph, _ in graphs.values():
                    graph.replay()
            torch.cuda.synchronize()
        timer = paired_elapsed if paired else lane_bench.elapsed
        for sequence in check.sequences(order):
            for tag in sequence:
                runs[tag]["ms"].append(timer(graphs[tag][0]))
        for tag, (_, values) in graphs.items():
            ev.check(
                runs[tag]["output"] == lane_bench.digest(values), "Graph replay drift"
            )
    row = {
        "input": lane_bench.digest(x for x, _, _ in data),
        "router": lane_bench.digest(ids for _, ids, _ in data),
        "control": lane_bench.digest(control),
        "schedule": list(spec),
        "runs": runs,
    }
    if order == check.TRIPLE or paired:
        row["order"] = [list(z) for z in check.sequences(order)]
    print(
        phase,
        *spec[1:],
        *check.times(
            row, order, replays=check.PAIRED_REPLAYS if paired else check.REPLAYS
        ),
        flush=True,
    )
    return row


def run_projection(api, binding, reader, name, earlier, *, paired=False):
    m, k = check.SHAPES[name]
    raw = [
        reader.tensor(
            f"model.language_model.layers.{idx}.mlp.experts.{name}",
            (256, m, k),
            torch.bfloat16,
        ).cuda()
        for idx in check.LAYERS
    ]
    print("loaded", name, flush=True)
    sources = [accuracy.checksum(w) for w in raw]
    packed = list(
        zip(
            *(variants(api, binding, w, earlier, paired=paired) for w in raw),
            strict=True,
        )
    )
    layouts = {}
    order = check.TRIPLE if earlier is not None else check.ORDER
    for tag, group in zip(order, packed, strict=True):
        layouts[tag] = {
            "bytes": sum(w.nbytes for w in group),
            "side": sum(w.literals.nbytes for w in group),
            "restored": lane_bench.digest(api.kernels.unpack(w) for w in group),
        }
    if paired:
        ev.check(
            all(not w.paired for w in packed[0]) and all(w.paired for w in packed[1]),
            "Unmatched paired layouts",
        )
        layouts["rust"]["pairs"] = [w.overflow_pairs for w in packed[1]]
    rows = [
        measure(api, binding, spec, raw, packed, 741 + i, paired=paired)
        for i, spec in enumerate(check.plan())
    ]
    return {"name": name, "source": sources, "layouts": layouts, "cases": rows}


@torch.inference_mode()
def run(a):
    r.setup()
    target = a.folder / "times.json"
    ev.check(not target.exists(), "Use a new expert timings directory")
    ev.check(check.REPLAYS == lane_bench.audit.REPEATS, "Repetition setting changed")
    doc = r.environment([retrieval_check.source(f) for f in sorted(check.SOURCES)])
    doc.update(
        build={ev.HERE.name: study.experiment.check_build(ev.HERE)},
        layers=list(check.LAYERS),
        rounds=check.ROUNDS,
        replays=check.REPLAYS,
    )
    api = kernels.get_local_kernel(ev.HERE / "build")
    binding = api.front.qualify(torch.device("cuda", torch.cuda.current_device()))
    ev.check(binding is not None, "GB10 qualification failed")
    earlier = None
    if a.previous is not None:
        doc["previous"] = study.experiment.check_build(a.previous)
        check.previous_build(doc)
        old = kernels.get_local_kernel(a.previous / "build")
        old_binding = old.front.qualify(
            torch.device("cuda", torch.cuda.current_device())
        )
        ev.check(
            old_binding is not None and old is not api,
            "Expected two distinct HF packages",
        )
        earlier = old, old_binding
    if a.paired_experts:
        doc.update(
            replays=check.PAIRED_REPLAYS, warmups=check.WARMUPS, paired_experts=True
        )
    reader = api.loader._Shards(a.root)
    doc["groups"] = [
        run_projection(api, binding, reader, name, earlier, paired=a.paired_experts)
        for name in check.SHAPES
    ]
    doc["verified"] = ev.fingerprint(doc)
    check.report(doc, ev.read(a.records / "reference.json"), True)
    r.save(target, doc)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument(
        "--paired-experts",
        action="store_true",
        help="Compare 64 and 128 weights per escape word using identical routes",
    )
    modes.add_argument(
        "--previous", type=Path, help="Also load the local cc2e587 lowbit package"
    )
    run(cli.parse_args())
