"""Compare source and quantized projections with a shared eight-layer schedule."""

import argparse
from pathlib import Path

import kernels
import torch

import accuracy
import evidence as ev
import lane_check as audit
import record as r
import study
import summarize


def digest(values):
    return ev.fingerprint([accuracy.checksum(x) for x in values])


def execute(call, pairs):
    outputs = [call(x, w) for x, w in pairs]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [call(x, w) for x, w in pairs]
    graph.replay()
    torch.cuda.synchronize()
    return graph, outputs


def elapsed(graph):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(audit.REPEATS):
        graph.replay()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end)


def measure(api, binding, matrices, reference, name, width):
    m, k = audit.SHAPES[name]
    gen = torch.Generator(device="cuda").manual_seed(
        741 + width + 32 * list(audit.SHAPES).index(name)
    )
    xs = [
        torch.randn(width, 1, k, device="cuda", dtype=torch.bfloat16, generator=gen)
        for _ in matrices
    ]
    pairs = list(zip(xs, matrices, strict=True))
    expected = [
        torch.cat([torch.nn.functional.linear(row, w) for row in x.split(1)])
        for x, w in zip(xs, reference, strict=True)
    ]

    def single(x, w):
        if active is not None:
            return api.pairs._project(binding, x, w, active, grouped=False)
        return prior(x, w)

    def prior(x, w):
        fn = api.lanes.gemv
        if width <= 8:
            return fn(x, w)
        return torch.cat([fn(v, w) for v in x.chunk(2)])

    def candidate(x, w):
        return api.pairs.project(binding, x, w)

    bits = matrices[0].bits
    active = api.pairs.shape(bits, k, width)
    kernel = "prior"
    if active is not None:
        kernel = api.pairs._plan(bits, *matrices[0].shape, active)[0]
    ev.check(
        kernel == audit.impl(bits, k, width, grouped_rows=m), "Different width policy"
    )
    runs, graphs = {}, {}
    for tag, fn in zip(audit.GROUPED, (prior, single, candidate), strict=True):
        graph, actual = execute(fn, pairs)
        graphs[tag] = (graph, actual)
        for y, z in zip(actual, expected, strict=True):
            ev.check(
                y.shape == z.shape
                and y.dtype == z.dtype
                and torch.equal(y.view(torch.int16), z.view(torch.int16)),
                "Different BF16 bits",
            )
        runs[tag] = {"output": digest(actual), "ms": []}
    for i in range(audit.ROUNDS):
        for tag in audit.ORDERS[i % len(audit.ORDERS)]:
            runs[tag]["ms"].append(elapsed(graphs[tag][0]))
    for tag, (_, actual) in graphs.items():
        ev.check(digest(actual) == runs[tag]["output"], "Graph replay drifted")
    return {
        "width": width,
        "kernel": kernel,
        "input": digest(xs),
        "control": digest(expected),
        "runs": runs,
    }


def study_matrix(api, binding, reader, name, bits):
    m, k = audit.SHAPES[name]
    mats, restored, hashes = [], [], []
    for index in audit.LAYERS:
        key = f"model.language_model.layers.{index}.linear_attn.{name}.weight"
        raw = reader.tensor(key, (m, k), torch.bfloat16).cuda()
        hashes.append(accuracy.checksum(raw))
        values = raw.view(api.dense.tiled(m, k))
        if bits == 12:
            w = api.lossless.encode(values)
        elif bits == 8:
            w = api.dense.symmetric.pack(values)
        else:
            w = api.pack(values, 4, group=32)
        dense = w.reference().reshape(m, k)
        api.lanes.transform(w)
        ev.check(
            torch.equal(
                dense.view(torch.int16),
                api.lanes.restore(w).reshape(m, k).view(torch.int16),
            ),
            "Weight reorder changed values",
        )
        mats.append(w)
        restored.append(dense)
        del raw
    data = {
        "name": name,
        "bits": bits,
        "source": hashes,
        "restored": digest(restored),
        "bytes": sum(w.nbytes for w in mats),
        "cases": [
            measure(api, binding, mats, restored, name, width) for width in audit.WIDTHS
        ],
    }
    for row in audit.rows(data, grouped=True):
        print(*row, flush=True)
    return data


@torch.inference_mode()
def run(args):
    target = args.folder / "rows.json"
    if target.exists():
        raise FileExistsError(target)
    r.setup()
    proof = r.environment(
        [summarize.SOURCES.get(f, ev.HERE) / f for f in audit.SOURCES]
    )
    proof["build"] = study.experiment.check_build(ev.HERE)
    api = kernels.get_local_kernel(ev.HERE / "build")
    device = torch.device("cuda", torch.cuda.current_device())
    binding = api.front.qualify(device)
    ev.check(binding is not None, "Rust projection path did not qualify")
    proof.update(layers=list(audit.LAYERS), repeats=audit.REPEATS, rounds=audit.ROUNDS)
    proof["schedule"] = "channels"
    proof["groups"] = []
    for bits in audit.BITS:
        reader = api.loader._Shards(args.root)
        for name in audit.SHAPES:
            proof["groups"].append(study_matrix(api, binding, reader, name, bits))
    proof["verified"] = ev.fingerprint(proof)
    audit.report(proof, ev.read(args.records / "reference.json"), True)
    r.save(target, proof)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    run(p.parse_args())
