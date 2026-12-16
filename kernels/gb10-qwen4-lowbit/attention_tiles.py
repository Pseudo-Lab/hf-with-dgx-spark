"""Time the independent and joint Rust projections on real attention layers."""

import argparse
import importlib
from pathlib import Path

import kernels
import torch

import accuracy
import attention_tiles_check as check
import evidence as ev
import lane_bench as lane
import lane_check as grid
import record as r
import retrieval_check
import study


def flatten(rows):
    return [x for row in rows for x in row]


def sustained(graph):
    a = torch.cuda.Event(enable_timing=True)
    b = torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(check.REPLAYS):
        graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)


def measure(api, mod, binding, name, raw, layouts, d, *, steady, vectors=False):
    seed = 741 + d + 32 * check.SEEDS[name]
    rng = torch.Generator(device="cuda").manual_seed(seed)
    xs = [
        torch.randn(
            d,
            1,
            weights[0].shape[-1],
            device="cuda",
            dtype=torch.bfloat16,
            generator=rng,
        )
        for weights in raw
    ]
    expected = flatten(
        [
            tuple(
                torch.cat([torch.nn.functional.linear(v, w) for v in x.split(1)])
                for w in weights
            )
            for x, weights in zip(xs, raw, strict=True)
        ]
    )
    gold = lane.digest(expected)

    def separate(x, matrices):
        return tuple(api.pairs.project(binding, x, w) for w in matrices)

    def joint(x, matrices):
        return mod.joint(x, *matrices)

    runs = {}
    graphs = {}
    for tag in check.methods(name, vectors=vectors):
        fn = joint if name == "qkv_z" and (vectors or tag == "candidate") else separate
        pack = layouts["prior" if tag == "prior" else "candidate"]
        graph, outputs = lane.execute(fn, list(zip(xs, pack, strict=True)))
        values = flatten(outputs)
        for control, value in zip(expected, values, strict=True):
            ev.check(
                control.dtype == value.dtype
                and torch.equal(control.view(torch.int16), value.view(torch.int16)),
                "Different BF16 attention projection",
            )
        graphs[tag] = graph, values
        runs[tag] = {"ms": []}
    if steady:
        # Every implementation sees exactly the same number of warm replays.
        for _ in range(check.WARMUPS):
            for graph, _ in graphs.values():
                graph.replay()
        torch.cuda.synchronize()
    timer = sustained if steady else lane.elapsed
    for order in check.schedule(name, vectors=vectors):
        for tag in order:
            runs[tag]["ms"].append(timer(graphs[tag][0]))
    for tag, (_, outputs) in graphs.items():
        runs[tag]["output"] = lane.digest(outputs)
        ev.check(runs[tag]["output"] == gold, "Projection replay drifted")
    return {"positions": d, "input": lane.digest(xs), "control": gold, "runs": runs}


def group(api, mod, binding, reader, name, *, steady, vectors=False):
    matrices = check.GROUPS[name]
    layers, kind = check.layers(name, vectors=vectors)
    raw = []
    layouts = {"prior": [], "candidate": []}
    source = {key: [] for key in matrices}
    for i in layers:
        inputs = []
        stored = {key: [] for key in layouts}
        for key in matrices:
            dims = check.SHAPES[key]
            path = f"model.language_model.layers.{i}.{kind}.{key}.weight"
            w = reader.tensor(path, dims, torch.bfloat16).cuda()
            inputs.append(w)
            source[key].append(accuracy.checksum(w))
            view = w.view(api.dense.tiled(*dims))
            if vectors:
                cls = mod.QKV if key == "in_proj_qkv" else mod.Projection
                prior = cls(view, binding)
                candidate = cls(view, binding, vectorized=True)
                ev.check(
                    not prior.tiles.vectorized and candidate.tiles.vectorized,
                    "Wrong attention layout",
                )
            elif key == "in_proj_qkv":
                prior = candidate = mod.QKV(view, binding)
            else:
                prior = api.lossless.encode(view)
                api.lanes.transform(prior)
                # Preserve the original paired comparison.
                candidate = mod.Projection(view, binding, share_input=False)
            stored["prior"].append(prior)
            stored["candidate"].append(candidate)
        raw.append(inputs)
        for tag, weights in stored.items():
            layouts[tag].append(weights)
    storage = {}
    for tag, rows in layouts.items():
        storage[tag] = {}
        for key, weights in zip(matrices, zip(*rows, strict=True), strict=True):
            values = [api.kernels.unpack(w).view(check.SHAPES[key]) for w in weights]
            storage[tag][key] = {
                "bits": weights[0].bits,
                "restored": lane.digest(values),
                "side": sum(getattr(w, "tiles", w).literals.nbytes for w in weights),
                "bytes": sum(w.nbytes for w in weights),
            }
    return {
        "layers": list(layers),
        "source": source,
        "storage": storage,
        "order": check.schedule(name, vectors=vectors),
        "cases": [
            measure(
                api, mod, binding, name, raw, layouts, d, steady=steady, vectors=vectors
            )
            for d in grid.WIDTHS
        ],
    }


@torch.inference_mode()
def run(args):
    path = args.folder / "tiles.json"
    ev.check(not path.exists(), "Use a new measurement folder")
    r.setup()
    data = r.environment([retrieval_check.source(f) for f in sorted(check.SOURCES)])
    data["build"] = {ev.HERE.name: study.experiment.check_build(ev.HERE)}
    api = kernels.get_local_kernel(ev.HERE / "build")
    mod = importlib.import_module(api.__name__ + ".qkv")
    binding = mod.qualify(torch.device("cuda:0"), projections=True)
    if args.vectors:
        binding = mod.qualify(torch.device("cuda:0"), projections=True, vectorized=True)
    reader = api.loader._Shards(args.root)
    data.update(
        warps=[[d, mod.INPUT_WARPS[d], mod.OUTPUT_WARPS[d]] for d in mod.WARPS],
        rounds=grid.ROUNDS,
        repeats=grid.REPEATS,
        groups={},
    )
    original = None
    if args.vectors:
        data.update(
            vector_warps=[
                [d, mod.VECTOR_INPUT[d], mod.VECTOR_OUTPUT[d]] for d in mod.WARPS
            ],
            shared_warps=mod.SHARED_WARPS,
            warmups=check.WARMUPS,
            repeats=check.REPLAYS,
        )
    if args.steady is not None:
        original = ev.read(args.steady / "tiles.json")
        data.update(
            earlier=original["verified"], warmups=check.WARMUPS, repeats=check.REPLAYS
        )
    for name in check.GROUPS:
        print(name, flush=True)
        data["groups"][name] = group(
            api,
            mod,
            binding,
            reader,
            name,
            steady=original is not None or args.vectors,
            vectors=args.vectors,
        )
    data["verified"] = ev.fingerprint(data)
    print(
        check.report(
            data,
            ev.read(args.records / "reference.json"),
            git=True,
            earlier=original,
            vectors=args.vectors,
        )
    )
    r.save(path, data)


def arguments(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument(
        "--vectors",
        action="store_true",
        help="Compare both vector layouts on layers excluded from the vector search",
    )
    mode.add_argument(
        "--steady",
        type=Path,
        metavar="FIRST",
        help="Compare a sustained run with the original tiles.json under FIRST",
    )
    return cli.parse_args(argv)


if __name__ == "__main__":
    run(arguments())
