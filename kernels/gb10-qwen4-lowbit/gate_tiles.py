"""Measure Rust shared gate, router, key, value and attention index projections."""

import argparse
import importlib
from pathlib import Path
from types import SimpleNamespace as Box

import kernels
import torch
import torch.nn.functional as F

import evidence as ev
import expert_tiles_check as timing
import gate_check as audit
import lane_bench as lanes
import record as r
import retrieval_check
import study


def load(reader, layer, kind):
    prefix = f"model.language_model.layers.{layer}."

    def weight(name, rows):
        return reader.tensor(
            prefix + name + ".weight", (rows, 2048), torch.bfloat16
        ).cuda()

    if kind == "shared":
        return (
            weight("mlp.shared_expert.gate_proj", 512),
            weight("mlp.shared_expert.up_proj", 512),
            weight("mlp.gate", 256),
        )
    return (
        weight("self_attn.k_proj", 512),
        weight("self_attn.v_proj", 512),
        weight("self_attn.indexer.index_qk_proj", 640),
    )


def module(kind, values):
    a, b, c = (Box(weight=t) for t in values)
    if kind == "shared":
        return Box(shared_expert=Box(gate_proj=a, up_proj=b), gate=c)
    return Box(k_proj=a, v_proj=b, indexer=Box(index_qk_proj=c))


def results(pairs):
    return lanes.digest(value for pair in pairs for value in pair)


def route_digest(rows, moe=None):
    values = []
    for _, logits in rows:
        probs = logits.float().softmax(-1)
        if moe is None:
            vals, ids = probs.topk(8, dim=-1)
            scores = (vals / vals.sum(-1, keepdim=True)).bfloat16()
        else:
            scores, ids = moe.route.select(probs)
        values.extend((ids, scores))
    return lanes.digest(values)


def steady_ms(graph):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(audit.STEADY_REPLAYS):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)


def measure(moe, layers, items, kind, table, d, *, steady):
    shared = kind == "shared"
    ranked = kind == "ranked"

    def reference(x, row):
        def mv(w):
            return torch.cat([F.linear(q, w) for q in x.split(1)])

        a, b, c = map(mv, row[0])
        if shared:
            return F.silu(a) * b, c
        return torch.cat((a, b), dim=-1), c[:, 0 if ranked else 512 :].contiguous()

    def prior(x, row):
        op = row[1]
        if shared:
            return moe.front(x, op.shared_expert, op.gate, table)
        return moe.projections(op, x, ranked)

    def rust(x, row):
        return row[2].project(x, table if shared else None)

    gen = torch.Generator(device="cuda").manual_seed(741 + d)
    xs = [
        torch.randn(d, 1, 2048, dtype=torch.bfloat16, device="cuda", generator=gen)
        for _ in layers
    ]
    entries = list(zip([x.view(d, 2048) for x in xs], items, strict=True))
    gold = [reference(x, w) for x, w in entries]
    target = results(gold)
    votes = route_digest(gold) if shared else None
    graphs = {
        "prior": lanes.execute(prior, entries),
        "rust": lanes.execute(rust, entries),
    }
    intervals = {k: [] for k in graphs}
    for _, outputs in graphs.values():
        ev.check(results(outputs) == target, "Different BF16 prior or Rust output")
        if shared:
            ev.check(
                route_digest(outputs, moe) == votes, "Expert order or weights changed"
            )
    if steady:
        # Warm both paths symmetrically after all setup and correctness checks.
        for _ in range(audit.WARM_PAIRS):
            for graph, _ in graphs.values():
                graph.replay()
        torch.cuda.synchronize()
    timer = steady_ms if steady else lanes.elapsed
    for order in timing.sequences(timing.ORDER):
        for k in order:
            intervals[k].append(timer(graphs[k][0]))
    return {
        "width": d,
        "input": lanes.digest(xs),
        "control": target,
        "routing": votes,
        "runs": {
            key: {
                "ms": intervals[key],
                "output": results(values),
                "routing": route_digest(values, moe) if shared else None,
            }
            for key, (_, values) in graphs.items()
        },
    }


@torch.inference_mode()
def run(args):
    path = args.folder / "gates.json"
    ev.check(not path.exists(), "Use an empty result folder")
    r.setup()
    data = r.environment([retrieval_check.source(k) for k in sorted(audit.SOURCES)])
    data["build"] = {ev.HERE.name: study.experiment.check_build(ev.HERE)}
    api = kernels.get_local_kernel(ev.HERE / "build")
    mod = importlib.import_module(api.__name__ + ".gate_kv")
    moe = importlib.import_module(api.__name__ + ".moe")
    binding = mod.qualify(torch.device("cuda:0"))
    table = F.silu(torch.arange(65536, device="cuda").short().view(torch.bfloat16))
    data.update(rounds=timing.ROUNDS, replays=timing.REPLAYS, groups=[])
    earlier = None
    if args.steady is not None:
        earlier = ev.read(args.steady / "gates.json")
        data.update(
            replays=audit.STEADY_REPLAYS,
            warm_pairs=audit.WARM_PAIRS,
            earlier=earlier["verified"],
        )
    for kind, (layers, tail) in audit.SHAPES.items():
        reader = api.loader._Shards(args.root)
        items = []
        inputs = []
        for layer in layers:
            values = load(reader, layer, kind)
            op = module(kind, values)
            original = torch.cat([values[0], values[1], values[2][-tail:]])
            weights = mod.matrix(
                op, ranked=None if kind == "shared" else kind == "ranked"
            )
            packed = mod.Rows(weights, binding)
            inputs.append(original)
            items.append((values, op, packed))
        record = {
            "kind": kind,
            "layers": list(layers),
            "columns": 1024 + tail,
            "source": lanes.digest(inputs),
            "restored": lanes.digest(w.matrix() for _, _, w in items),
            "bytes": sum(w.nbytes for _, _, w in items),
            "side": sum(w.literals.nbytes for _, _, w in items),
            "cases": [
                measure(moe, layers, items, kind, table, d, steady=earlier is not None)
                for d in timing.lanes.WIDTHS
            ],
        }
        print(kind, record["bytes"], flush=True)
        data["groups"].append(record)
    data["verified"] = ev.fingerprint(data)
    print(
        audit.report(
            data, ev.read(args.records / "reference.json"), git=True, earlier=earlier
        )
    )
    r.save(path, data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument(
        "--steady",
        type=Path,
        metavar="FIRST",
        help="Warm both paths and compare with gates.json in FIRST",
    )
    run(cli.parse_args())
