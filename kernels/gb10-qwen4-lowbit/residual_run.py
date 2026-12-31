"""Test a residual sign representation on the same experts as ring-pairs."""

import argparse
import importlib
from pathlib import Path

import kernels
import torch

import cyclic_check as cyclic
import evidence as ev
import record
import residual_check as check
import retrieval_check
import study
from cyclic_weights import digest


def compare(gold, actual):
    ev.check(
        actual.shape == gold.shape
        and actual.dtype == gold.dtype == torch.bfloat16
        and torch.equal(gold.view(torch.int16), actual.view(torch.int16)),
        "Changed reconstruction bits",
    )
    return digest(actual)


def operators(ops, alt, part, bits, protocol):
    def decoder(z, name):
        r, w, u = protocol.tiles[part, bits, name]
        return alt.restore(z, rows=r, width=w, warps=u)

    fns = {
        "base": lambda a: ops.unpack(a["base"]),
        "direct": lambda a: ops.unpack(a["direct"]),
    }
    for name, jit, rust in protocol.timed:
        fns[jit] = lambda a, n=name: decoder(a[n], n)
        fns[rust] = lambda a, n=name: a[n].restore()
    return fns


def measure(x, p, bits, modules, part, protocol):
    api, ref, ops, alt, parity = modules
    base = api.trellis.pack(
        x, bits, 128, p, signed_scales=True, cyclic=True, closed_search=True
    )
    direct = (
        api.trellis.pack(x, 3, 64, p, signed_scales=True, cyclic=True)
        if bits == 2
        else api.pack(x, 4, group=128, prior=p)
    )
    values = {"base": base, "direct": direct}
    for key, modes, fmt, adjust in protocol.candidates:
        if fmt in parity.SCHEMES:
            values[key] = parity.encode(
                x, base, p, scheme=fmt, modes=modes, adjust=adjust
            )
        else:
            values[key] = ref.refine(
                x, base, p, modes=modes, trim=fmt == "trim", adjust=adjust
            )
    raw = x.float()

    def weighted(y):
        return (y * p[:, None]).view(-1, 128).square().sum(-1)

    def total(y):
        return float(y.sum(dtype=torch.float64))

    items = {}
    costs = {}
    for name, weight in values.items():
        expected = weight.reference()
        delta = raw - expected.float()
        errors = weighted(delta)
        costs[name] = errors
        obj = {
            "bytes": weight.nbytes,
            "decoded": digest(expected),
            "sse": total(delta.square()),
            "weighted_sse": total(errors),
        }
        if name not in ("base", "direct"):
            mode, gain = weight.components()
            ev.check(
                torch.equal(gain.flatten() > 0, errors < costs["base"]),
                "Wrong commit mask",
            )
            obj.update(
                mode_counts=torch.bincount(mode.flatten(), minlength=16).tolist(),
                disabled=int((gain == 0).sum()),
                code=digest(weight.code),
                tag=digest(weight.tag),
                rust=compare(expected, weight.restore()),
            )
        items[name] = obj

    comparisons = {}
    for a, b in protocol.pairs:
        x0, y0 = costs[a], costs[b]
        counts = [int((y0 < x0).sum()), int((y0 == x0).sum()), int((y0 > x0).sum())]
        if a != "direct":
            ev.check(counts[2] == 0, "Increased rounded panel cost")
        comparisons[f"{a}-{b}"] = counts
    kept = {k: values[k] for k in protocol.paths.values()}
    live = {}
    for key, fn in operators(ops, alt, part, bits, protocol).items():
        gold = kept[protocol.paths[key]].reference()
        live[key] = compare(gold, fn(kept))

    row = {
        "values": x.numel(),
        "input_sha256": digest(x),
        "prior": digest(p),
        "stable_sha256": [digest(t) for t in (base.scale, base.column, base.bias)],
        "energy": total(raw.square()),
        "weighted_energy": total(weighted(raw)),
        "methods": items,
        "panels": comparisons,
        "eager": live,
    }
    return row, kept


def timing(samples, fns, capturing, protocol):
    """Distinct outputs kept alive, one stream, no host transfers inside events."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = {}
    outputs = {}
    with torch.cuda.stream(stream):
        for f in fns.values():
            f(samples[0])
        stream.synchronize()
    for key, f in fns.items():
        graph = torch.cuda.CUDAGraph()
        mark = capturing.set(True)
        try:
            with torch.cuda.graph(graph, stream=stream):
                values = [f(t) for t in samples]
        finally:
            capturing.reset(mark)
        graph.replay()
        graphs[key] = graph
        outputs[key] = values
    torch.cuda.synchronize()
    # Poison the captured addresses outside timing and replay each graph
    # before checking that the returned tensors refer to live allocations.
    for key, g in graphs.items():
        for t in outputs[key]:
            t.fill_(float("nan"))
        g.replay()
    torch.cuda.synchronize()
    first = {key: [digest(z) for z in items] for key, items in outputs.items()}
    for g in graphs.values():
        g.replay()
    torch.cuda.synchronize()
    events = []
    for key in protocol.order:
        start, stop = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        graphs[key].replay()
        stop.record()
        events.append((key, start, stop))
    torch.cuda.synchronize()
    # Store microseconds per decoded expert over the fixed 40-matrix stream.
    times = [
        [key, start.elapsed_time(stop) * 1000 / len(samples)]
        for key, start, stop in events
    ]
    last = {key: [digest(z) for z in items] for key, items in outputs.items()}
    ev.check(last == first, "Changed replayed output")
    return {"us": times, "initial": first, "final": last}


@torch.inference_mode()
def run(args):
    record.setup()
    protocol = check.PARITY if args.parity else check.SIGNS
    dest = args.out / "sample.json"
    ev.check(not dest.exists(), "Choose an empty output directory")
    data = record.environment(
        [retrieval_check.source(n) for n in sorted(protocol.sources)]
    )
    data.update(
        build={ev.HERE.name: study.experiment.check_build(ev.HERE)}, rows=[], streams=[]
    )
    api = kernels.get_local_kernel(ev.HERE / "build")

    def mod(name):
        return importlib.import_module(api.__name__ + "." + name)

    moment = mod("moments")
    reader = api.loader._Shards(args.root)
    modules = (api, mod("refine"), mod("kernels"), mod("refine_matrix"), mod("parity"))
    samples = {(name, bits): [] for name, _, _ in cyclic.PARTS for bits in (2, 3)}
    for i in range(40):
        expert = cyclic.index(i)
        prefix = api.loader.PREFIX + str(i) + "."
        gain = reader.tensor(
            prefix + "mlp_hyper_connection.hc_norm.weight", (8192,), torch.bfloat16
        )
        p = moment.incoming(gain.cuda())[expert : expert + 1]
        for key, m, k in cyclic.PARTS:
            t = reader.tensor(
                prefix + "mlp.experts." + key + "_proj", (256, m, k), torch.bfloat16
            )
            x = t[expert : expert + 1].clone().cuda()
            del t
            for bits in (2, 3):
                row, weights = measure(x, p, bits, modules, key, protocol)
                data["rows"].append(
                    dict(row, layer=i, expert=expert, part=key, bits=bits)
                )
                samples[key, bits].append(weights)
            if key == "gate_up":
                p = moment.hidden(x, p)
        print("layer", i, expert, flush=True)
    for (part, bits), collection in samples.items():
        fns = operators(modules[2], modules[3], part, bits, protocol)
        table = protocol.layout(part, bits)
        trial = timing(collection, fns, api.checks._CAPTURING, protocol)
        data["streams"].append(dict(part=part, bits=bits, tiles=table, **trial))
        print("timed", part, bits, flush=True)
    data["verified"] = ev.fingerprint(data)
    check.tables(
        data,
        args.records,
        args.prior,
        git=True,
        protocol=protocol,
        control=args.control,
    )
    record.save(dest, data)
    print("verified", data["verified"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--prior", type=Path, default=check.PRIOR)
    cli.add_argument("--control", type=Path, default=check.OUT)
    cli.add_argument("--parity", action="store_true")
    run(cli.parse_args())
