"""Development set for cold, exact signed byte reads at widths one to eight."""

import hashlib
import importlib
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

import torch
from cuda.bindings import driver as cu

import byte_scan as scan
import dash_run as dash
import evidence as ev
import record as r
import search_check
import signed_probe as old
import study


def unwrap(result):
    code, ref = result
    if code != cu.CUresult.CUDA_SUCCESS:
        raise ValueError(f"Cannot load {code}")
    return ref


def cold(s, binding, tables, text, modules, k, nlist, device):
    weights = []
    controls = []
    rng = torch.Generator(device=device).manual_seed(1554 + k)
    for layer in text.layers:
        linear = layer.layer_type == "linear_attention"
        if k == 2048 and not linear:
            continue
        op = layer.linear_attn if linear else layer.self_attn
        if k == 2048:
            row = (op.in_proj_qkv.packed, op.in_proj_z.packed)
        else:
            row = ((op.out_proj if linear else op.o_proj).packed,)
        x = torch.randn(16, 1, k, dtype=torch.bfloat16, device=device, generator=rng)
        gold = []
        for w in row:
            dense = w.reference().view(-1, k)
            gold.append(
                torch.cat([torch.nn.functional.linear(t, dense) for t in x.split(1)])
            )
            del dense
        controls.append(tuple(gold))
        weights.append((x, row))
    stream = torch.cuda.Stream(device=device)
    m = 12288 if k == 2048 else 2048
    for n in nlist:
        arms = {"lane": None, "signed": None}
        for name, (fn, width, raw, pack) in modules[k].items():
            if width != n and not (n > 1 and width == n + n % 2 and pack > 1):
                continue
            for warps in (1, 2, 4, 8):
                arms[name + "_" + str(warps)] = fn, width, raw, pack, warps
        expected = [tuple(z[:n] for z in row) for row in controls]

        def step(arm, n=n, arms=arms):
            results = []
            for v, row in weights:
                x = v[:n]
                if arm == "lane" or (arm == "signed" and not s.supports(x)):
                    results.append(tuple(s.pairs.project(binding, x, w) for w in row))
                elif arm == "signed":
                    results.append(s.project(binding, x, *[tables[w] for w in row]))
                else:
                    fn, width, raw, pack, warps = arms[arm]
                    packed = (
                        x if pack == 1 else s.pairs._pack_words(x, n, k, width, pack)
                    )
                    a = [w if raw else tables[w] for w in row]
                    out = x.new_empty(width * m)
                    binding[2](
                        fn,
                        m // (2 * warps),
                        32 * warps,
                        packed,
                        a[0].low,
                        a[0].scale,
                        a[-1].low,
                        a[-1].scale,
                        out,
                    )
                    if k == 2048:
                        value = (
                            out[: width * 8192].view(width, 1, 8192)[:n],
                            out[width * 8192 :].view(width, 1, 4096)[:n],
                        )
                    else:
                        value = out.view(width, 1, m)[:n]
                    results.append(value)
            return results

        graphs = {}
        for arm in arms:
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                sample = step(arm)
            torch.cuda.current_stream().wait_stream(stream)
            try:
                old.identical(sample, expected)
            except ValueError:
                print("wrong direct", k, n, arm, flush=True)
                raise
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                saved = step(arm)
            for pair in saved:
                for t in old.parts(pair):
                    t.fill_(float("nan"))
            graph.replay()
            old.identical(saved, expected)
            graphs[arm] = graph, saved
        torch.cuda.synchronize()
        order = scan.order(k, n)
        events = []
        for arm in order:
            start, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            start.record()
            graphs[arm][0].replay()
            end.record()
            events.append((arm, start, end))
        torch.cuda.synchronize()
        for _, saved in graphs.values():
            old.identical(saved, expected)
        times = defaultdict(list)
        for arm, start, end in events:
            times[arm].append(start.elapsed_time(end) * 1000 / len(weights))
        t = {a: median(values) for a, values in times.items()}
        candidates = [q for q in t if "raw" in q]
        full = [q for q in t if "vec" in q]

        def fastest(names, timings=t):
            return min(names, key=lambda label: (timings[label], label))

        print(
            k,
            n,
            round(t["lane"], 2),
            round(t["signed"], 2),
            fastest(candidates),
            round(t[fastest(candidates)], 2),
            fastest(full),
            round(t[fastest(full)], 2),
            flush=True,
        )
        yield {
            "k": k,
            "n": n,
            "layers": len(expected),
            "sha": [r.checksum(t) for pair in expected for t in pair],
            "us": dict(times),
            "order": ev.fingerprint(order),
        }
        del graphs, saved, graph


@torch.inference_mode()
def main(root, priv, out, folder):
    r.setup()
    api, _, _, _ = dash.modules()
    device = torch.device("cuda:0")
    binding = api.front.qualify(device)
    s = importlib.import_module(api.__name__ + ".signed")
    weights = priv / "ring-mid.safetensors"
    study.equal(
        study.file_hash(weights),
        ev.read(out / "packed-tiles/ring-mid.json")["cache"],
        "W3",
    )
    image = (folder / "byte.cubin").read_bytes()
    ev.check(
        hashlib.sha256(image).hexdigest() == scan.BINARY,
        "Unexpected development binary",
    )
    module = unwrap(cu.cuModuleLoadData(image))
    entries = defaultdict(dict)
    for name, k, d, raw, pack in scan.variants():
        fn = unwrap(cu.cuModuleGetFunction(module, name.encode()))
        entries[k][name] = (fn, d, raw, pack)
    model = api.load_cache(root, weights)
    api.prepare_(model, rust_w3=True)
    text = model.model.language_model
    tables = s.Tables(text)
    result = {
        "cubin": hashlib.sha256(image).hexdigest(),
        "build": {p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        "driver": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cache": ev.read(out / "packed-tiles/ring-mid.json")["cache"],
        "rows": [],
    }
    for k in (2048, 4096):
        for row in cold(s, binding, tables, text, entries, k, range(1, 9), device):
            result["rows"].append(row)
            r.save(folder / "pilot.pending", result)
    result["verified"] = ev.fingerprint(result)
    r.save(folder / "pilot.json", result)
    print("checked", len(result["rows"]), flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
