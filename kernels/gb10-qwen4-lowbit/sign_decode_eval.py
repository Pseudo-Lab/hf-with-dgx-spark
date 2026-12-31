"""Replay one full ring of real Qwen4 experts per graph on the GB10."""

import argparse
import gc
import hashlib
import subprocess
from importlib import import_module
from pathlib import Path

import evidence as ev
import nested_run
import record
import sign_decode_check as check
import study
import torch
from cuda.bindings import driver as cu

import kernels


def digest(tensor):
    data = tensor.contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(data).hexdigest()


def cache_size():
    ok, device = cu.cuDeviceGet(torch.cuda.current_device())
    ev.check(ok == cu.CUresult.CUDA_SUCCESS, "Missing CUDA device")
    ok, n = cu.cuDeviceGetAttribute(
        cu.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, device
    )
    ev.check(ok == cu.CUresult.CUDA_SUCCESS, "Missing L2 size")
    return n


def packed(api, tables, cpu, levels, side, x, labels):
    encoder = tables.Encoder(levels, walsh=True, sign128=True)
    raw = encoder.encode(cpu.to("cuda", copy=True))
    op = encoder.pack(raw)
    # Decode the original canonical words with PyTorch's independent
    # unpacker. Compare all experts, outside capture and before timing.
    up = side == "gate_up"
    xs = x.chunk(check.GROUPS)
    routes = labels.split(1)
    gold = []
    for row, ids in zip(xs, routes, strict=True):
        dec = tables.reference(
            raw.index_select(0, ids[0]), levels, walsh=True, sign128=True
        )
        inp = row.expand(8, -1) if up else row
        gold.append(torch.bmm(dec, inp.unsqueeze(-1)).squeeze(-1))
        del dec
    reference = digest(torch.stack(gold))
    info = {
        "canonical": digest(raw),
        "words": digest(op.low),
        "reference": reference,
        "reference_values": sum(t.numel() for t in gold),
        "weights_bytes": op.low.nbytes,
        "groups": check.GROUPS,
        "table_bytes": op.table.nbytes,
        "results": {},
    }
    del raw, encoder, gold

    def call(policy):
        with tables.single_route_tables(policy == "token"):
            return [
                op.project(row, ids, stream=policy == "stream")
                for row, ids in zip(xs, routes, strict=True)
            ]

    def verify(outputs):
        got = digest(torch.stack(outputs))
        ev.check(got == reference, "Changed BF16 projection")
        return got

    graphs = {}
    stored = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for policy in check.POLICIES:
            verified = [verify(call(policy))]
            graph = torch.cuda.CUDAGraph()
            with api.front.observe(graph_only=True) as calls:
                graph.capture_begin()
                mark = api.checks._CAPTURING.set(True)
                try:
                    outputs = call(policy)
                finally:
                    api.checks._CAPTURING.reset(mark)
                    graph.capture_end()
            key = check.symbol(encoder_bits(levels), side, policy)
            ev.check(calls == [key] * check.GROUPS, "Expected direct token projections")
            for t in outputs:
                t.fill_(float("nan"))
            graph.replay()
            verified.append(verify(outputs))
            info["results"][policy] = {
                "entry": key,
                "calls": len(calls),
                "checks": verified,
                "ns": [],
            }
            graphs[policy] = graph
            stored[policy] = outputs
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        for event in events:
            event.record()
        for _ in range(3):
            for graph in graphs.values():
                graph.replay()
        stream.synchronize()
        for order in check.ORDERS:
            events[0].record()
            for i, name in enumerate(order, 1):
                graphs[name].replay()
                events[i].record()
            events[-1].synchronize()
            for i, name in enumerate(order):
                ns = round(events[i].elapsed_time(events[i + 1]) * 1e6)
                info["results"][name]["ns"].append(ns)
        for name, outputs in stored.items():
            info["results"][name]["checks"].append(verify(outputs))
    stream.synchronize()
    return info


def encoder_bits(levels):
    return levels.size(1).bit_length() - 1


@torch.inference_mode()
def run(a):
    torch.set_num_threads(4)
    fit, weights = check.inputs(a.inputs, True)
    target = a.inputs / "sign-decode/run.json"
    pending = target.with_suffix(".pending")
    ev.check(
        not target.exists() and not pending.exists(), "Choose a new result directory"
    )
    root = a.package.resolve()
    meta = study.experiment.check_build(root)
    ev.check(
        meta["kernel"]["commit"] == check.KERNEL and meta["kernel"]["dirty"] is False,
        "Unexpected kernel build",
    )
    ptx = hashlib.sha256(
        (root / "build/torch-cuda/device.ptx").read_bytes()
    ).hexdigest()
    ev.check(ptx == check.PTX, "Wrong device image")
    api = kernels.get_local_kernel(root / "build")
    tables = import_module(api.__name__ + ".lane_tables")
    torch.empty(1, device="cuda")
    device = torch.cuda.get_device_name()
    sm = list(torch.cuda.get_device_capability())
    ev.check(device == "NVIDIA GB10" and sm == [12, 1], "Requires GB10")
    driver = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ev.ROOT, text=True
    ).strip()
    sources = {
        name: hashlib.sha256((ev.HERE / name).read_bytes()).hexdigest()
        for name in check.SOURCES
    }
    shards = ev.read(a.root / "model.safetensors.index.json")["weight_map"]
    info = {
        "revision": ev.REVISION,
        "driver": driver,
        "kernel": check.KERNEL,
        "ptx": ptx,
        "fit": fit["verified"],
        "seed": check.SEED,
        "device": device,
        "sm": sm,
        "l2_bytes": cache_size(),
        "sources": sources,
        "order": [list(q) for q in check.ORDERS],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "rows": [],
    }
    generator = torch.Generator(device="cuda").manual_seed(check.SEED)
    for i, layer in enumerate(check.LAYERS):
        for side, (m, k) in check.grid.GEOMETRY.items():
            cpu, source = nested_run.read(a.root, shards, layer, side + "_proj", m, k)
            ev.check(source == weights[layer, side + "_proj"], "Wrong decoder weights")
            labels = torch.randperm(256, device="cuda", generator=generator).view(-1, 8)
            x = torch.randn(
                (32 if k == 2048 else 256, k),
                device="cuda",
                generator=generator,
                dtype=torch.bfloat16,
            )
            for bits in (3, 2) if i % 2 else (2, 3):
                trials = fit["sets"][str(bits)]
                book = trials["trials"][trials["winner"]]["levels"]
                levels = (
                    torch.tensor(book, dtype=torch.int32, device="cuda")
                    .short()
                    .view(torch.bfloat16)
                )
                data = packed(api, tables, cpu, levels, side, x, labels)
                data.update(
                    layer=layer,
                    side=side,
                    bits=bits,
                    input=source,
                    routing=digest(labels),
                    activations=digest(x),
                )
                info["rows"].append(data)
                print(
                    layer,
                    side,
                    bits,
                    check.case(data, (layer, side, bits), weights),
                    flush=True,
                )
            del cpu
            gc.collect()
            torch.cuda.empty_cache()
    info["verified"] = ev.fingerprint(info)
    record.save(pending, info)
    check.summary(ev.read(pending), fit, weights, git=True)
    pending.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "package", "inputs"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
