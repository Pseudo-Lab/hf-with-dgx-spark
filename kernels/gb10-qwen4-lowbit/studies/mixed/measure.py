"""Compare split and mixed W3/P4 projections on real Qwen4 weights and random activations."""

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

import torch
from cuda.bindings import driver as cu
from gb10_qwen4_lowbit import expert_store, front, microscale, mixed, parity, w3
from safetensors import safe_open


def unwrap(a):
    result, x = a
    assert result == cu.CUresult.CUDA_SUCCESS, result
    return x


def one(layer, side, w, raw, kit, binding, options, n, share, dev, rng):
    m, k = w.shape[1:]
    weights = microscale.tables(dev)[1]
    x = torch.randn((n if side == "up" else n * 8, k), device=dev, dtype=torch.bfloat16)
    x[:, 5::47] = -0.0
    stride = 8 * ((n + share - 1) // share)
    count = max(5, 128 // stride)
    table = torch.randperm(256, device=dev)
    runs = []
    gold = []
    slots = 8 * n
    src = x.repeat_interleave(8, 0) if side == "up" else x
    for z in range(count):
        idx = table[
            (
                torch.arange(n, device=dev)[:, None] // share * 8
                + torch.arange(8, device=dev)
                + z * stride
            )
            % 256
        ].contiguous()
        jobs = front._gather(binding, idx, tile=8) if n > 1 else None
        value = torch.cat(
            [
                torch.bmm(raw.index_select(0, ids), xs.unsqueeze(-1)).squeeze(-1)
                for ids, xs in zip(idx, src.split(8), strict=True)
            ]
        )
        checked = w.project(x, idx, mapped=jobs)
        assert (
            torch.equal(value.view(torch.int16), checked.view(torch.int16))
            and torch.isfinite(value).all()
        )
        runs.append(idx if n == 1 else jobs)
        gold.append(value)
    ref = torch.stack(gold).view(torch.int16)
    out = torch.empty_like(ref).view(torch.bfloat16)
    targets = list(out.unbind())
    variants = {}
    for key, (_, part, _, _) in options.items():
        if part:
            continue
        for warps in (1, 2, 4, 8):
            variants[key + "w" + str(warps)] = [(kit[key + "_" + side], warps)]
    for plane in ("h0111", "h1111"):
        for micro in ("h0211", "h0212", "h0214"):
            for a, b in ((2, 4), (4, 4), (4, 8), (8, 8)):
                variants[plane + micro + "w" + str(a) + str(b)] = [
                    (kit[plane + "_" + side], a),
                    (kit[micro + "_" + side], b),
                ]
    for warps in (1, 2, 4, 8):
        variants["base" + str(warps)] = [(binding[1]["mixed_" + side], warps)]
    variants["prod"] = [(binding[1]["mixed_" + side], 2 if side == "up" else 8)]
    data = {}
    v = w.three

    def call(key):
        for jobs, y in zip(runs, targets, strict=True):
            for fn, warps in variants[key]:
                front._launch(
                    fn,
                    m // (16 * warps),
                    32 * warps,
                    x,
                    v.low,
                    v.high,
                    v.scale,
                    v.column,
                    v.bias,
                    w.four.low,
                    weights,
                    w.lookup,
                    w.lookup,
                    jobs,
                    y,
                    rows=slots,
                    control=(v.shape[0] << 2) | int(n > 1),
                )

    for key in variants:
        out.fill_(float("nan"))
        call(key)
        if not torch.equal(ref, out.view(torch.int16)):
            raise RuntimeError(f"Mismatch {key} {layer} {side} {n} / {share}")
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin()
        call(key)
        graph.capture_end()
        out.fill_(float("nan"))
        graph.replay()
        if not torch.equal(ref, out.view(torch.int16)):
            raise RuntimeError("Replay mismatch " + key)
        data[key] = graph
    times = {k: [] for k in variants}
    order = list(variants)
    for _ in range(4):
        rng.shuffle(order)
        for names in (order, reversed(order)):
            stamps = []
            for key in names:
                a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                a.record()
                data[key].replay()
                b.record()
                stamps.append((a, b, key))
            torch.cuda.synchronize()
            for a, b, key in stamps:
                times[key].append(a.elapsed_time(b) * 1e3 / count)
    med = {key: statistics.median(v) for key, v in times.items()}
    best = min(med, key=med.get)
    tag = f"{layer}-{side}-{n}-{share}"
    print(
        tag,
        count,
        best,
        round(med["prod"], 2),
        round(med["prod"] / med[best], 4),
        flush=True,
    )
    return tag, {
        "med": med,
        "times": times,
        "count": count,
        "elements": ref.numel(),
        "digest": hashlib.sha256(ref.cpu().numpy()).hexdigest(),
    }


@torch.inference_mode()
def run(raw):
    torch.manual_seed(80494)
    rng = random.Random(80494)
    dev = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(stream):
        binding = (None, parity._functions(dev), front._launch)
        ptx = Path("probe.ptx").read_bytes()
        keys = Path("keys.json").read_bytes()
        if (
            hashlib.sha256(ptx).hexdigest()
            != "b03244618f79a2ba14f2966e339c2ef332a531bf7dfe253ed161020581cdb547"
            or hashlib.sha256(keys).hexdigest()
            != "af6d5541cd2ce087dfb2924ba0778cb79d1bd7c77f5a690dffe82c423add60cd"
        ):
            raise ValueError("Rebuild the W3/P4 probe with the pinned toolchain")
        module = unwrap(cu.cuModuleLoadData(ptx + b"\0"))
        options = json.loads(keys)
        kit = {
            tag + "_" + side: unwrap(
                cu.cuModuleGetFunction(module, (tag + "_" + side).encode())
            )
            for tag in options
            for side in ("up", "down")
        }
        results = {}
        assert not Path("study.json").exists()
        digests = {
            "expert4": "eb55c1aa7c6bfcc6428f2c3e15a1a67f2be18ce2d223263a0fa8f3f4ce54f26d",
            "expert35": "cfee854d71d5ec37fb9b5db71452053055dd322318c0d43d5f65ca9ea4da019e",
        }
        for profile, layers in (("expert4", (5, 22, 39)), ("expert35", (5, 22, 31))):
            checkpoint = raw / (profile + ".safetensors")
            with checkpoint.open("rb") as fd:
                if hashlib.file_digest(fd, "sha256").hexdigest() != digests[profile]:
                    raise ValueError("Unknown weights")
            with safe_open(checkpoint, framework="pt", device="cpu") as f:
                rows = expert_store.widths(expert_store.layout(f.metadata()))
                for layer, side in (
                    (layer, side) for layer in layers for side in ("up", "down")
                ):
                    m, k = (1024, 2048) if side == "up" else (2048, 512)
                    d = expert_store.empty(
                        (256, m, k), rows[2 * layer + int(side == "down")]
                    )
                    prefix = f"model.language_model.layers.{layer}.mlp.experts.{side}."
                    d.load_state_dict(
                        {
                            key: f.get_tensor(prefix + key).clone().cuda()
                            for key in d.state_dict()
                        },
                        strict=True,
                        assign=True,
                    )
                    w3.transform(d.three)
                    d.four.fragment_words = True
                    w = mixed.Expert(d.three, d.four, d.indices)
                    gold = w.restore()
                    for n, share in [
                        (1, 1),
                        (2, 1),
                        (2, 2),
                        (4, 1),
                        (4, 2),
                        (6, 1),
                        (8, 1),
                        (8, 4),
                        (8, 8),
                    ]:
                        key, record = one(
                            layer,
                            side,
                            w,
                            gold,
                            kit,
                            binding,
                            options,
                            n,
                            share,
                            dev,
                            rng,
                        )
                        results[profile + "-" + key] = record
                        Path("study.json").write_text(json.dumps(results))
                    del w, d, gold
        print("verified", len(results), len(kit), torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions in the probe")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    run(parser.parse_args().cache)
