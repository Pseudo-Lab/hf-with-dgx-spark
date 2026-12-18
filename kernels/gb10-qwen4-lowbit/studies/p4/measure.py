"""Compare P4 projection variants on real Qwen4 weights and random activations."""

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

import torch
from cuda.bindings import driver as cu
from gb10_qwen4_lowbit import front, microscale, parity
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
        checked = microscale.project(x, w, idx, jobs)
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
    for option in options:
        for warps in (1, 2, 4, 8):
            variants[option + "w" + str(warps)] = (kit[option + "_" + side], warps)
    variants["prod"] = (binding[1]["p4_" + side], 4 if side == "up" else 8)
    data = {}

    def call(key):
        fn, warps = variants[key]
        for jobs, y in zip(runs, targets, strict=True):
            front._launch(
                fn,
                m // (16 * warps),
                32 * warps,
                x,
                w.low,
                weights,
                jobs,
                y,
                rows=slots,
                control=512 + int(n > 1),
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
    torch.manual_seed(74463)
    rng = random.Random(74463)
    dev = torch.device("cuda", torch.cuda.current_device())
    stream = torch.cuda.Stream(device=dev)
    with torch.cuda.stream(stream):
        binding = (None, parity._functions(dev), front._launch)
        ptx = Path("probe.ptx").read_bytes()
        keys = Path("keys.json").read_bytes()
        if (
            hashlib.sha256(ptx).hexdigest()
            != "5183d98a3ab6ac7144a96d201444fe3dc82a8cabb8830d98dcf6b6e875f5a7ff"
            or hashlib.sha256(keys).hexdigest()
            != "9944d499f5989f26e476f9e89f8c66bae2c09f2efb051e9db59dbf2392f2a691"
        ):
            raise ValueError("Rebuild the P4 probe with the pinned toolchain")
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
        with raw.open("rb") as f:
            if (
                hashlib.file_digest(f, "sha256").hexdigest()
                != "b78ca2c0fa84d425d064e69674df0ad312953e7c2c763d3db0757c8fbf8e6285"
            ):
                raise ValueError("Use the published P4 layout")
        with safe_open(raw, framework="pt", device="cpu") as f:
            for layer in (5, 23, 39):
                for side in ("up", "down"):
                    m, k = (1024, 2048) if side == "up" else (2048, 512)
                    w = microscale.Expert((256, m, k), dev)
                    src = f.get_tensor(
                        f"model.language_model.layers.{layer}.mlp.experts.{side}.low"
                    )
                    assert src.shape == w.low.shape and src.dtype == w.low.dtype
                    w.low.copy_(src)
                    w.fragment_words = True
                    gold = w.reference()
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
                        results[key] = record
                        Path("study.json").write_text(json.dumps(results))
                    del w, src, gold
        print("verified", len(results), len(kit), torch.cuda.max_memory_allocated())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Do not disable assertions in the probe")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    run(parser.parse_args().cache)
