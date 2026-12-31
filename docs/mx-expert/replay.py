"""Replay both projections of one routed GB10 expert at a time.

The reference computes projections from small integer matrices on the CPU.
The device under test sees packed weights only. Keep tensors out of git.
"""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import codec
import torch_fp4
from driver import CUBIN, PTX, Device, digest, pack_bytes, require

CASES = {"8192-1": 8192, "pp1": 16676, "32768-table": 32257, "32768-1": 32768}
SIZES = (64, 128, 512, 1024)


def octets(x):
    return x.contiguous().view(torch.uint8).reshape(-1)


def sha(t):
    return digest(octets(t).cpu().numpy().tobytes())


def same(a, b, why):
    require(
        a.shape == b.shape and a.dtype == b.dtype and torch.equal(octets(a), octets(b)),
        why,
    )


def error(gold, y):
    # Relative Frobenius error. One metric per sample, not a perplexity.
    orig = gold.float().cpu().numpy().astype(np.float64)
    out = y.float().cpu().numpy().astype(np.float64)
    require(orig.shape == out.shape, "Changed error dimensions")
    return float(np.sqrt(np.sum((orig - out) ** 2) / np.sum(orig**2)))


def different(a, b):
    require(
        a.dtype == b.dtype == torch.bfloat16 and a.shape == b.shape, "Different layouts"
    )
    return int((a.view(torch.int16) != b.view(torch.int16)).sum().item())


def compose(*functions):
    def run():
        for fn in functions:
            fn()

    return run


def samples(groups, calls=12, pairs=6):
    """One fresh graph per arm. Reverse each shuffled order, use event times."""
    stream = torch.cuda.current_stream()
    graphs = {}
    for name, fn in groups.items():
        fn()
        fn()
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin()
        for _ in range(calls):
            fn()
        graph.capture_end()
        graphs[name] = graph
    for _ in range(3):
        for g in graphs.values():
            g.replay()
    stream.synchronize()
    order = sorted(graphs)
    rng = random.Random(8421)
    evt = [torch.cuda.Event(enable_timing=True) for _ in range(2 * len(order) + 1)]
    # Initialize every event before the first sample.
    for t in evt:
        t.record()
    stream.synchronize()
    result = {k: [] for k in order}
    for _ in range(pairs):
        rng.shuffle(order)
        sequence = order + order[::-1]
        for i, key in enumerate(sequence):
            evt[i].record()
            graphs[key].replay()
        evt[-1].record()
        stream.synchronize()
        for i, key in enumerate(sequence):
            result[key].append(1000 * evt[i].elapsed_time(evt[i + 1]) / calls)
    return result


def decoded(levels, exps, sign=None):
    return torch.from_numpy(codec.dequant(levels, exps, sign)).to(torch.bfloat16).cuda()


class Weight:
    def __init__(self, fp32, bits):
        self.bits = bits
        self.original = torch.from_numpy(fp32).to(torch.bfloat16).cuda()
        self.code, self.scale, self.i, self.e, nse = codec.weights(fp32, bits)
        w, expanded, s = codec.packed(self.code, self.scale, bits)
        v, t = codec.decode_payload(w, bits)
        require(
            np.array_equal(v, expanded) and np.array_equal(s, t),
            "Broken scale/level reconstruction",
        )
        self.raw = pack_bytes(w)
        self.codes = codec.level_table(bits)[(self.code & 7) >> (4 - bits)] | (
            self.code & 8
        )
        self.dense = decoded(
            self.i, self.e, np.where(self.codes >= 8, -1.0, 1.0).astype(np.float32)
        )
        self.record = {
            "source": sha(self.original),
            "bytes": self.raw.numel(),
            "payload": sha(self.raw),
            "dense": sha(self.dense),
            "nse": float(nse),
        }


class Activation:
    def __init__(self, t):
        x = t.float().cpu().numpy()
        self.code, self.scale, self.i, self.e = codec.encode(x)
        self.dense = decoded(self.i, self.e, x)
        self.data, self.scales = map(
            pack_bytes, codec.pack_activation(self.code, self.scale)
        )
        self.record = {
            "input": sha(t),
            "payload": sha(self.data),
            "scales": sha(self.scales),
            "dense": sha(self.dense),
            "error": error(t, self.dense),
        }


class Matmul:
    """Make the exact CPU reference before touching either projection kernel."""

    def __init__(self, dev, bits, weight, x, name):
        self.dev = dev
        self.bits = bits
        self.name = name
        self.x = x
        self.w = weight
        self.a = Activation(x)
        fp = codec.reference((self.a.i, self.a.e), (self.w.i, self.w.e))
        self.oracle = torch.from_numpy(fp).cuda()
        self.expected = torch.from_numpy(fp).to(torch.bfloat16).cuda()
        m, k = x.shape
        self.data = torch.zeros((m, k // 2), dtype=torch.uint8, device=dev.device)
        self.scale = torch.zeros((m, k // 32), dtype=torch.uint8, device=dev.device)
        self.expanded = torch.empty_like(x)
        self.out = torch.empty_like(self.expected)
        self.acc = torch.empty_like(self.oracle)
        self.fp4 = {}
        self.record = {
            "weight": self.w.record,
            "activation": self.a.record,
            "cpu_fp32": sha(self.oracle),
            "cpu_bf16": sha(self.expected),
        }

    def converters(self, m, source, fused=False):
        dev = self.dev
        part = "gate" if fused else self.name
        narrow = dev.convert(part, source[:m], self.data[:m], self.scale[:m])
        dense = dev.convert(
            part, source[:m], self.expanded[:m], self.scale[:m], expand=True
        )
        self.expanded[:m].fill_(float("nan"))
        dense()
        same(self.expanded[:m], self.a.dense[:m], part + " round trip")
        self.data[:m].fill_(255)
        self.scale[:m].zero_()
        narrow()
        same(
            self.data[:m].flatten(),
            self.a.data[: self.data[:m].numel()],
            part + " packed",
        )
        same(
            self.scale[:m].flatten(),
            self.a.scales[: self.scale[:m].numel()],
            part + " scale",
        )
        return narrow, dense

    def project(self, m, h):
        def mat(y):
            return self.dev.project(
                self.bits, self.data[:m], self.w.raw, self.scale[:m], y[:m], h=h
            )

        bf = mat(self.out)
        fp = mat(self.acc)
        self.out[:m].fill_(float("nan"))
        self.acc[:m].fill_(float("nan"))
        bf()
        fp()
        same(self.acc[:m], self.oracle[:m], self.name + " FP32")
        same(self.out[:m], self.expected[:m], self.name + " BF16")
        return bf

    def torch_mm(self, m, expanded):
        x = self.expanded[:m] if expanded else self.a.dense[:m]

        def run():
            torch.mm(x, self.w.dense.T, out=self.out[:m])

        run()
        same(self.out[:m], self.expected[:m], self.name + " torch BF16")
        return run

    def validate(self):
        for m in SIZES:
            self.converters(m, self.x)
            for h in (1, 4):
                self.project(m, h)
            self.torch_mm(m, True)
        torch.mm(self.a.dense, self.w.dense.T, out_dtype=torch.float32, out=self.acc)
        same(self.acc, self.oracle, self.name + " torch FP32")
        self.project(SIZES[-1], 4)()
        self.record.update({"cuda_fp32": sha(self.acc), "cuda_bf16": sha(self.out)})
        return self.record

    def fp4_control(self):
        # A faster path can only enter the timing table after byte comparison.
        for label, mx in (("torch_mx", True), ("torch_nv", False)):
            try:
                fn = torch_fp4.candidate(
                    (self.a.code, self.a.scale), (self.w.codes, self.w.scale), mx=mx
                )
                trial = fn()
                self.dev.stream.synchronize()
            except (RuntimeError, NotImplementedError, ValueError) as exc:
                print(
                    "unavailable",
                    label,
                    self.name,
                    str(exc).splitlines()[0][:180],
                    flush=True,
                )
                self.record[label] = {"status": "unavailable"}
                continue
            d = different(trial, self.expected)
            self.record[label] = {
                "status": "different" if d else "equal",
                "bits": sha(trial),
                "mismatches": d,
            }
            if not d:
                self.fp4[label] = fn


def fused_step(z, act, tmp):
    first, other = z.chunk(2, dim=1)

    def run():
        torch.ops.aten.silu.out(first, out=tmp)
        torch.mul(tmp, other, out=act)

    return run


def compare_graph(group, want):
    for name, fn in group.items():
        fn()
        out, target = want[name]
        graph = torch.cuda.CUDAGraph()
        graph.capture_begin()
        fn()
        graph.capture_end()
        out.fill_(float("nan"))
        graph.replay()
        same(out, target, name + " replay")


class Expert:
    def __init__(self, dev, bits, originals, data):
        self.dev = dev
        self.bits = bits
        self.input = data["up"].cuda()
        self.hidden = data["hidden"].cuda()
        self.down = data["down"].cuda()
        w1, w2 = (Weight(a, bits) for a in originals)
        up = Matmul(dev, bits, w1, self.input, "up")
        up.validate()
        first, second = up.expected.chunk(2, dim=1)
        h = torch.nn.functional.silu(first) * second
        require(torch.isfinite(h).all().item(), "Nonfinite expert activation")
        down = Matmul(dev, bits, w2, h, "down")
        down.validate()
        down.converters(1024, up.out, fused=True)
        self.u = up
        self.d = down
        self.tmp = torch.empty_like(h)
        self.act = torch.empty_like(h)
        self.fp_z = torch.empty_like(up.expected)
        self.fp_y = torch.empty_like(down.expected)
        self.original(1024)()
        self.expected_orig = self.fp_y.clone()
        self.record = {
            "up": up.record,
            "down": down.record,
            "hidden": sha(h),
            "bf16_hidden": sha(self.act),
            "bf16_down": sha(self.fp_y),
            "original_delta": [
                different(self.act, self.hidden),
                different(self.fp_y, self.down),
            ],
            "relative_hidden": error(self.hidden, h),
            "relative_output": error(self.down, down.out),
            "changed": different(self.down, down.out),
        }

    def original(self, m):
        step = fused_step(self.fp_z[:m], self.act[:m], self.tmp[:m])

        def run():
            torch.mm(self.input[:m], self.u.w.original.T, out=self.fp_z[:m])
            step()
            torch.mm(self.act[:m], self.d.w.original.T, out=self.fp_y[:m])

        return run

    def plans(self, m):
        u, d = self.u, self.d
        h_up, h_down = (4, 4) if m >= 512 else (1, 1)
        compact, expand = u.converters(m, self.input)
        up = u.project(m, h_up)
        separate, _ = d.converters(m, d.x)
        activated, round_hidden = d.converters(m, u.out, fused=True)
        down = d.project(m, h_down)
        torch_up = u.torch_mm(m, True)
        torch_down = d.torch_mm(m, True)
        silu = fused_step(u.out[:m], self.act[:m], self.tmp[:m])
        plain = self.dev.convert("down", self.act[:m], d.data[:m], d.scale[:m])
        mm_up = u.torch_mm(m, False)
        mm_down = d.torch_mm(m, False)
        group = {
            "native": compose(compact, up, activated, down),
            "separate": compose(compact, up, silu, plain, down),
            "matched": compose(expand, torch_up, round_hidden, torch_down),
            "two_mm": compose(mm_up, mm_down),
            "original": self.original(m),
        }
        sub = {name: (d.out[:m], d.expected[:m]) for name in group}
        # Partial-height BLAS control can choose a different algorithm.
        group["original"]()
        prefix = self.fp_y[:m].clone()
        sub["original"] = (self.fp_y[:m], prefix)
        compare_graph(group, sub)
        if m == 1024:
            same(prefix, self.expected_orig, "Original repeated")
            group["native"]()
            same(d.out, d.expected, "Native block output")
            same(u.out, u.expected, "Native intermediate")
            group["matched"]()
            same(d.out, d.expected, "Expanded block output")
            same(u.out, u.expected, "Expanded intermediate")
            group["separate"]()
            same(self.act, d.x, "Separated gate")
        kernels = {
            "encode": compact,
            "gate": activated,
            "up": up,
            "down": down,
            "encode_down": separate,
            "mm_up": mm_up,
            "mm_down": mm_down,
        }
        return group, kernels


def matrix_files(root, record):
    return tuple(
        codec.originals(root, record["layer"], record["expert"], name)
        for name in ("gate_up_proj", "down_proj")
    )


def inputs(args):
    data = json.loads(args.record.read_text())["operands"]
    require(set(CASES) == set(data), "Missing prompt")
    for key, tokens in CASES.items():
        for layer, row in zip((0, 15, 39), data[key], strict=True):
            count = row["counts"]
            require(
                row["rows"] == 1024
                and row["layer"] == layer
                and row["expert"] == count.index(max(count))
                and len(count) == 256
                and max(count) >= 1024
                and sum(count) == 8 * tokens,
                "Bad routed sample",
            )
            private = load_file(str(args.operands / f"{tokens}-{layer}.safetensors"))
            require(
                {k: sha(t) for k, t in private.items()} == row["hashes"],
                "Bad replay hash",
            )
            require(
                set(private) == {"tokens", "up", "hidden", "down"}
                and all(
                    private[k].shape == (1024, n)
                    and private[k].dtype == torch.bfloat16
                    and torch.isfinite(private[k]).all().item()
                    for k, n in (("up", 2048), ("hidden", 512), ("down", 2048))
                ),
                "Bad replay tensor",
            )
            yield f"{tokens}-{layer}", row, private


def measure(args, device, bits):
    all_cases = {}
    rotate = []
    controls = []
    for key, record, buffers in inputs(args):
        work = Expert(device, bits, matrix_files(args.root, record), buffers)
        entry = work.record
        entry["expert"] = record["expert"]
        all_cases[key] = entry
        print(
            "expert",
            bits,
            key,
            entry["original_delta"],
            f"{entry['relative_output']:.6f}",
            flush=True,
        )
        if args.smoke:
            for m in SIZES:
                plans, _ = work.plans(m)
                for fn in plans.values():
                    fn()
            device.stream.synchronize()
            return
        work.u.fp4_control()
        work.d.fp4_control()
        if key == "8192-15":
            short = []
            for m in SIZES[:-1]:
                candidate, _ = work.plans(m)
                short.append(candidate)
        group, kernels = work.plans(1024)
        rotate.append(group)
        for label, p in (("up", work.u), ("down", work.d)):
            for method, fn in p.fp4.items():
                kernels[method + "_" + label] = fn
        controls.append(kernels)
    # Construct every case before timing to exclude CPU preparation.
    # Retain tensors separately even when two probes pick the same expert.
    for j, entry in enumerate(all_cases.values()):
        entry["block_us"] = samples(rotate[j])
        entry["matrix_us"] = samples(controls[j])
    tails = {str(m): samples(arm) for m, arm in zip(SIZES[:-1], short, strict=True)}
    joined = {name: compose(*(g[name] for g in rotate)) for name in rotate[0]}
    return {
        "cases": all_cases,
        "rotate_us": samples(joined, calls=4),
        "prefix_us": tails,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assembler", type=Path, required=True)
    for f in ("root", "record", "operands"):
        p.add_argument("--" + f, type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    require(
        __debug__ and (a.output is None) == a.smoke,
        "Use --smoke or a new --output file without -O",
    )
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.cuda.synchronize()
    result = {
        "ptx": PTX,
        "cubin": CUBIN,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "inputs": digest(a.record.read_bytes()),
        "sources": {
            k: digest((HERE / k).read_bytes())
            for k in (
                "replay.py",
                "driver.py",
                "torch_fp4.py",
                "codec.py",
                "device.rs",
                "Cargo.toml",
                "Cargo.lock",
                "build.sh",
            )
        },
        "table": None,
        "bits": {},
    }
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        dev = Device(a.assembler)
        try:
            result["table"] = sha(dev.table)
            for bits in (3, 4):
                result["bits"][str(bits)] = measure(a, dev, bits)
                dev.stream.synchronize()
        finally:
            dev.close()
    if a.output:
        with a.output.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    print("complete", flush=True)


if __name__ == "__main__":
    main()
