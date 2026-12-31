"""Qwen4 GB10 bit, stream and replay checks on the local TVM FFI build."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import tvm_ffi
from kernels import get_local_kernel

HERE = Path(__file__).resolve().parent
DEFAULT = HERE.parents[1] / "kernels"
ROWS = (1, 31, 32, 33, 64, 96, 128, 224, 256, 512, 1024, 1568, 8192, 27104)
BATCH = 128
PAIRS = 16
BF = torch.bfloat16


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def equal(x, y):
    require(
        x.shape == y.shape
        and x.dtype == y.dtype == BF
        and torch.equal(x.view(torch.int16), y.view(torch.int16)),
        f"Changed BF16 bits at {tuple(x.shape)}",
    )


def reference(x, g, w):
    xf = x.float()
    inv = torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-6)
    return (w * (xf * inv).bfloat16() * g.float().sigmoid()).bfloat16()


def guards(api):
    op = api.rms_norm_gated_gb10
    x = torch.randn(2, 128, device="cuda", dtype=BF)
    w = x[0]
    bad = torch.empty(257, device=x.device, dtype=BF)[1:].view_as(x)
    rejected = [
        lambda: op(x, x, w, 1e-5),
        lambda: op(x, x, w, activation="silu"),
        lambda: op(x.float(), x, w),
        lambda: op(x, x.float(), w),
        lambda: op(x, x, w.float()),
        lambda: op(x, x[:1], w),
        lambda: op(x, x, w[:64]),
        lambda: op(x.cpu(), x, w),
        lambda: op(x[:0], x[:0], w),
        lambda: op(x[:, :64], x[:, :64], w[:64]),
        lambda: op(x, x[:1].expand_as(x), w),
        lambda: op(x, bad, w),
        lambda: op(torch._neg_view(x), x, w),
        lambda: op(x, x, w.clone().requires_grad_()),
    ]
    for idx, call in enumerate(rejected):
        try:
            call()
        except ValueError:
            continue
        raise RuntimeError(f"Missed input guard {idx}")
    with torch.autocast("cuda"):
        try:
            op(x, x, w)
        except ValueError:
            pass
        else:
            raise RuntimeError("Autocast must be rejected")
    raw = api.ops.norm_gated
    words = x.view(torch.int64)
    # Exercise the Rust-side boundary as well as the public BF16 wrapper.
    y = torch.empty_like(words)
    t = torch.zeros(65536, device="cuda", dtype=torch.float32)
    args = [words, words, words[0], t, y]
    cases = [
        (0, words[:1]),
        (1, words[:0]),
        (2, words),
        (3, t[:-1]),
        (4, words),
        (4, y.double()),
        (0, words.cpu()),
        (4, words[:1].expand_as(words)),
    ]
    for i, value in cases:
        case = args.copy()
        case[i] = value
        views = [tvm_ffi.from_dlpack(v) for v in case]
        try:
            with tvm_ffi.use_torch_stream():
                raw(*views)
        except ValueError:
            continue
        raise RuntimeError(f"Missed TVM input guard for argument {i}")
    return len(rejected) + 1 + len(cases)


def sample(n):
    # Include aligned non-zero storage offsets.
    def draw(m):
        x = torch.randn(m + 8, dtype=BF, device="cuda")
        return x[8:]

    return draw(n * 128).view(n, 128), draw(n * 128).view(n, 128), draw(128)


@torch.inference_mode()
def directed(op):
    codes = (
        torch.arange(65536, device="cuda", dtype=torch.int32)
        .short()
        .view(BF)
        .view(-1, 128)
    )
    checked = 0

    def test(x, g, w):
        nonlocal checked
        before = [v.clone() for v in (x, g, w)]
        y = op(x, g, w)
        equal(y, reference(*before))
        for original, now in zip(before, (x, g, w), strict=True):
            equal(original, now)
        checked += x.numel()

    x, g, w = sample(512)
    test(x, codes, w)
    test(codes, g, w)
    for v in codes:
        test(x[:1], g[:1], v)
    for scale in (0.0, 1e-35, 1e-5, 1.0, 32.0, 1e19, 1e37):
        test(
            (x.float() * scale).bfloat16().view(2, 4, 64, 128), g.view(2, 4, 64, 128), w
        )
    return checked


def capture(op, args, stream, count):
    for _ in range(4):
        out = op(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(count):
            out = op(*args)
    graph.replay()
    return graph, out


@torch.inference_mode()
def measure(old, new, stream, rows, sanitize):
    args = sample(rows)
    op = new.rms_norm_gated_gb10
    alt = old.rms_norm_gated_gb10
    expected = reference(*args)
    equal(op(*args), expected)
    equal(alt(*args), expected)
    count = 1 if sanitize else BATCH
    calls = [capture(f, args, stream, count) for f in (alt, op)]
    for x in args:
        x.normal_()
    expected = reference(*args)
    for graph, out in calls:
        graph.replay()
        equal(out, expected)
    if sanitize:
        return
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    samples = [[], []]
    for i in range(-4, PAIRS):
        for idx in (i % 2, 1 - i % 2):
            start.record()
            calls[idx][0].replay()
            end.record()
            end.synchronize()
            if i >= 0:
                samples[idx].append(start.elapsed_time(end) * 1000 / count)
    for _, out in calls:
        equal(out, expected)
    a, b = map(median, samples)
    print(rows, round(a, 4), round(b, 4), round(a / b, 4), flush=True)
    return {"rows": rows, "triton": samples[0], "oxide": samples[1]}


def run(old, new, sanitize=False):
    torch.manual_seed(741)
    new.prepare()
    plan = old.single._plan(torch.device("cuda", torch.cuda.current_device()))
    require(plan is not None, "Missing one-pass control")
    rejected = guards(new)
    current = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        size = directed(new.rms_norm_gated_gb10)
        print("directed", size, "guards", rejected, flush=True)
        timings = [measure(old, new, stream, n, sanitize) for n in ROWS]
    current.wait_stream(stream)
    torch.cuda.synchronize()
    return {
        "directed": size,
        "guards": rejected,
        "replays": BATCH,
        "pairs": PAIRS,
        "timings": timings,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("build", type=Path)
    p.add_argument("--packages", type=Path, default=DEFAULT)
    p.add_argument("--sanitize", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if a.out and a.sanitize:
        p.error("Sanitizer checks have no timings")
    result = run(
        get_local_kernel(a.packages / "gb10-rmsnorm-gated/build"),
        get_local_kernel(a.build),
        a.sanitize,
    )
    if a.out:
        with a.out.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    print("GB10 operator checks passed")
