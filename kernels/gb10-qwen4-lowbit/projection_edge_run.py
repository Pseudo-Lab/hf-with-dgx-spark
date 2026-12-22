"""Probe single-row cublas alignment vs the original and new qkv kernels."""

import ctypes
import ctypes.util
import hashlib
import struct
from importlib import import_module
from pathlib import Path

import kernels
import torch

fm = ctypes.CDLL(ctypes.util.find_library("m")).fmaf
f32 = ctypes.c_float
fm.argtypes = [f32, f32, f32]
fm.restype = f32


def rn(x):
    return f32(x).value


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bf(x):
    b = bits(x)
    return (b + 0x7FFF + ((b >> 16) & 1)) >> 16


def reduce16(x, w, op):
    state = [0.0] * 16

    def add(s, a, b):
        return fm(a, b, s) if op == "fma" else rn(s + rn(a * b))

    for i, (a, b) in enumerate(zip(x, w, strict=True)):
        lane = i & 15
        state[lane] = add(state[lane], a, b)
    for m in [8, 4, 2, 1]:
        state = [rn(a + b) for a, b in zip(state[:m], state[m:], strict=True)]
    return hex(bits(state[0])), hex(bf(state[0]))


def digest(val):
    cpu = val.contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(cpu).hexdigest()


def values(label, a, b):
    delta = (a.view(torch.int16) != b.view(torch.int16)).nonzero()
    if not len(delta):
        return []
    print(label, len(delta), a.shape, delta[:6].tolist(), flush=True)
    return delta[:6].tolist()


@torch.inference_mode()
def diagnose(gb10, seed):
    torch.manual_seed(seed)
    mod = import_module(gb10.__name__ + ".qkv")
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = mod.qualify(dev, projections=True)

    def make(shape):
        raw = torch.randn(shape, device=dev, dtype=torch.bfloat16) / 32
        raw[:, ::211] = 0
        raw[:, 5, ::128] = -0.0
        raw[:, 8, 1::2] *= 2.0**-125
        raw[:, 9, :] *= 2.0**17
        return raw

    q, z, out = map(
        make, (mod.QKV.shape, mod.EXTRA["in_proj_z"], mod.EXTRA["out_proj"])
    )
    packed = mod.QKV(q, binding)
    query = mod.Projection(q, binding)
    gate = mod.Projection(z, binding)
    output = mod.Projection(out, binding)

    def trial(k):
        x = torch.randn(8 * k + 1, device=dev, dtype=q.dtype)[1:].view(8, k)
        x[0] = -0.0
        x[1] *= 2.0**-122
        x[2, 1::2] *= -3
        return x

    x, y = trial(2048), trial(4096)

    def ref(a, b):
        return torch.cat(
            [torch.nn.functional.linear(v, b.view(-1, b.size(-1))) for v in a.split(1)]
        )

    for key, a, b, model in [
        ("O", y, out, output),
        ("Q", x, q, query),
        ("Z", x, z, gate),
    ]:
        orig = ref(a, b)
        aligned = ref(a.clone(), b)
        print(
            "start",
            seed,
            key,
            digest(a),
            digest(b),
            digest(orig),
            digest(aligned),
            a.data_ptr() % 32,
            flush=True,
        )
        seen = set()
        for n in range(1, 9):
            with mod.narrow(dev, False):
                prev = model.linear(a[:n])
                if key == "Q":
                    values(("old fused", n), mod.joint(a[:n], packed, gate)[0], prev)
            with mod.narrow(dev):
                cand = model.linear(a[:n])
                values(
                    ("candidate aligned", (n, key)), cand, model.linear(a.clone()[:n])
                )
                if key == "Q":
                    values(("new fused", n), mod.joint(a[:n], packed, gate)[0], cand)
            diffs = []
            for tag, l, r in (
                ("torch offset", orig[:n], aligned[:n]),
                ("old aligned", prev, aligned[:n]),
                ("new aligned", cand, aligned[:n]),
                ("old offset", prev, orig[:n]),
                ("new offset", cand, orig[:n]),
                ("old new", prev, cand),
            ):
                diffs.extend(values((key, n, tag), l, r))
            for i, j in diffs:
                if (i, j) in seen:
                    continue
                seen.add((i, j))
                if len(seen) > 12:
                    continue
                xx = a[i].float().cpu().tolist()
                ww = b.view(-1, b.size(-1))[j].float().cpu().tolist()
                print(
                    "elt",
                    seed,
                    key,
                    n,
                    i,
                    j,
                    {
                        tag: hex(int(t[i, j].view(torch.int16)) & 0xFFFF)
                        for tag, t in zip(
                            ["unaligned", "aligned", "old", "new"],
                            [orig, aligned, prev, cand],
                        )
                    },
                    "fma",
                    reduce16(xx, ww, "fma"),
                    "mad",
                    reduce16(xx, ww, "mul"),
                    flush=True,
                )
        if seen:
            for start in [0, 1, 2, 3, 4, 5, 6, 8, 16, 24, 32]:
                aa = a.new_empty(a.numel() + start)[start:].view_as(a)
                aa.copy_(a)
                actual = ref(aa, b)
                values(("offset", start, aa.data_ptr() % 64), actual, aligned)
                print("offset", start, digest(actual), flush=True)
    print("complete", seed, flush=True)


@torch.inference_mode()
def probe_order(gb10):
    import random

    rng = random.Random(789)
    mod = import_module(gb10.__name__ + ".qkv")
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = mod.qualify(dev, projections=True)
    for m, k in [(2048, 4096), (8192, 2048), (4096, 2048)]:
        # y[e] = huge - huge + 1. If 1 is added to either huge term
        # first, the result is zero. The three columns differ per row.
        triples = [rng.sample(range(k), 3) for _ in range(m)]
        spans = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
        triples[:0] = [
            (0, p, q) for p in spans if p < k for q in spans if q < k and q != p
        ]
        ww = torch.zeros(m, k, dtype=torch.bfloat16, device=dev)
        ix = torch.tensor(triples[:m], dtype=torch.long, device=dev)
        ww.scatter_(1, ix, ww.new_tensor([[2.0**26, -(2.0**26), 1.0]]).expand(m, -1))
        vals = ww.new_ones(k + 32)

        def f(s, vals=vals, k=k, ww=ww):
            return torch.nn.functional.linear(vals[s : s + k].view(1, k), ww)

        gold = f(0)
        for s in (0, 1, 2, 3, 4, 5, 6, 8, 16, 24, 32):
            c = f(s)
            bad = (gold.view(torch.int16) != c.view(torch.int16)).nonzero()
            print(
                "order",
                m,
                k,
                s,
                int(c.sum(dtype=torch.float32).item()),
                digest(c),
                len(bad),
                [
                    (triples[j], int(gold[i, j]), int(c[i, j]))
                    for i, j in bad[:4].tolist()
                ],
                flush=True,
            )
        # Check aligned, odd-offset activations through all three matrix shapes.
        pack = mod.Projection(ww.view(-1, 2048, k), binding)
        for n in (1, 2, 4, 6, 8):
            for s in (0, 1):
                x = ww.new_ones(k * n + s)[s:].view(n, k)
                with mod.narrow(dev, False):
                    old = pack.linear(x)
                with mod.narrow(dev, True):
                    new = pack.linear(x)
                print(
                    "sentinel",
                    m,
                    s,
                    n,
                    int((old != gold).sum()),
                    int((new != gold).sum()),
                    int((new != old).sum()),
                    flush=True,
                )
    print("order complete", flush=True)


@torch.inference_mode()
def probe_tiny(gb10):
    import itertools

    import gate_round_check as rounding

    mod = import_module(gb10.__name__ + ".qkv")
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = mod.qualify(dev, projections=True)
    vals = list(itertools.permutations([2.0**-16, 2.0**-17, 0.5, -(2.0**-16)]))
    for m, k in [(2048, 4096), (8192, 2048), (4096, 2048)]:
        raw = torch.zeros((m, k), device=dev, dtype=torch.bfloat16)
        x = raw.new_zeros((16, k))
        cols = torch.arange(0, 128, 32, device=dev)
        x[:, cols] = raw.new_tensor(
            [2.0**-133, -(2.0**-133), 2.0**-132, -(2.0**-132)] * 4
        ).unsqueeze(1)
        raw[:, cols] = raw.new_tensor(vals).repeat((m + 23) // 24, 1)[:m]
        oracle = raw.new_tensor(rounding.values(True), dtype=torch.int16).repeat(
            4, (m + 23) // 24
        )[:, :m]
        plain = raw.new_tensor(rounding.values(False), dtype=torch.int16).repeat(
            4, (m + 23) // 24
        )[:, :m]
        print("tiny_control", m, k, int((oracle != plain).sum()), flush=True)
        for z in (x, x.new_empty(x.numel() + 1)[1:].view_as(x).copy_(x)):
            y = torch.cat(
                [torch.nn.functional.linear(t, raw) for t in z.split(1)]
            ).view(torch.int16)
            print(
                "tiny_torch",
                m,
                k,
                z.data_ptr() % 16,
                int((y != oracle).sum()),
                int((y != plain).sum()),
                flush=True,
            )
        w = raw.view(-1, 2048, k)
        for vec in (False, True):
            matrix = mod.Projection(w, binding, vectorized=vec)
            for narrow in (False,) if vec else (False, True):
                with mod.narrow(dev, narrow):
                    delta = [
                        int(
                            (matrix.linear(x[:n]).view(torch.int16) != oracle[:n]).sum()
                        )
                        for n in range(1, 17)
                    ]
                    print("tiny_projection", m, k, vec, narrow, delta, flush=True)
            if k == 4096:
                matrix.share_input = False
                print(
                    "tiny_noshare",
                    m,
                    k,
                    vec,
                    int((matrix.linear(x[:1]).view(torch.int16) != oracle[:1]).sum()),
                    flush=True,
                )
            if m == 8192:
                direct = mod.QKV(w, binding, vectorized=vec)
                delta = [
                    int((direct.linear(x[:n]).view(torch.int16) != oracle[:n]).sum())
                    for n in range(1, 17)
                ]
                print("tiny_qkv", vec, delta, flush=True)
    print("tiny complete", flush=True)


if __name__ == "__main__":
    kernel = kernels.get_local_kernel(Path("build").resolve())
    for seed in (741, 742, 1261):
        diagnose(kernel, seed)
    probe_tiny(kernel)
    probe_order(kernel)
