"""Independent tail-biting DP, tiny exhaustive paths, and GB10 encoder checks."""

import importlib
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def bf16(x):
    # Round finite FP32 through the two neighboring BF16 representations.
    raw = x.view(np.uint32)
    return ((raw + 0x7FFF + ((raw >> 16) & 1)) & 0xFFFF0000).view(np.float32)


def costs(x, col, importance, scale, book):
    gain = np.repeat(scale, 4)
    values = bf16((book * gain[:, None, None]) * col[:, :, None])
    return ((x[:, :, None] - values) * importance[:, :, None]) ** 2


def closed(edges, bits):
    """Enumerate initial states and keep the entire predecessor history."""
    n, steps, levels = edges.shape
    symbols = 1 << bits
    assert levels == symbols * 16
    transitions = np.arange(levels).reshape(symbols, 16)
    src = transitions >> bits
    paths, best = None, np.full(n, np.inf, dtype=np.float32)
    samples = np.arange(n)
    for seed in range(16):
        state = np.full((n, 16), np.inf, dtype=np.float32)
        state[:, seed] = 0
        pred = []
        for t in range(steps):
            candidates = state[:, src] + edges[:, t, transitions]
            pred.append(src[candidates.argmin(1), np.arange(16)])
            state = candidates.min(1)
        old = np.full(n, seed)
        codes = []
        for prev in reversed(pred):
            codes.append(old & (symbols - 1))
            old = prev[samples, old]
        np.testing.assert_array_equal(old, seed)
        values = np.stack(codes[::-1], axis=1)
        take = state[:, seed] < best
        best = np.where(take, state[:, seed], best)
        paths = values if paths is None else np.where(take[:, None], values, paths)
    return paths, best


def evaluate(edges, bits, codes):
    start = ((codes[:, -2] << bits) | codes[:, -1]) & 15
    old = start
    value = np.zeros(len(edges), dtype=np.float32)
    for col, digit in enumerate(codes.T):
        link = (old << bits) | digit
        value += edges[np.arange(len(edges)), col, link]
        old = link & 15
    np.testing.assert_array_equal(old, start)
    return value


@pytest.mark.parametrize("bits", [2, 3])
def test_short_ring_vs_enumerating_every_symbol(bits):
    rng = np.random.default_rng(140)
    distances = rng.random((3, 3, 16 << bits), dtype=np.float32)
    distances[0] = 0
    codes, loss = closed(distances, bits)
    brute = np.stack(
        [
            evaluate(distances, bits, np.tile(seq, (3, 1)))
            for seq in product(range(1 << bits), repeat=3)
        ]
    )
    np.testing.assert_array_equal(brute.min(0), loss)
    np.testing.assert_array_equal(evaluate(distances, bits, codes), loss)
    assert not codes[0].any()


@pytest.mark.parametrize("bits", [2, 3])
def test_rounded_path_search(gb10, bits):
    ring = importlib.import_module(gb10.__name__ + ".ring")
    tc = gb10.trellis
    rng = np.random.default_rng(7361 + bits)
    x = bf16(rng.standard_normal((56, 32), dtype=np.float32))
    col = rng.uniform(0.05, 3, x.shape).astype(np.float16).astype(np.float32)
    prior = rng.random(x.shape, dtype=np.float32)
    scale = rng.uniform(-2, 2, 14).astype(np.float16).astype(np.float32)
    scale[:3] = [0, -1.5, 0.125]
    prior[7] = 0
    levels = tc._book(bits, "cpu").float().numpy()
    edges = costs(x, col, prior, scale, levels)
    ref, dist = closed(edges, bits)
    buffers = [torch.from_numpy(t).cuda() for t in (x, col, prior, scale, levels)]
    buffers[0] = buffers[0].bfloat16()
    for paired in (True, False, True):
        codes = ring.encode(*buffers, bits, paired=paired).int().cpu().numpy()
        np.testing.assert_array_equal(codes, ref)
        np.testing.assert_array_equal(evaluate(edges, bits, codes), dist)
    from ring_bench import triton_encode

    for warps in (1, 2, 4, 8):
        other = triton_encode(*buffers, bits, warps)
        np.testing.assert_array_equal(other.int().cpu().numpy(), ref)
    assert not codes[:4].any()
    assert not codes[7].any()
    with pytest.raises(ValueError):
        ring.encode(*buffers, bits, paired=1)
    for i, wrong in enumerate(
        [
            buffers[0].float(),
            buffers[1].t(),
            buffers[2][:1],
            buffers[3][1:],
            buffers[4][:4],
        ]
    ):
        bad = list(buffers)
        bad[i] = wrong
        with pytest.raises(ValueError, match="buffer"):
            ring.encode(*bad, bits)


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("width", [128, 512, 2048])
def test_panel_commit(gb10, bits, width):
    tc = gb10.trellis
    x = torch.randn(3, 16, width, device="cuda", dtype=torch.bfloat16)
    x[0, 0] = 0
    prior = torch.rand(3, width, device=x.device)
    prior[0] = 0
    args = {"signed_scales": True, "cyclic": True}
    a = tc.pack(x, bits, 128, prior, **args)
    b = tc.pack(x, bits, 128, prior, closed_search=True, **args)
    assert a.nbytes == b.nbytes
    for k in ("scale", "column", "bias"):
        assert torch.equal(
            getattr(a, k).view(torch.int16), getattr(b, k).view(torch.int16)
        )

    def score(w):
        decoded = w.reference()
        return (
            ((x.float() - decoded.float()) * prior[:, None])
            .view(-1, 128)
            .square()
            .sum(-1)
        )

    old, new = score(a), score(b)
    assert (new <= old).all() and (new < old).any()
    assert torch.equal(
        a.reference()[0].view(torch.int16), b.reference()[0].view(torch.int16)
    )
    for args in ({"signed_scales": True}, {"cyclic": True}, {}):
        with pytest.raises(ValueError, match="Closed search"):
            tc.pack(x, bits, 128, prior, closed_search=True, **args)


def test_rounding_at_halfway():
    values = np.array(
        [1.00390625, 1.01171875, -1.00390625, -1.01171875, 0, -0.0], dtype=np.float32
    )
    np.testing.assert_array_equal(
        bf16(values).view(np.uint32),
        torch.from_numpy(values).bfloat16().float().numpy().view(np.uint32),
    )


@pytest.mark.parametrize("bits", [2, 3])
def test_instruction_profile(bits):
    path = (
        Path(__file__).resolve().parents[1] / "torch-ext/gb10_qwen4_lowbit/device.ptx"
    )
    code = path.read_text().split(f".entry ring{bits}(")[1].split("\n}")[0]
    assert f"errors[{(32 * (16 << bits) + 16) * 4}]" in code
    assert "cvt.rn.bf16x2.f32" in code and "shfl.sync.idx.b32" in code
    assert code.count("bar.sync 0;") == 2
    assert ".ftz." not in code and "fma." not in code
    assert "add.rn.f32" in code and "mul.rn.f32" in code
    pair = path.read_text().split(f".entry ring_pair{bits}(")[1].split("\n}")[0]
    assert f"errors[{((16 << bits) + 4) * 32}]" in pair
    assert "bar.warp.sync" in pair and "bar.sync " not in pair
    assert "vote.sync.ballot.b32" in pair and "ld.shared.v4.f32" in pair
    assert "add.rn.f32" in pair and "mul.rn.f32" in pair
    assert "cvt.rn.bf16x2.f32" in pair and "shfl.sync.idx.b32" in pair
    assert ".ftz." not in pair and "fma." not in pair


def test_replay_order_and_clock_audit():
    from collections import Counter

    import cyclic_check as prior
    import evidence as ev
    import ring_check as check

    for position in range(5):
        assert Counter(check.ORDER[position::5]) == {name: 2 for name in check.METHODS}
    old = ev.read(prior.OUT / "sample.json")["rows"]
    rows = []
    for base in old:
        n = base["values"] // 128
        row = dict(
            base,
            better=0,
            worse=0,
            same=n,
            cyclic_worse=base["worse"],
            still_worse=base["worse"],
            stable_sha256=[["a" * 64] * 3, ["a" * 64] * 3],
        )
        for name in ("sse", "weighted_sse"):
            row["open_" + name] = base[name][0]
            row[name] = [base[name][1]] * 2
        row["open_sha256"] = base["decoded_sha256"][0]
        row["decoded_sha256"] = [base["decoded_sha256"][1]] * 2
        row["timing"] = None
        if row["layer"] in check.LAYERS:
            row["timing"] = {
                "symbols_sha256": "8" * 64,
                "times_us": [
                    [name, 1 if name == "rust" else 3] for name in check.ORDER
                ],
            }
        rows.append(row)
    check.reconcile(rows, old)
    assert all(line["speedup"] == 3 for line in check.clocks(rows))
    assert all(line["weighted_drop_pct"] == 0 for line in check.compare(rows))
    for change in (
        {"still_worse": -1},
        {"open_sha256": "a" * 64},
        {"stable_sha256": [["1" * 64] * 3, ["2" * 64] * 3]},
        {"cyclic_worse": rows[0]["cyclic_worse"] + 1},
        {"worse": 1, "same": rows[0]["same"] - 1},
        {"weighted_sse": [old[0]["weighted_sse"][1], old[0]["weighted_sse"][1] + 1.0]},
    ):
        with pytest.raises(ValueError):
            check.reconcile([dict(rows[0], **change), *rows[1:]], old)
    rows[0]["timing"]["times_us"][0][1] = float("inf")
    with pytest.raises(ValueError):
        check.clocks(rows)
    rows[0]["timing"]["times_us"].pop()
    with pytest.raises(ValueError):
        check.clocks(rows)


def test_rounded_residual_path(gb10):
    ring = importlib.import_module(gb10.__name__ + ".ring")
    rng = np.random.default_rng(9137)
    x = bf16(rng.standard_normal((80, 32), dtype=np.float32))
    col = rng.uniform(0.05, 3, x.shape).astype(np.float16).astype(np.float32)
    prior = rng.random(x.shape, dtype=np.float32)
    scale = rng.uniform(-2, 2, 20).astype(np.float16).astype(np.float32)
    scale[:3] = [0, -1, 0.125]
    levels = gb10.trellis._book(3, "cpu").float().numpy()
    delta = rng.uniform(-0.6, 0.6, x.shape).astype(np.float32)
    delta[4:6] = 0.0
    prior[8] = 0.0
    base = (levels * np.repeat(scale, 4)[:, None, None]) * col[:, :, None]
    value = bf16(bf16(base) + delta[:, :, None])
    edges = ((x[:, :, None] - value) * prior[:, :, None]) ** 2
    expected, best = closed(edges, 3)
    buffers = [torch.from_numpy(t).cuda() for t in (x, col, prior, scale, levels)]
    buffers[0] = buffers[0].bfloat16()
    correction = torch.from_numpy(delta).cuda()
    for _ in range(2):
        ids = ring.encode(*buffers, 3, correction=correction).int().cpu().numpy()
        np.testing.assert_array_equal(ids, expected)
        np.testing.assert_array_equal(evaluate(edges, 3, ids), best)
    # Exhaust a failure mode. A single rounding after adding the
    # correction is a different optimization problem.
    other, _ = closed(
        ((x[:, :, None] - bf16(base + delta[:, :, None])) * prior[:, :, None]) ** 2, 3
    )
    assert (other != expected).any()
    assert not ids[:4].any() and not ids[8].any()
    for wrong in (correction[:2], correction.T, correction.half(), correction.cpu(), 7):
        with pytest.raises(ValueError, match="correction"):
            ring.encode(*buffers, 3, correction=wrong)
    with pytest.raises(ValueError, match="correction"):
        ring.encode(*buffers, 3, correction=correction, paired=False)
    with pytest.raises(ValueError, match="correction"):
        ring.encode(*buffers[:-1], buffers[-1][:64], 2, correction=correction)
