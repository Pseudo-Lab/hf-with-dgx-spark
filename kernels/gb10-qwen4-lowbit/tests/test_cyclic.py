"""Independent Viterbi search and bit checks for 32-symbol cyclic paths."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import plans
import quant_compare as qc


def viterbi(x, weight, scale, levels, bits):
    """Recover the center *by backtracking*, without propagation tags."""
    n, steps = x.shape
    assert steps == 32
    shift = np.arange(16 << bits).reshape(1 << bits, 16)
    grid = np.asarray(levels, dtype=np.float32)[shift]
    index = np.arange(n)

    def walk(order, seed):
        state = np.zeros((n, 16), dtype=np.float32)
        if seed is not None:
            state.fill(np.inf)
            state[index, seed] = 0
        paths = []
        for i in order:
            delta = x[:, i, None, None] - grid * scale[:, i, None, None]
            cost = state[:, shift >> bits] + delta * delta * weight[:, i, None, None]
            paths.append(shift[cost.argmin(axis=1), np.arange(16)] >> bits)
            state = cost.min(axis=1)
        end = state.argmin(axis=1) if seed is None else seed
        result = [end]
        for prev in reversed(paths):
            result.append(prev[index, result[-1]])
        return np.stack(result[::-1], axis=1)

    rotated = walk([(i + 16) % 32 for i in range(32)], None)
    path = walk(range(32), rotated[:, 16])
    np.testing.assert_array_equal(path[:, 0], path[:, -1])
    code = (path[:, 1:] & ((1 << bits) - 1)).astype(np.int32)
    reconstruction = np.asarray(levels, dtype=np.float32)[(path[:, :-1] << bits) | code]
    return code, reconstruction


def sample(tc, bits, group):
    gen = torch.Generator().manual_seed(746108)
    x = torch.randn((16, 32), generator=gen)
    w = torch.rand(x.shape, generator=gen)
    w[5] = 0
    x[6] = 0
    x[-1, :3] = 4
    s = torch.rand(16 * 32 // group, generator=gen).half()
    s[0] = 0
    levels = tc._book(bits, "cpu").tolist()
    expanded = tc._lanes(s.repeat_interleave(group).view(-1, 128)).float()
    expected = viterbi(x.numpy(), w.numpy(), expanded.numpy(), levels, bits)
    return x, w, s, tuple(torch.from_numpy(arr) for arr in expected)


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("group", [64, 128])
def test_wrap_and_controls(kernel, bits, group):
    tc = kernel.trellis
    x, _w, s, (codes, values) = sample(tc, bits, group)
    book = tc._book(bits, "cpu")
    assert torch.equal(tc._decode(codes, book, bits, cyclic=True), values)
    ordinary = tc._decode(codes, book, bits)
    assert torch.equal(values[:, 2:], ordinary[:, 2:])
    assert not torch.equal(values[:, :2], ordinary[:, :2])
    with pytest.raises(ValueError):
        tc.Expert((1, 16, 128), bits, group, "cpu", cyclic=1)
    with pytest.raises(ValueError):
        tc.encode(x, s, book, bits, None, group, cyclic=True)
    for flag in (False, True):
        weight = tc.Expert((1, 16, 128), bits, group, "cpu", cyclic=flag)
        assert kernel.kernels._format(weight) == (bits + 64 + 128 * int(flag), group)
        # The real interleave dispatch uses CUDA and is checked below on GB10.
        weight.fragment_words = True
        assert kernel.kernels._format(weight) == (bits + 96 + 128 * int(flag), group)


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("group", [64, 128])
def test_cyclic_device_path(gb10, bits, group, same):
    tc = gb10.trellis
    x, w, s, (codes, values) = sample(tc, bits, group)
    book = tc._book(bits, "cuda")
    packed = tc.encode(x.cuda(), s.cuda(), book, bits, w.cuda(), group, cyclic=True)
    actual = tc._unpack(*packed, bits)
    same(actual.cpu(), codes)
    same(tc._decode(actual, book, bits, cyclic=True).cpu(), values)


def test_control_cannot_change_the_budget():
    name = "cyclic-fit3"
    assert (plans.CYCLIC[name], name) in qc.CONTRASTS
    if not (qc.ev.OUT / "moment-costs.json").is_file():
        pytest.skip("Use the published weight allocation")
    old, cost = plans.layout(plans.CYCLIC[name], qc.ev.OUT)
    new, budget = plans.layout(name, qc.ev.OUT)
    assert new == dict(old, cyclic=True) and budget == cost
    base = {
        "quality": {"kmmlu": [], "checks": []},
        "profile": plans.CYCLIC[name],
        "options": old,
        "storage": cost,
        "model_bytes": cost["model_bytes"] + 280,
    }
    with pytest.raises(ValueError, match="cyclic control"):
        qc.compare(base, dict(base, profile=name, options=new, model_bytes=1), [], [])


def raw_sample():
    import cyclic_check as chk

    for i in range(40):
        for part, m, k in chk.PARTS:
            for b in (2, 3):
                n = m * k
                yield {
                    "layer": i,
                    "expert": chk.index(i),
                    "part": part,
                    "bits": b,
                    "values": n,
                    "equal_elements": 4 * n,
                    "bytes": n * b // 8 + n // 128 * 2 + k * 2 + 64 * 4**b,
                    "input_sha256": "0" * 64,
                    "decoded_sha256": ["1" * 64, "2" * 64],
                    "energy": 4.0,
                    "weighted_energy": 3.0,
                    "weighted_sse": [1, 0.75],
                    "sse": [1, 1.125],
                    "better": 1,
                    "same": n // 128 - 2,
                    "worse": 1,
                }


def test_paired_weights():
    import cyclic_check as chk

    rows = list(raw_sample())
    assert len({r["expert"] for r in rows}) == 40
    out = list(chk.summarize(rows))
    assert len(out) == 4
    for q in out:
        assert q["weighted_layers_better"] == 40
        assert q["weighted_drop_pct"] == pytest.approx(25)
        assert q["layers_better"] == 0
        assert q["drop_pct"] == pytest.approx(-12.5)
        assert q["worse"] == q["better"] == 40


@pytest.mark.parametrize(
    "key,value",
    [
        ("part", "down"),
        ("bits", 3),
        ("bytes", 1),
        ("expert", 256),
        ("input_sha256", "3" * 64),
        ("energy", 4.1),
        ("weighted_sse", [1, float("nan")]),
        ("equal_elements", 0),
        ("better", True),
        ("same", -1),
        ("decoded_sha256", []),
    ],
)
def test_weight_reject(key, value):
    import cyclic_check as chk

    rows = list(raw_sample())
    rows[0][key] = value
    with pytest.raises(ValueError):
        chk.validate(rows)


def test_cyclic_audit_counts_regressions():
    import signed_weights as run
    import signed_weights_check as audit

    spec = list(audit.specs({"bits": [(3, 4)], "group": 128}, cyclic=True))
    assert spec == [(0, "gate_up", 3, 256 * 2048 * 1024, 128)]
    x = torch.ones((2, 128), dtype=torch.bfloat16)
    a, b = x.clone(), x.clone()
    a[0] = 2
    b[1] = 3
    s = torch.tensor([-1, 1], dtype=torch.float16)
    record = run.score([(x, a, b, 1)], 0, "gate_up", 3, 128, s, s, cyclic=True)
    assert record["cyclic"] > record["original"]
    check = (0, "gate_up", 3, 256, 128)
    audit.validate_row(record, check, cyclic=True)
    for patch in (
        {"worse": -1, "tied": 2},
        {"worse": 0, "tied": 1},
        {"improved": -1, "tied": 2},
        {"negative": 3},
    ):
        with pytest.raises(ValueError):
            audit.validate_row(record | patch, check, cyclic=True)


def test_cyclic_cache_fixed(kernel):
    from copy import deepcopy

    import signed_weights as run

    tc = kernel.trellis
    a = torch.nn.Module()
    a.table = tc.Table(4, 2, "cpu")
    a.expert = tc.Expert((1, 16, 128), 2, 128, "cpu")
    for u in a.buffers():
        u.zero_()
    b = deepcopy(a)
    with pytest.raises(ValueError, match="path mode"):
        run.fixed(kernel, a, b, cyclic=True)
    b.expert.cyclic = True
    b.expert.low.fill_(15)
    assert (
        run.fixed(kernel, a, b, cyclic=True)
        == sum(t.nbytes for t in a.table.buffers())
        + a.expert.bias.nbytes
        + a.expert.column.nbytes
    )
    b.table.scale.fill_(0.125)
    with pytest.raises(ValueError, match="Changed fixed"):
        run.fixed(kernel, a, b, cyclic=True)
