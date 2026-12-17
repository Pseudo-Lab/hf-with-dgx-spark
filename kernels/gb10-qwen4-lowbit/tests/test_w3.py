"""Check every W2/W3 operand, sorted prefill and replay with changing routes."""

from importlib import import_module

import pytest
import torch

import check_ptx


@pytest.mark.parametrize("part", ["up", "down"])
@pytest.mark.parametrize("bits", [2, 3])
def test_w3_control(part, bits):
    name = f"w{bits}_" + part
    args = [f".param .u64 .ptr .align 1 {name}_param_{i}" for i in range(8)]
    args.append(f".param .u64 {name}_param_8")
    header = ".version 9.0\n.target sm_121\n.address_size 64\n"
    ptx = header + f".visible .entry {name}({', '.join(args)}) {{ret;}}\n"
    assert check_ptx.signatures(ptx) == {name: 9}
    with pytest.raises(ValueError):
        check_ptx.signatures(
            ptx.replace(args[-1], f".param .u64 .ptr .align 1 {name}_param_8")
        )


def test_vector_word_order(kernel, same):
    mod = import_module(kernel.__name__ + ".w3")
    w = kernel.trellis.Expert((3, 32, 512), 3, 128, "cpu", cyclic=True)
    w.low.random_(-32768, 32768)
    w.high.random_(-32768, 32768)
    w.fragment_words = True
    low = w.low.view(torch.int32).view(-1, 4, 32)
    high = w.high.view(torch.int32).view(-1, 2, 32)
    fragments = mod.fragments
    gold = fragments.reference(w, 1, 3)
    w.low = mod._vectors(w.low, 4)
    w.high = mod._vectors(w.high, 2)
    w.rust_w3 = True
    same(w.low.view(torch.int32).view(-1, 32, 4), low.transpose(1, 2))
    same(w.high.view(torch.int32).view(-1, 32, 2), high.transpose(1, 2))
    same(fragments.reference(w, 1, 3), gold)


def test_reject_before_repacking(kernel, monkeypatch):
    mod = import_module(kernel.__name__ + ".w3")
    monkeypatch.setattr(mod.checks, "supported", lambda d: True)
    for args in ((2, 128, True), (3, 64, True), (3, 128, False)):
        b, g, ring = args
        w = kernel.trellis.Expert((1, 1024, 2048), b, g, "meta", cyclic=ring)
        with pytest.raises(ValueError):
            mod.transform(w)
        assert not getattr(w, "fragment_words", False)
    for kw in ({"rust_w3": 1}, {"rust_w3": True}, {"rust_w3": True, "scheme": "h16"}):
        with pytest.raises(ValueError):
            mod.checks.qualify(
                torch.device("meta"),
                3,
                128,
                fragments=True,
                trellis=True,
                cyclic="scheme" in kw,
                **kw,
            )


def prepare(gb10, m, k, bits, n=11):
    mod = import_module(gb10.__name__ + ".w3")
    dev = torch.device("cuda", torch.cuda.current_device())
    w = gb10.trellis.Expert((n, m, k), bits, 128, dev, cyclic=True)
    w.low.random_(-32768, 32768)
    w.high.random_(-32768, 32768)
    w.scale.uniform_(-0.5, 0.5)
    w.column.uniform_(0.25, 1.75)
    # Include signed zero, subnormals and the smallest normal half.
    w.scale.view(torch.int16).flatten()[:8] = torch.tensor(
        [0, -32768, 1, -32767, 1023, -31745, 1024, -31744],
        device=dev,
        dtype=torch.int16,
    )
    gold = w.reference()
    size = w.nbytes
    mod.transform(w, allow_w2=bits == 2)
    assert size == w.nbytes
    return mod, w, gold


@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
@pytest.mark.parametrize("bits", [2, 3])
def test_operand_and_route(gb10, same, m, k, bits):
    mod, w, gold = prepare(gb10, m, k, bits)
    dev = w.low.device
    with pytest.raises(ValueError):
        mod.transform(w)
    same(w.reference(), gold)
    same(gb10.kernels.unpack(w), gold)
    same(mod.audit_weights(w), gold)
    ids = torch.tensor([10, 0, 3, 9, 2], device=dev)
    same(gb10.kernels.unpack(w, ids), gold[ids])
    binding = mod.front.qualify(dev)
    for d in (1, 2, 3, 4, 5, 6, 7, 8, 16, 32):
        labels = torch.stack(
            [torch.randperm(len(gold), device=dev)[:8] for _ in range(d)]
        )
        x = torch.randn(
            (d if k == 2048 else d * 8, k), device=dev, dtype=torch.bfloat16
        )
        v = x.repeat_interleave(8, 0) if k == 2048 else x
        expected = torch.cat(
            [
                torch.bmm(gold[ind], val[:, :, None]).squeeze(-1)
                for ind, val in zip(labels, v.split(8), strict=True)
            ]
        )
        same(mod.project(x, w, labels), expected)
        jobs = mod.front._gather(binding, labels) if d > 1 else None
        old = mod.project(x, w, labels, jobs)
        with mod.front.w3_routes(), mod.front.observe() as ops:
            tuned = mod.project(x, w, labels, jobs)
        assert torch.equal(tuned.view(torch.int16), old.view(torch.int16))
        assert ops.count("w3_up4") == int(k == 2048 and bits == 3 and d == 8)
        same(gb10.kernels.project(x, w, labels.flatten()), expected)
        if d > 1:
            same(old, expected)
        else:
            bad = labels.clone()
            bad[0, 1:6] = torch.tensor(
                [-1, 11, 1 << 32, -(1 << 63), (1 << 63) - 1], device=dev
            )
            y = mod.project(x, w, bad)
            same(y[[0, 6, 7]], expected[[0, 6, 7]])
            assert not y[1:6].view(torch.int16).any()
            with pytest.raises(ValueError):
                mod.project(x, w, labels.int())
            with pytest.raises(ValueError):
                mod.project(x, w, labels, labels)
            with pytest.raises(ValueError):
                mod.project(x, w, labels[:, :7])
            with pytest.raises(ValueError):
                mod.project(x, w, labels, out=y)
            with pytest.raises(ValueError):
                mod.project(
                    x,
                    w,
                    labels,
                    torch.zeros(8, 9, dtype=torch.int32, device=dev),
                    out=y[:, :4],
                )
    # Exercise repeated, sorted, partly occupied jobs alongside unrelated groups.
    counts = torch.tensor([1, 2, 3, 7, 8, 9, 15, 16, 17, 32, 129], device=dev)
    sequence = torch.repeat_interleave(torch.arange(len(counts), device=dev), counts)
    _, plan = gb10.kernels.schedule(sequence)
    x = torch.randn(len(sequence), k, device=dev, dtype=torch.bfloat16)
    with mod.front.observe() as calls:
        result = gb10.kernels.grouped(x, w, plan)
    assert (f"w{bits}_up" if k == 2048 else f"w{bits}_down") in calls
    same(
        result,
        torch.nn.functional.grouped_mm(
            x, gold.transpose(1, 2), offs=plan[0][: len(gold)]
        ),
    )


@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
@pytest.mark.parametrize("bits", [2, 3])
def test_sorted_long_tail(gb10, same, m, k, bits):
    """Exercise two sparse jobs across the old limit and the very last slot."""
    mod, w, gold = prepare(gb10, m, k, bits)
    n = 32768 * 8
    dev = w.low.device
    sentinel = [0, n - 4]
    rows = [65535, 65536, n - 3, n - 2, n - 1]
    jobs = torch.tensor(
        [[1, *rows[:2], *([-1] * 6)], [4, *rows[2:], *([-1] * 5)]],
        device=dev,
        dtype=torch.int32,
    )
    x = torch.empty(n, k, device=dev, dtype=torch.bfloat16)
    x[rows] = torch.randn(len(rows), k, device=dev, dtype=x.dtype)
    x[0] = 0  # padded columns may read the first row
    y = x.new_empty(n, m)
    y[sentinel] = 83
    mod.project(x, w, jobs[:, 0], jobs, out=y)
    expected = torch.cat([x[rows[:2]] @ gold[1].T, x[rows[2:]] @ gold[4].T])
    same(y[rows], expected)
    assert (y[sentinel] == 83).all()
    with pytest.raises(ValueError, match="sorted cyclic output"):
        mod.project(x, w, jobs[:, 0], jobs, out=y[:1].expand(n + 1, -1))


@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
@pytest.mark.parametrize("bits", [2, 3])
def test_replay_different_labels(gb10, same, m, k, bits):
    mod, w, gold = prepare(gb10, m, k, bits)
    dev = w.low.device
    binding = mod.front.qualify(dev)
    ids = torch.arange(8, device=dev).repeat(4, 1)
    x = torch.randn((4 if k == 2048 else 32, k), device=dev, dtype=torch.bfloat16)
    stream = torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream())

    def compute():
        return mod.project(x, w, ids, mod.front._gather(binding, ids))

    with torch.cuda.stream(stream):
        compute()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    # Mirror target.Block's private, prequalified capture. Arbitrary external
    # CUDA graphs must still be rejected, even for a supported device.
    capture = mod.checks._CAPTURING
    assert not capture.get()
    with torch.cuda.graph(graph, stream=stream):
        assert not mod.checks.supported(dev)
        with pytest.raises(ValueError, match="cyclic W3"):
            compute()
        mark = capture.set(True)
        try:
            result = compute()
        finally:
            capture.reset(mark)
        assert not mod.checks.supported(dev)
    assert not capture.get()
    for _ in range(3):
        x.normal_()
        ids.copy_(
            torch.stack([torch.randperm(len(gold), device=dev)[:8] for _ in range(4)])
        )
        result.fill_(float("nan"))
        graph.replay()
        v = x.repeat_interleave(8, 0) if k == 2048 else x
        want = torch.bmm(gold[ids.flatten()], v[:, :, None]).squeeze(-1)
        same(result, want)


def test_w2_disallows_ambiguous_layouts(kernel, monkeypatch):
    mod = import_module(kernel.__name__ + ".w3")
    monkeypatch.setattr(mod.checks, "supported", lambda d: True)
    w = kernel.trellis.Expert((1, 1024, 2048), 2, 128, "meta", cyclic=True)
    w.rust_w3 = True
    with pytest.raises(ValueError):
        mod.transform(w, allow_w2=True)
    assert not getattr(w, "fragment_words", False)
    w.rust_w3 = False
    w.high = torch.empty((1,), dtype=torch.int16, device="meta")
    with pytest.raises(ValueError):
        mod.transform(w, allow_w2=True)
    assert not getattr(w, "fragment_words", False)
    for b, g, ring, active in (
        (3, 128, True, True),
        (2, 64, True, True),
        (2, 128, False, True),
        (2, 128, True, 1),
    ):
        with pytest.raises(ValueError, match="Rust W2"):
            mod.checks.qualify(
                torch.device("meta"),
                b,
                g,
                fragments=True,
                trellis=True,
                cyclic=ring,
                rust_w2=active,
            )


def test_w2_every_transition(gb10, same):
    """All 256 addresses at both word boundaries in every lane."""
    mod = import_module(gb10.__name__ + ".w3")
    dev = torch.device("cuda", torch.cuda.current_device())
    w = gb10.trellis.Expert((1, 1024, 2048), 2, 128, dev, cyclic=True)
    # Steps are consecutive groups of four paths. Along each 16-step
    # path, even positions contain the current nibble, odd the prior one.
    addr = torch.arange(1024, dtype=torch.int16, device=dev) % 256
    p, q = addr >> 4, addr & 15
    pairs = w.low.view(1024, -1, 8, 2)
    pairs[..., 0] = (p * 0x1111)[:, None, None]
    pairs[..., 1] = (q * 0x1111)[:, None, None]
    w.scale.fill_(1)
    w.column.fill_(1)
    w.bias[:, 0] = torch.arange(256, device=dev)
    w.bias[:, 1] = -w.bias[:, 0]
    gold = w.reference()
    mod.transform(w, allow_w2=True)
    actual = mod.audit_weights(w)
    same(actual, gold)
    for j in (0, 8):
        same(
            actual[0].view(1024, -1, 16, 4, 2)[:, :, j, :, 0],
            addr.bfloat16()[:, None, None].expand(1024, 16, 4),
        )
    with pytest.raises(ValueError):
        mod.project(
            torch.randn(1, 4096, dtype=torch.bfloat16, device=dev)[:, ::2],
            w,
            torch.zeros(8, dtype=torch.int64, device=dev),
        )


@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
@pytest.mark.parametrize("bits", [2, 3])
def test_device_job_padding(gb10, same, m, k, bits):
    # Every run length that changes a reduction, plus full and partial MMA tiles.
    mod, w, gold = prepare(gb10, m, k, bits, n=17)
    device = w.low.device
    counts = torch.tensor(
        [1, 2, 7, 8, 9, 15, 16, 17, 32, 33, 64, 65, 80, 81, 127, 129, 1], device=device
    )
    labels = torch.repeat_interleave(torch.arange(len(counts), device=device), counts)
    checks = []
    _, plan = gb10.kernels._device_schedule(labels, checks)
    offsets, lists, sizes, *_ = plan
    for i in range(6):
        assert (lists[i][: sizes[i]] < 0).any()
    x = torch.randn((len(labels), k), device=device, dtype=gold.dtype)
    expected = torch.nn.functional.grouped_mm(
        x, gold.transpose(1, 2), offs=offsets[: len(counts)]
    )
    same(gb10.kernels.grouped(x, w, plan), expected)
    mod.front._check_pending(checks)
    jobs = torch.full((2 * sizes[1], 9), 42, device=device, dtype=torch.int32)
    gb10.kernels._blocks8[(jobs.size(0),)](offsets, lists[1], jobs, num_warps=1)
    empty = (lists[1][: sizes[1]] < 0).repeat_interleave(2)
    assert torch.all(jobs[empty] == -1)
