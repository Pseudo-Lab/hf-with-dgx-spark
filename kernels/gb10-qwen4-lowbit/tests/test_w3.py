"""Check every W2/W3 operand, sorted prefill and replay with changing routes."""

from importlib import import_module

import check_ptx
import pytest
import torch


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


def prepare(gb10, m, k, bits, n=11, *, extend=False):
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
    if extend:
        full = gb10.trellis.Expert((256, m, k), bits, 128, dev, cyclic=True)
        for key in ("low", "high", "scale", "column"):
            tensor = getattr(full, key)
            tensor.zero_()
            tensor[:n].copy_(getattr(w, key))
            tensor[-1].copy_(getattr(w, key)[-1])
        w = full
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
@pytest.mark.parametrize("bits,vectors", [(2, False), (3, False), (3, True)])
def test_replay_different_labels(gb10, same, m, k, bits, vectors):
    mod, w, gold = prepare(gb10, m, k, bits)
    dev = w.low.device
    binding = mod.front.qualify(dev)
    ids = torch.arange(8, device=dev).repeat(4, 1)
    x = torch.randn((4 if k == 2048 else 32, k), device=dev, dtype=torch.bfloat16)
    stream = torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream())

    def compute():
        if vectors:
            if k == 2048:
                jobs, packed = mod.front._gather(binding, ids, activation=x)
            else:
                jobs, packed = mod.front._gather(binding, ids), vector_order(x)
            return mod.project(packed, w, ids, jobs, vectors=True)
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


def vector_order(x):
    return (
        x.view(torch.int32)
        .view(-1, 4, 4)
        .transpose(1, 2)
        .contiguous()
        .view(torch.bfloat16)
        .view_as(x)
    )


def test_vector_switch(kernel):
    front = kernel.front
    assert not front._W3_VECTORS.get()
    with front.w3_vectors():
        with front.w3_vectors(False):
            assert not front._W3_VECTORS.get()
        assert front._W3_VECTORS.get()
    assert not front._W3_VECTORS.get()
    with pytest.raises(ValueError), front.w3_vectors(1):
        pytest.fail("Unexpected integer switch")


@pytest.mark.parametrize("d", [2, 7, 8, 9, 16])
def test_vector_gather_and_silu(gb10, same, d):
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = gb10.front.qualify(dev)
    moe = import_module(gb10.__name__ + ".moe")
    labels = torch.arange(8, device=dev).repeat(d, 1)
    labels[1::2, 3:] += 70
    x = torch.randn((d, 2048), device=dev, dtype=torch.bfloat16)
    x[0, ::5] = -0.0
    expected = gb10.front._gather(binding, labels)
    got, vec = gb10.front._gather(binding, labels, activation=x)
    same(got, expected)
    same(vec, vector_order(x))
    same(vector_order(vec), x)
    z = torch.randn(d * 8, 1024, device=dev, dtype=x.dtype)
    z[0].fill_(-0.0)
    lut = torch.randn(65536, device=dev, dtype=x.dtype)
    y = torch.empty(d * 8, 512, device=dev, dtype=x.dtype)
    v = torch.empty_like(y)
    moe._activate[(d * 32,)](z, lut, y, num_warps=1)
    moe._activate[(d * 32,)](z, lut, v, VECTORS=True, num_warps=1)
    same(v, vector_order(y))


@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
def test_vector_projection(gb10, same, m, k):
    mod, w, gold = prepare(gb10, m, k, 3)
    dev = w.low.device
    binding = mod.front.qualify(dev)
    for n in range(2, 17):
        ids = torch.arange(8, device=dev).repeat(n, 1)
        if n not in (2, 9, 16):
            ids.copy_(
                torch.stack(
                    [torch.randperm(len(gold), device=dev)[:8] for _ in range(n)]
                )
            )
        x = torch.randn(n if k == 2048 else 8 * n, k, device=dev, dtype=torch.bfloat16)
        x[0, ::11] = -0.0
        a = x.repeat_interleave(8, 0) if k == 2048 else x
        jobs = mod.front._gather(binding, ids)
        old = mod.project(x, w, ids, jobs)
        v = vector_order(x)
        result = mod.project(v, w, ids, jobs, vectors=True)
        same(result, old)
        # Match the original one-token expert call (eight routes). A
        # separate F.linear per route changes the ATen reduction on GB10.
        reference = torch.cat(
            [
                torch.bmm(gold[ind], values[:, :, None]).squeeze(-1)
                for ind, values in zip(ids, a.split(8), strict=True)
            ]
        )
        same(result, reference)
    with pytest.raises(ValueError):
        mod.project(v, w, ids, vectors=True)
    with pytest.raises(ValueError):
        mod.project(v, w, ids, jobs, vectors=1)
    with pytest.raises(ValueError):
        mod.project(v, w, ids, jobs, out=result, vectors=True)
    with pytest.raises(ValueError):
        mod.project(v, w, ids, jobs[:, :8], vectors=True)
    unaligned = torch.empty(v.numel() + 2, device=dev, dtype=v.dtype)[2:].view_as(v)
    with pytest.raises(ValueError):
        mod.project(unaligned, w, ids, jobs, vectors=True)
    w.bias = torch.empty(w.bias.numel() + 2, device=dev, dtype=w.bias.dtype)[
        2:
    ].view_as(w.bias)
    with pytest.raises(ValueError):
        mod.project(v, w, ids, jobs, vectors=True)


def test_vector_bounds(gb10):
    mod, w, _ = prepare(gb10, 1024, 2048, 2)
    dev = w.low.device
    binding = mod.front.qualify(dev)
    ids = torch.arange(8, device=dev).repeat(17, 1)
    x = torch.empty(17, 2048, device=dev, dtype=torch.bfloat16)
    gather = mod.front._gather
    for labels, activation in (
        (ids, x),
        (ids[:8], x),
        (ids[:8], x[:8].float()),
        (ids[:8], x[:8].cpu()),
    ):
        with pytest.raises(ValueError):
            gather(binding, labels, activation=activation)
    jobs = gather(binding, ids[:8])
    with pytest.raises(ValueError):
        mod.project(x[:8], w, ids[:8], jobs, vectors=True)


def test_vector_tile_switch(kernel):
    front = kernel.front
    assert not front._W3_TILE_VECTORS.get()
    with front.w3_tile_vectors():
        with front.w3_tile_vectors(False):
            assert not front._W3_TILE_VECTORS.get()
        assert front._W3_TILE_VECTORS.get()
        assert not front._W3_VECTORS.get()
    assert not front._W3_TILE_VECTORS.get()
    with pytest.raises(ValueError), front.w3_tile_vectors(1):
        pass


@pytest.mark.parametrize(
    "m,k,column,reuse",
    [
        (1024, 2048, False, False),
        (1024, 2048, True, False),
        (1024, 2048, True, True),
        (2048, 512, False, False),
        (2048, 512, True, False),
    ],
)
def test_vector_tiles(gb10, same, m, k, column, reuse):
    # Keep the independent BF16 reconstruction small. Exercise every slot
    # boundary with a real 256-expert allocation and a high expert ID.
    mod, w, gold = prepare(gb10, m, k, 3, extend=True)
    dev = w.low.device
    binding = mod.front.qualify(dev)
    gather = mod.front._gather
    cols = mod.ColumnPlan([w]) if column else None
    for n in (17, 31, 32, 33, 64, 65, 127, 128):
        ids = torch.arange(8, device=dev).repeat(n, 1)
        ids[:, -1] = 255
        for j, cut in enumerate((1, 7, 8, 9, 15, 16, 17)):
            ids[cut:, j] = (ids[cut:, j] + 3) % 10
        x = torch.randn(n if k == 2048 else n * 8, k, dtype=torch.bfloat16, device=dev)
        x[0, ::7] = -0.0
        x[-1, ::4] *= 2**14
        v = vector_order(x)
        reference = mod.project(x, w, ids, gather(binding, ids)).view(n, 8, m)
        a = x.repeat_interleave(8, 0) if k == 2048 else x
        if n in (17, 32, 128):
            # Expert 255 is an exact copy of the last independently
            # reconstructed matrix. Keep all eight routes of one token.
            original = torch.where(ids == 255, len(gold) - 1, ids)
            serial = torch.cat(
                [
                    torch.bmm(gold[ind], values[:, :, None]).squeeze(-1)
                    for ind, values in zip(original, a.split(8), strict=True)
                ]
            )
            same(reference, serial.view_as(reference))
        for mask in (
            (None, -(1 << 63), -2, 0x5555555555555555, 0x1FF0, 0x1FFFF, 0)
            if n == 64
            else (None,)
        ):
            live = (
                None
                if mask is None
                else torch.tensor([mask], device=dev, dtype=torch.int64)
            )
            jobs = gather(binding, ids, live, tile=32)
            if k == 2048:
                planned, packed = gather(binding, ids, live, tile=32, activation=x)
                same(planned, jobs)
                same(packed, v)
            else:
                packed = v
            active = [i for i in range(n) if mask is None or mask & (1 << i)]
            with (
                mod.front._column_tiles(cols, reuse=reuse),
                mod.front.observe() as hits,
            ):
                for plan in (jobs, mod.front._compact(binding, jobs)):
                    actual = mod.project(packed, w, ids, plan, vectors=True).view_as(
                        reference
                    )
                    same(reference[active], actual[active])
            prefix = "w3_reuse" if reuse else "w3_column" if column else "w3_vector"
            assert hits.count(prefix + "_tiles_" + ("up" if k == 2048 else "down")) == 2
    assert mod.front._W3_COLUMNS.get() is None
    with pytest.raises(ValueError):
        mod.project(v, w, ids, gather(binding, ids), vectors=True)
    with pytest.raises(ValueError):
        mod.project(v, w, ids, jobs[:, :32].contiguous(), vectors=True)
    with pytest.raises(ValueError):
        mod.project(v, w, ids, jobs, vectors=1)
    with pytest.raises(ValueError):
        mod.project(v, w, ids, jobs, out=reference.view(-1, m), vectors=True)
    bad = x.new_empty(x.numel() + 2)[2:].view_as(x)
    with pytest.raises(ValueError):
        mod.project(bad, w, ids, jobs, vectors=True)
    if k == 2048:
        with pytest.raises(ValueError):
            gather(binding, ids, tile=32, activation=bad)
        with pytest.raises(ValueError):
            gather(
                binding,
                ids,
                torch.zeros(1, device=dev, dtype=torch.int64),
                tile=32,
                activation=x,
            )
    w.bias = w.bias.new_empty(w.bias.numel() + 2)[2:].view_as(w.bias)
    with pytest.raises(ValueError):
        mod.project(v, w, ids, jobs, vectors=True)


@pytest.mark.parametrize(
    "m,k,column,reuse",
    [
        (1024, 2048, False, False),
        (1024, 2048, True, False),
        (1024, 2048, True, True),
        (2048, 512, False, False),
        (2048, 512, True, False),
    ],
)
def test_replay_vector_tiles(gb10, same, m, k, column, reuse):
    mod, w, _ = prepare(gb10, m, k, 3, extend=True)
    dev = w.low.device
    binding = mod.front.qualify(dev)
    cols = mod.ColumnPlan([w]) if column else None
    n = 33
    labels = torch.arange(8, device=dev).repeat(n, 1)
    live = torch.full((1,), -1, dtype=torch.int64, device=dev)
    x = torch.randn(n, 2048, device=dev, dtype=torch.bfloat16)
    z = torch.randn(n * 8, 1024, device=dev, dtype=x.dtype)
    lut = torch.randn(65536, device=dev, dtype=x.dtype)
    moe = import_module(gb10.__name__ + ".moe")

    def run():
        jobs, packed = mod.front._gather(binding, labels, live, tile=32, activation=x)
        if k == 512:
            packed = x.new_empty((n * 8, 512))
            moe._activate[(n * 32,)](z, lut, packed, live, VECTORS=True, num_warps=1)
        with mod.front._column_tiles(cols, reuse=reuse):
            return mod.project(packed, w, labels, jobs, vectors=True), packed

    stream = torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    capture = mod.checks._CAPTURING
    assert not capture.get()
    with torch.cuda.graph(graph, stream=stream):
        mark = capture.set(True)
        try:
            out, packed = run()
        finally:
            capture.reset(mark)
    for turn, mask in enumerate((-1, 0x1FFFF, 0x155555555, 1 << 32, -2, 0)):
        x.normal_()
        z.normal_()
        if turn:
            labels.copy_(
                torch.stack([torch.randperm(11, device=dev)[:8] for _ in range(n)])
            )
        # Mutate each code plane separately between replays, never while
        # weights are in flight. An over-cached word must not survive.
        if turn in (1, 2, 3):
            for plane in (
                (w.low,) if turn == 1 else (w.high,) if turn == 2 else (w.low, w.high)
            ):
                plane.view(torch.int16).flatten()[:65536].bitwise_xor_(0x4924)
        live.fill_(mask)
        graph.replay()
        v = x
        if k == 512:
            v = torch.empty_like(packed)
            moe._activate[(n * 32,)](z, lut, v, live, num_warps=1)
        same(packed, vector_order(v))
        other = mod.front._gather(binding, labels, live, tile=32)
        expected = mod.project(v, w, labels, other)
        active = [i for i in range(n) if mask & (1 << i)]
        same(out.view(n, 8, m)[active], expected.view(n, 8, m)[active])


@pytest.mark.parametrize(
    "m,k,n,changed",
    [
        (1024, 2048, 2, 16),
        (2048, 512, 2, 11),
        (1024, 2048, 17, 187),
        (2048, 512, 17, 82),
    ],
)
def test_expert_reference_shape(gb10, same, m, k, n, changed):
    """Eight experts are one model call. Eight individual GEMVs are not equivalent."""
    torch.manual_seed(741)
    mod, w, gold = prepare(gb10, m, k, 3, extend=n == 17)
    dev = w.low.device
    binding = mod.front.qualify(dev)
    ids = torch.arange(8, device=dev).repeat(n, 1)
    if n == 17:
        ids[:, -1] = 255
        for j, cutoff in enumerate((1, 7, 8, 9, 15, 16, 17)):
            ids[cutoff:, j] = (ids[cutoff:, j] + 3) % 10
    x = torch.randn(n if k == 2048 else n * 8, k, device=dev, dtype=torch.bfloat16)
    if n == 17:
        x[0, ::7] = -0.0
        x[-1, ::4] *= 2**14
    else:
        x[0, ::11] = -0.0
    a = x.repeat_interleave(8, 0) if k == 2048 else x
    mapped = torch.where(ids == 255, len(gold) - 1, ids)
    expected = torch.cat(
        [
            torch.bmm(gold[idx], rows[:, :, None]).squeeze(-1)
            for idx, rows in zip(mapped, a.split(8), strict=True)
        ]
    )
    single = torch.cat(
        [
            torch.nn.functional.linear(value[None, :], gold[idx])
            for value, idx in zip(a, mapped.flatten().tolist(), strict=True)
        ]
    )
    assert (
        single.view(torch.int16) != expected.view(torch.int16)
    ).sum().item() == changed
    jobs = mod.front._gather(binding, ids)
    same(mod.project(x, w, ids, jobs), expected)
    if n == 17:
        jobs = mod.front._gather(binding, ids, tile=32)
    same(mod.project(vector_order(x), w, ids, jobs, vectors=True), expected)


@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
def test_column_factors(gb10, same, m, k):
    mod, w, _ = prepare(gb10, m, k, 3, extend=True)
    dev = w.low.device
    values = torch.tensor(
        [
            0,
            -32768,
            1,
            -32767,
            1023,
            -31745,
            1024,
            -31744,
            31743,
            -1025,
            15361,
            -17407,
            24576,
            -8192,
            1234,
            3277,
        ],
        device=dev,
        dtype=torch.int16,
    )
    for t in (w.bias, w.scale, w.column):
        t.view(torch.int16).view(-1, 16).copy_(values.expand(t.numel() // 16, -1))
    cols = mod.ColumnPlan([w])
    assert cols.nbytes == 256 * k * 2 and cols.ready()
    same(cols._transpose(cols.columns[w]), w.column)
    x = torch.randn(32 if k == 2048 else 256, k, device=dev, dtype=torch.bfloat16)
    ids = torch.arange(8, device=dev).repeat(32, 1)
    jobs = mod.front._gather(mod.front.qualify(dev), ids, tile=32)
    ref = mod.project(x, w, ids, jobs)
    assert torch.isfinite(ref).all()
    packed = vector_order(x)
    with mod.front._column_tiles(cols):
        same(mod.project(packed, w, ids, jobs, vectors=True), ref)
    # Also exercise the two-pass down path with extreme half values.
    for n in (2, 8):
        rows = n if k == 2048 else 8 * n
        jobs = mod.front._gather(mod.front.qualify(dev), ids[:n])
        expected = mod.project(x[:rows], w, ids[:n], jobs)
        with mod.front.narrow_experts(), mod.front._column_tiles(cols):
            same(mod.project(packed[:rows], w, ids[:n], jobs, vectors=True), expected)
    cols.columns[w].zero_()
    assert not cols.ready()
    with pytest.raises(ValueError):
        mod.ColumnPlan([w, w])
    for t in (w.bias, w.scale, w.column):
        t.flatten()[0] = float("inf")
        with pytest.raises(ValueError, match="finite FP16"):
            mod.ColumnPlan([w])
        t.flatten()[0] = 0.0


def test_single_part_dispatch(kernel, monkeypatch):
    from types import SimpleNamespace

    moe = import_module(kernel.__name__ + ".moe")
    w = kernel.trellis.Expert((3, 32, 512), 3, 128, "cpu", cyclic=True)
    w.rust_w3 = True
    op = SimpleNamespace(experts=SimpleNamespace(up=w, down=w))
    handle = object()

    def selected(op, x, tables, packed, *, binding=None):
        return binding

    monkeypatch.setattr(moe, "block", selected)

    def call(n, h=handle):
        return moe.independent(op, [torch.empty(n, 1, 2048)], None, h)

    assert call(8) == [None]
    with kernel.front.w3_vectors():
        for n in (2, 3, 7, 8):
            assert call(n) == [handle]
        assert call(1) == [None]
        assert call(8, None) == [None]
        with kernel.front.w3_vectors(False):
            assert call(8) == [None]
        op.experts.down = object()
        assert call(8) == [None]
    assert call(8) == [None]


def test_w3_column_reuse(kernel):
    f = kernel.front
    obj = object()
    for plan, flag in ((None, True), (obj, 1), (obj, None)):
        with pytest.raises(ValueError), f._column_tiles(plan, reuse=flag):
            pass
    with f._column_tiles(obj, reuse=True):
        assert f._W3_REUSE.get()
        with f._column_tiles(None):
            assert not f._W3_REUSE.get()
        assert f._W3_REUSE.get()
    assert not f._W3_REUSE.get() and f._W3_COLUMNS.get() is None


@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
def test_narrow_graph(gb10, same, m, k):
    mod, w, gold = prepare(gb10, m, k, 3, extend=True)
    dev = w.low.device
    binding = mod.front.qualify(dev)
    cols = mod.ColumnPlan([w])
    stream = torch.cuda.Stream(device=dev)
    for n in range(2, 9):
        labels = torch.arange(8, device=dev).repeat(n, 1)
        x = torch.randn(n if k == 2048 else 8 * n, k, dtype=torch.bfloat16, device=dev)

        def run(x=x, labels=labels):
            jobs = mod.front._gather(binding, labels)
            return mod.project(vector_order(x), w, labels, jobs, vectors=True)

        with mod.front.narrow_experts():
            with pytest.raises(ValueError, match="column factors"):
                run()
            with mod.front._column_tiles(cols):
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    run()
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with (
                    torch.cuda.graph(graph, stream=stream),
                    mod.front.observe(graph_only=True) as names,
                ):
                    capture = mod.checks._CAPTURING
                    mark = capture.set(True)
                    try:
                        out = run()
                    finally:
                        capture.reset(mark)
                assert names.count("w3_narrow_" + ("up" if k == 2048 else "down")) == 1
        for turn in range(3):
            if turn:
                labels.copy_(
                    torch.stack(
                        [torch.randperm(len(gold), device=dev)[:8] for _ in range(n)]
                    )
                )
                labels[:, 0] = 255
            x.normal_()
            x[0, ::7] = -0.0
            if turn == 2:
                x[-1, ::5] *= 2**10
            out.fill_(torch.nan)
            graph.replay()
            ind = torch.where(labels == 255, len(gold) - 1, labels)
            a = x.repeat_interleave(8, 0) if k == 2048 else x
            ref = torch.cat(
                [
                    torch.bmm(gold[idx], values[:, :, None]).squeeze(-1)
                    for idx, values in zip(ind, a.split(8), strict=True)
                ]
            )
            same(out, ref)
            same(out, mod.project(x, w, labels, mod.front._gather(binding, labels)))


@pytest.mark.parametrize("m,k", [(1024, 2048), (2048, 512)])
def test_broad_w3(gb10, same, m, k):
    """The private 65-word table must preserve every output bit and route slot."""
    mod, w, gold = prepare(gb10, m, k, 3, extend=True)
    routes = import_module(gb10.__name__ + ".ranked_routes")
    dev = w.low.device
    binding = mod.front.qualify(dev)
    cols = mod.ColumnPlan([w])
    for n in (256, 512, 1024):
        ids = torch.arange(8, device=dev).repeat(n, 1)
        x = torch.randn(n if k == 2048 else n * 8, k, dtype=torch.bfloat16, device=dev)

        def run(ids=ids, x=x):
            jobs, packed = routes._project(
                binding, ids, x if k == 2048 else None, expert_major=True, width=64
            )
            if k == 512:
                packed = vector_order(x)
            with mod.front._column_tiles(cols, reuse=True):
                return mod.project(packed, w, ids, jobs, vectors=True)

        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream), mod.front.observe() as hits:
            run()
        torch.cuda.current_stream().wait_stream(stream)
        assert hits.count("w3_broad_tiles_" + ("up" if k == 2048 else "down")) == 1
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            mark = mod.checks._CAPTURING.set(True)
            try:
                actual = run()
            finally:
                mod.checks._CAPTURING.reset(mark)
        cuts = (1, 9, 17, 25, 33, 49, 63, 64)
        for turn in range(3):
            x.normal_()
            x[0, ::7] = -0.0
            x[-1, ::4] *= 2**14
            ids.copy_(torch.arange(8, device=dev).expand_as(ids))
            if turn == 0:
                ids[:, -1] = 255
            elif turn == 1:
                for j, count in enumerate(cuts):
                    ids[count:, j] = 8 + j
            else:
                # Spread traffic across all experts and explicitly keep ID 255.
                ids.copy_((torch.arange(n * 8, device=dev).view(n, 8) * 17) % 256)
                ids[0, -1] = 255
            graph.replay()
            ordinary, _ = routes._project(binding, ids, None)
            vec = vector_order(x)
            with mod.front._column_tiles(cols):
                same(actual, mod.project(vec, w, ids, ordinary, vectors=True))
            if turn == 0:
                # Independent dense reference for first and last row.
                ind = torch.where(ids[0] == 255, len(gold) - 1, ids[0])
                for i in (0, n - 1):
                    v = x[i : i + 1].expand(8, k) if k == 2048 else x[i * 8 : i * 8 + 8]
                    want = torch.bmm(gold[ind], v[:, :, None]).squeeze(-1)
                    same(actual.view(n, 8, m)[i], want)

        jobs, _ = routes._project(binding, ids, None, expert_major=True, width=64)
        with pytest.raises(ValueError):
            mod.project(vec, w, ids, jobs, vectors=True)
        with mod.front._column_tiles(cols):
            for bad in (jobs[:-1], jobs[:, :64].contiguous(), jobs.long()):
                with pytest.raises(ValueError):
                    mod.project(vec, w, ids, bad, vectors=True)
            with pytest.raises(ValueError):
                mod.project(x, w, ids, jobs)
