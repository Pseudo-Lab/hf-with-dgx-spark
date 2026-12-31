"""Bitwise checks for CUDA Rust expert dispatch at prefill boundaries."""

import pytest
import torch
import torch.nn.functional as F


def random(*shape):
    return torch.randn(shape, dtype=torch.bfloat16, device="cuda")


@pytest.fixture
def binding(gb10):
    device = torch.device("cuda", torch.cuda.current_device())
    before = torch.cuda.get_rng_state()
    driver = gb10.front.qualify(device)
    assert driver is not None and gb10.front.qualify(device) is driver
    assert torch.equal(before, torch.cuda.get_rng_state())
    return driver


@pytest.mark.parametrize("shape", [(1,), (1, 0), (1, 12), (2, 13), (1, 32769)])
def test_scoped_dispatch(kernel, shape):
    api = kernel.front
    marker = object()
    assert api._ACTIVE.get() is None
    with api.observe() as outer, api.active(marker, torch.empty(1, 13)):
        assert api._ACTIVE.get() is marker
        with api.active(marker, torch.empty(shape)):
            assert api._ACTIVE.get() is None
        with api.observe(prior=True) as off, api.active(marker, torch.empty(1, 13)):
            assert api._ACTIVE.get() is None
            assert off == []
        api._hit("active")
        assert outer == ["active"]
    with pytest.raises(RuntimeError), api.active(marker, torch.empty(1, 32768)):
        assert api._ACTIVE.get() is marker
        raise RuntimeError
    assert api._ACTIVE.get() is None and api._WATCH.get() is None


@pytest.mark.parametrize("n", [13, 17, 127, 128, 511, 847, 2049, 8192, 8193, 32768])
def test_round_trip_and_reduce(gb10, binding, n, same):
    from transformers.integrations.moe import _unsort

    api = gb10.front
    x = random(n, 2048)
    p = torch.randperm(n * 8, device="cuda")
    sorted_x, inv = api._fanout(binding, x, p)
    same(sorted_x, x[p // 8])
    same(inv[p], torch.arange(n * 8, dtype=inv.dtype, device=p.device))
    del sorted_x, x
    y = random(n * 8, 2048)
    gate = random(n, 8)
    # Adjacent-slot, sequential and pairwise trees give different answers.
    # Include negative zero, ties and very different product scales.
    y[::13] *= 2**40
    y[inv[:8].long()] = -0.0
    gate[0] = 1
    gate[1] = 1
    adversary = [2**34, 1, 3, 1, -(2**34), 2, -3, 2]
    for i, v in enumerate(adversary):
        y[inv[8 + i].long()] = float(v)
    result = api._reduce(binding, y, gate, inv)
    expected = (_unsort(y, p).view(n, 8, 2048) * gate.unsqueeze(2)).sum(1)
    same(result, expected)


@pytest.mark.parametrize("n", [13, 20, 32, 81, 128, 511, 847, 4096, 8192])
def test_routed_projection(gb10, binding, n, same):
    api = gb10.front

    def weight(m, k):
        raw = random(16, m, k)
        raw[0, :, 0] = 2**28
        w = gb10.kernels.lossless.encode(raw)
        gb10.kernels.loss_frag.transform(w)
        return w, raw

    up, a = weight(1024, 2048)
    down, b = weight(2048, 512)
    x = random(n, 2048)
    ids = torch.rand(n, 16, device=x.device).topk(8, dim=1).indices
    gates = random(n, 8)
    order, plan = gb10.kernels.schedule(ids)

    def mat(y, w):
        return F.grouped_mm(y, w.transpose(1, 2), offs=plan[0][:16])

    u, v = mat(x[order // 8], a).chunk(2, -1)
    y = mat(F.silu(u) * v, b)
    z = torch.empty_like(y)
    z[order] = y
    expected = (z.view(n, 8, 2048) * gates.unsqueeze(-1)).sum(1)
    with api.observe() as hits, api.active(binding, ids[:, :1].view(1, -1)):
        observed = api.routed(x, ids, gates, up, down, F.silu)
    same(observed, expected)
    assert hits[-1:] == ["routed"]
    for index, label in enumerate(("mid_up", "mid_down", "wide_up"), 2):
        assert hits.count(label) == int(plan[2][index] > 0)
    assert api.routed(x, ids, gates, up, down, F.silu) is None
    unaligned = random(x.numel() + 1)[1:].view_as(x)
    with api.active(binding, ids.view(1, -1)):
        assert api.routed(unaligned, ids, gates, up, down, F.silu) is None


@pytest.mark.parametrize("n", [13, 64, 847, 8193, 32768])
def test_residual_join(gb10, n, same):
    x = random(1, n, 8192)
    y = random(1, n, 2048)
    weights = random(1, n, 4)
    with gb10.front.observe() as hits:
        result = gb10.front._inject(x, y, weights)
    same(result, x + (y.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2))
    assert hits == ["residual"]


@pytest.mark.parametrize(
    "width",
    [
        17,
        18,
        19,
        20,
        23,
        24,
        31,
        32,
        33,
        47,
        48,
        49,
        61,
        62,
        63,
        64,
        65,
        66,
        79,
        96,
        113,
        126,
        127,
        128,
    ],
)
def test_large_route_order(gb10, binding, width):
    # Include repeated lanes, a tail shorter than one warp, leaders in the
    # middle of a stripe, and jobs whose last slot is the last input.
    dev = torch.device("cuda", torch.cuda.current_device())
    patterns = [
        [[7] * 8 for _ in range(width)],
        [[255, 8 + (i // 9), 0, 7, 4, 3, 2, 1] for i in range(width)],
        [[(17 * i + 73 * j) % 256 for j in range(8)] for i in range(width)],
    ]
    for rows in patterns:
        expected = [[-1] * 9 for _ in range(8 * width)]
        for e in {v for row in rows for v in row}:
            slots = [
                i * 8 + j
                for i, row in enumerate(rows)
                for j, v in enumerate(row)
                if v == e
            ]
            for i in range(0, len(slots), 8):
                group = slots[i : i + 8]
                expected[group[0]][: 1 + len(group)] = [e, *group]
        labels = torch.tensor(rows, dtype=torch.long, device=dev)
        mapped = gb10.front._gather(binding, labels)
        assert mapped.dtype == torch.int32 and mapped.tolist() == expected
    with pytest.raises(ValueError):
        gb10.front._gather(binding, torch.zeros((129, 8), device=dev, dtype=torch.long))
    if width > 64:
        with pytest.raises(ValueError, match="live mask"):
            gb10.front._gather(binding, labels, labels.new_full((1,), -1))


def test_graph_observation_is_scoped(kernel, monkeypatch):
    f = kernel.front
    active = False
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: active)
    with f.observe(graph_only=True) as symbols:
        f._hit("tc_up")
        active = True
        f._hit("ph_up")
        f._hit("tc_down")
        active = False
        with f.observe() as eager:
            f._hit("tc_up")
        f._hit("ph_down")
    assert symbols == ["ph_up", "tc_down"]
    assert eager == ["tc_up"]
    assert f._WATCH.get() is None


def test_graph_observation_skips_prompt_work(gb10):
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    x = torch.ones(1, device="cuda")
    stream.wait_stream(torch.cuda.current_stream())
    with gb10.front.observe(graph_only=True) as seen:
        with torch.cuda.stream(stream):
            gb10.front._hit("warmup")
            x.add_(1)
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(graph, stream=stream):
            gb10.front._hit("target")
            x.add_(2)
        graph.replay()
        gb10.front._hit("replay")
    assert seen == ["target"]
    assert x.item() == 4
