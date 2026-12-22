"""W3 shared activation tiles over private sorted prompt plans."""

from copy import deepcopy
from importlib import import_module

import check_ptx
import packed_prefill_check as check
import pytest
import torch


def test_contract(kernel):
    names = kernel.front._STAGED_WARPS
    assert names.keys() == check.STAGED_OPS
    assert all(n == 8 for n in names.values())
    expected = check_ptx.EXPECTED["gb10-qwen4-lowbit"]
    assert all(expected[name] == 9 for name in names)
    with pytest.raises(ValueError), kernel.front._staged_prefill(True):
        pass
    assert kernel.front._STAGED.get() is None
    for anchor in check.prior(check.OUT).values():
        a = anchor["B"]
        b = deepcopy(a)
        b["ops"] = {
            (name if name == "w3_one_up" else name.replace("w3_", "w3_staged_")): n
            for name, n in a["ops"].items()
        }
        b["ops"].update(w3_staged_short_up=23, w3_staged_short_down=23)
        check.staged_case(a, b, anchor)
        for field in ("ids", "raw", "scores", "timed", "cache"):
            bad = deepcopy(b)
            bad["trace"][field] = "wrong"
            with pytest.raises(ValueError):
                check.staged_case(a, bad, anchor)
        for name in b["ops"]:
            bad = deepcopy(b)
            bad["ops"][name] -= 1
            with pytest.raises(ValueError):
                check.staged_case(a, bad, anchor)


SIDES = [(1024, 2048), (2048, 512)]


def prepare(api, m, k):
    dev = torch.device("cuda", torch.cuda.current_device())
    w = api.trellis.Expert((256, m, k), 3, 128, dev, cyclic=True)
    w.low.random_(-32768, 32768)
    w.high.random_(-32768, 32768)
    w.scale.uniform_(-0.125, 0.125)
    w.column.uniform_(-1.75, 1.75)
    for t in (w.scale, w.column):
        t.view(torch.int16).reshape(256, -1)[:, :10] = torch.tensor(
            [0, -32768, 1, -32767, 1023, -31745, 1024, -31744, 31743, -1025],
            device=dev,
            dtype=torch.int16,
        )
    w3 = import_module(api.__name__ + ".w3")
    w = w3.transform(w)
    cols = w3.ColumnPlan([w])
    assert cols.nbytes == 2 * 256 * k
    return dev, w, cols, api.front.qualify(dev)


def activations(n, k, dev):
    x = torch.randn((n, k), device=dev, dtype=torch.bfloat16)
    x[0].zero_()
    x[1].fill_(-0.0)
    x[2].fill_(torch.finfo(torch.bfloat16).tiny)
    x[-1] = -x[3]
    return x


@pytest.mark.parametrize("m,k", SIDES)
def test_small_dispatch(gb10, same, m, k):
    # One job of each kind and padding, for focused Compute Sanitizer runs.
    dev, w, cols, binding = prepare(gb10, m, k)
    ids = torch.tensor([0] * 15 + [127] * 27 + [255] * 49, device=dev)
    _, (offsets, jobs, sizes, mid, long) = gb10.kernels.schedule(ids)
    # For the up projection the last 49 rows would normally use two
    # medium tiles. The seed here deliberately uses a pooled long item.
    sizes = [0, 2, 2, 2, 2, 2, ids.numel(), 49]
    for plane, e in enumerate((0, 0, 127, 127, 255, 255)):
        jobs[plane][0] = e
        jobs[plane][1] = -1
    plan = (offsets, jobs, sizes, mid, long)
    x = activations(ids.numel(), k, dev)
    front = gb10.front
    with front.active(binding, ids[None]):
        gold = gb10.kernels.grouped(x, w, plan)
        with front._staged_prefill(cols), front.observe() as calls:
            y = gb10.kernels.grouped(x, w, plan)
        suffix = "up" if k == 2048 else "down"
        assert calls == [
            f"w3_staged_{size}_{suffix}" for size in ("short", "mid", "long")
        ]
        same(y, gold)


@pytest.mark.parametrize("m,k", SIDES)
def test_boundaries_and_graph(gb10, same, m, k):
    dev, w, cols, binding = prepare(gb10, m, k)
    # Exercise every cut, partial, full and multi-tile runs. No singleton
    # so every output element must have been written by staged_prefill.
    counts = [2, 7, 8, 9, 16, 17, 31, 32, 33, 63, 64, 65, 79, 80, 81, 128, 129]
    ids = torch.tensor([e for e, n in enumerate(counts) for _ in range(n)], device=dev)
    _, plan = gb10.kernels.schedule(ids)
    x = activations(len(ids), k, dev)
    legacy = gb10.kernels.grouped(x, w, plan)
    front = gb10.front
    with front.active(binding, ids[None]):
        same(gb10.kernels.grouped(x, w, plan), legacy)
        with front._staged_prefill(cols):
            same(gb10.kernels.grouped(x, w, plan), legacy)
            tail = x.new_empty(x.numel() + 2)[2:].view_as(x).copy_(x)
            with front.observe() as hits:
                same(gb10.kernels.grouped(tail, w, plan), legacy)
            assert hits and not set(hits).intersection(front._STAGED_WARPS)
            stream = torch.cuda.Stream(device=dev)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                gb10.kernels.grouped(x, w, plan)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                y = gb10.kernels.grouped(x, w, plan)
            for shift in (0, 239):
                if shift:
                    _, changed = gb10.kernels.schedule(ids + shift)
                    assert changed[2:] == plan[2:]
                    plan[0].copy_(changed[0])
                    for i, n in enumerate(plan[2][:6]):
                        plan[1][i][:n].copy_(changed[1][i][:n])
                    x.neg_()
                with front.packed_prefill(False):
                    expected = gb10.kernels.grouped(x, w, plan)
                graph.replay()
                same(y, expected)
        assert front._STAGED.get() is None
    cols.columns[w].neg_()
    with pytest.raises(ValueError), front._staged_prefill(cols):
        pass


@pytest.mark.parametrize("m,k", SIDES)
def test_local_runs(gb10, same, m, k):
    dev, w, cols, binding = prepare(gb10, m, k)
    lengths = (13, 16, 17, 32, 33, 64, 81, 31) * 2
    group = import_module(gb10.__name__ + ".prefill_group")
    # Overlap orders and experts. Request 16 exercises bit 20.
    ids = torch.cat(
        [
            (torch.arange(8, device=dev) + i % 2).expand(n, -1)
            for i, n in enumerate(lengths)
        ]
    )
    _, plan = group.schedule(ids, lengths)
    x = activations(ids.numel(), k, dev)
    with gb10.front.active(binding, ids.reshape(1, -1)):
        gold = gb10.kernels.grouped(x, w, plan)
        with gb10.front._staged_prefill(cols):
            same(gb10.kernels.grouped(x, w, plan), gold)


@pytest.mark.parametrize("m,k", SIDES)
def test_final_tile(gb10, same, m, k):
    dev, w, cols, binding = prepare(gb10, m, k)
    n = 32768
    offsets = torch.zeros(256, device=dev, dtype=torch.int32)
    offsets[255] = n
    job = torch.tensor(
        [255 | (255 << 8) | (1 << 21), -1], dtype=torch.int32, device=dev
    )
    sizes = [0, 0, 0, 0, 2, 2, n, n]
    plan = (offsets, (job,) * 6, sizes, 32, 64)
    x = activations(n, k, dev)
    ids = torch.arange(13, device=dev)[None]
    with gb10.front.active(binding, ids):
        gold = gb10.kernels.grouped(x, w, plan, clear=True)
        assert gold[:-64].count_nonzero().item() == 0
        assert gold[-64:].count_nonzero().item() > 0
        with gb10.front._staged_prefill(cols):
            same(gb10.kernels.grouped(x, w, plan, clear=True), gold)


@pytest.mark.parametrize("m,k", SIDES)
@pytest.mark.parametrize("n", [8193, 32768])
def test_complete_long_projection(gb10, same, m, k, n):
    # Two fully subscribed experts reach both sides of the high tile
    # bit. Include expert 255 and the short/medium boundaries as well.
    dev, w, cols, binding = prepare(gb10, m, k)
    ids = torch.arange(n, device=dev, dtype=torch.long).view(-1, 1)
    labels = torch.cat(
        (
            torch.zeros_like(ids),
            torch.full_like(ids, 255),
            20 + (ids * 6 + torch.arange(6, device=dev)) % 230,
        ),
        dim=1,
    )
    for e, count in enumerate((1, 2, 16, 17, 32, 33, 64, 80, 81), start=1):
        begin = e * 100
        labels[begin : begin + count, 3] = e
    _, plan = gb10.kernels._extended_schedule(labels)
    x = activations(n * 8, k, dev)
    dense = gb10.kernels.unpack(w)
    ref = torch.nn.functional.grouped_mm(x, dense.transpose(1, 2), offs=plan[0])
    del dense
    assert torch.isfinite(ref).all()
    with (
        gb10.front.active(binding, ids.view(1, -1)),
        gb10.front._staged_prefill(cols),
        gb10.front.observe() as hits,
    ):
        out = gb10.kernels.grouped(x, w, plan)
    suffix = "up" if k == 2048 else "down"
    assert {key for key in hits if key.startswith("w3_staged_")} == {
        f"w3_staged_{size}_{suffix}" for size in ("short", "mid", "long")
    }
    same(out, ref)


def _fused_pair(api):
    from transformers.activations import SiLUActivation

    w3 = import_module(api.__name__ + ".w3")
    dev, up, _, binding = prepare(api, 1024, 2048)
    _, down, _, _ = prepare(api, 2048, 512)
    cols = w3.ColumnPlan([up, down])
    act = SiLUActivation().eval()
    codes = torch.arange(65536, device=dev).short().view(torch.bfloat16)
    return dev, binding, cols, up, down, act, act(codes)


def _routes(n, dev):
    # All lengths include one popular expert. Each column is a separate
    # route, so the seven threshold cases below never duplicate its ID.
    labels = torch.arange(248, 256, device=dev).repeat(n, 1)
    for j, count in enumerate((1, 2, 16, 17, 32, 33, 80)):
        labels[:count, j] = j
    order = torch.randperm(n, device=dev)
    return labels[order]


def test_fused_routes(gb10, same):
    dev, binding, cols, up, down, act, gate = _fused_pair(gb10)
    front = gb10.front
    # Covers all seven launches, including a singleton and both tails.
    n = 97
    x = activations(n, 2048, dev)
    labels = _routes(n, dev)
    weights = torch.randn((n, 8), device=dev).softmax(-1).bfloat16()
    index, plan = gb10.kernels.schedule(labels, checked=True)
    assert min(plan[2][:6]) > 0

    def routed(fn=act):
        return front.routed(x, labels, weights, up, down, fn)

    with front.active(binding, labels[:, 0][None]):
        with front._staged_prefill(cols):
            reference = routed()
        assert torch.isfinite(reference).all()
        with front._staged_prefill(cols, gate=gate), front.observe() as events:
            result = routed()
        same(result, reference)
        assert set(events) >= {
            "w3_fused_one_up",
            "w3_inverse",
            "routed",
            *(
                f"w3_fused_{size}_{side}"
                for size in ("short", "mid", "long")
                for side in ("up", "down")
            ),
        }
        assert not any(name.startswith("w3_staged_") for name in events)
        with pytest.raises(ValueError), front._staged_prefill(None, gate=gate):
            pass
        with pytest.raises(ValueError), front._staged_prefill(cols, gate=gate[:-1]):
            pass
        with front._staged_prefill(cols, gate=gate):
            for bad in (lambda x: x, torch.nn.SiLU(inplace=True)):
                with pytest.raises(ValueError, match="pointwise"):
                    routed(bad)
            with front._staged_prefill(cols), front.observe() as plain:
                same(routed(), reference)
            assert "w3_inverse" not in plain and "w3_staged_long_up" in plain
            assert front._GATE_TABLE.get() is gate
            with pytest.raises(ValueError):
                front._gate_up(binding, x, index.int(), plan, up, gate, act)
            with pytest.raises(ValueError):
                front._gate_up(binding, x, index, plan, down, gate, act)
        assert front._GATE_TABLE.get() is None

    with (
        front._staged_prefill(cols, gate=gate),
        front.prompt_routes(),
        front.observe() as hits,
    ):
        with front.active(binding, labels[:, 0][None]):
            same(routed(), reference)
            same(routed(), reference)
        assert hits.count("prompt_routes_128") == hits.count("w3_prompt_inverse") == 2
        assert "w3_inverse" not in hits and hits.count("job_transfer") == 1
        labels[0, 0] = -1
        with (
            pytest.raises(ValueError, match="expert"),
            front.active(binding, labels[:, 0][None]),
        ):
            routed()


@pytest.mark.parametrize("n", [13, 514, 8193, 17475])
def test_fused_gate_bits(gb10, same, n):
    dev, binding, cols, up, _, act, gate = _fused_pair(gb10)
    front = gb10.front
    x = activations(n, 2048, dev)
    ids = _routes(n, dev)
    if n > 8192:
        index, plan = gb10.kernels._extended_schedule(ids)
    else:
        index, plan = gb10.kernels.schedule(ids, checked=True)
    with front.active(binding, ids[:, 0][None]), front._staged_prefill(cols, gate=gate):
        # Compare before the down projection so cancellation cannot hide
        # an incorrect BF16 sign or an invalid row in the permutation.
        for trial in range(3 if n == 514 else 1):
            if trial == 1:
                x.normal_().mul_(torch.finfo(torch.bfloat16).tiny)
            elif trial == 2:
                x[0].fill_(float("inf"))
                x[1].fill_(float("nan"))
            z, inv = front._gate_up(binding, x, index, plan, up, gate, act)
            plain, order = front._fanout(binding, x, index)
            same(inv, order)
            with front._staged_prefill(cols):
                a, b = gb10.kernels.grouped(plain, up, plan).chunk(2, -1)
                same(z, act(a) * b)


def test_fused_prompt_groups(gb10, same):
    dev, binding, cols, up, _, act, gate = _fused_pair(gb10)
    group = import_module(gb10.__name__ + ".prefill_group")
    lengths = (13, 16, 17, 32, 33, 64, 81, 99) * 2
    n = sum(lengths)
    x = activations(n, 2048, dev)
    # Includes singletons in the final local run (bit 20).
    ids = torch.cat([_routes(size, dev) for size in lengths])
    index, plan = group.schedule(ids, lengths)
    with gb10.front.active(binding, ids[:, 0][None]):
        with gb10.front._staged_prefill(cols):
            plain, order = gb10.front._fanout(binding, x, index)
            a, b = gb10.kernels.grouped(plain, up, plan).chunk(2, -1)
            expected = act(a) * b
        with gb10.front._staged_prefill(cols, gate=gate):
            out, inv = gb10.front._gate_up(binding, x, index, plan, up, gate, act)
        same(inv, order)
        same(out, expected)
