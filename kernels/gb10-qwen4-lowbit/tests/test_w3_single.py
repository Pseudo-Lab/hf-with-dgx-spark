"""Check W3 down GEMVs separately from the tensor-core paths."""

from importlib import import_module

import pytest
import torch


def test_switch(kernel):
    import check_ptx

    front = kernel.front
    assert check_ptx.EXPECTED["gb10-qwen4-lowbit"]["w3_one_down"] == 9
    assert not front._W3_SINGLE_DOWN.get()
    with pytest.raises(ValueError), front.w3_single_down("yes"):
        pass
    with pytest.raises(ZeroDivisionError), front.w3_single_down():
        assert front._W3_SINGLE_DOWN.get()
        with front.w3_single_down(False):
            assert not front._W3_SINGLE_DOWN.get()
        assert front._W3_SINGLE_DOWN.get()
        raise ZeroDivisionError
    assert not front._W3_SINGLE_DOWN.get()


def weights(api, dev):
    w = api.trellis.Expert((256, 2048, 512), 3, 128, dev, cyclic=True)
    w.low.random_(-32768, 32768)
    w.high.random_(-32768, 32768)
    w.scale.uniform_(-0.125, 0.125)
    w.column.uniform_(0.25, 1.75)
    w.scale.view(torch.int16).flatten()[:8] = torch.tensor(
        [0, -32768, 1, -32767, 1023, -31745, 1024, -31744],
        device=dev,
        dtype=torch.int16,
    )
    return import_module(api.__name__ + ".w3").transform(w)


@pytest.mark.parametrize("prompts", [2, 8, 16])
def test_independent(gb10, same, prompts):
    # All positions are private. Two different prompts can route the
    # same expert but can never contribute to the same dot product.
    dev = torch.device("cuda", torch.cuda.current_device())
    api = gb10
    w = weights(api, dev)
    group = import_module(api.__name__ + ".prefill_group")
    sizes = tuple(13 + i for i in range(prompts))
    rows = [
        (torch.arange(8 * n, device=dev) + 256 - 8).remainder(256).view(n, 8)
        for n in sizes
    ]
    ids = torch.cat(rows, dim=0)
    order, plan = group.schedule(ids, sizes)
    n = ids.numel()
    assert plan[2][0] == n
    x = torch.randn((n, 512), device=dev, dtype=torch.bfloat16)
    x[0].zero_()
    x[-1] = -x[13]
    x[1].fill_(-0.0)
    gold = api.kernels.grouped(x, w, plan)
    ix = order.argsort()
    binding = api.front.qualify(dev)
    with api.front.active(binding, ids.view(1, -1)), api.front.w3_single_down():
        with api.front.observe() as before:
            same(api.kernels.grouped(x, w, plan), gold)
        assert not before
        ctx = api.front._PROMPTS.set(sizes)
        try:
            with api.front.observe() as calls:
                y = api.kernels.grouped(x, w, plan)
            assert calls == ["w3_one_down"]
            same(y, gold)
            # A contiguous, 4-byte-aligned tensor need not have the
            # 16-byte alignment required for the Rust vector read.
            unaligned = x.new_empty(n * 512 + 2)[2:].view_as(x).copy_(x)
            with api.front.observe() as tail:
                same(api.kernels.grouped(unaligned, w, plan), gold)
            assert not tail
        finally:
            api.front._PROMPTS.reset(ctx)
    if prompts == 2:
        dense = import_module(api.__name__ + ".tc_matrix").reference(w)
        ans = []
        start = 0
        for row in rows:
            sorted_ids, perm = row.flatten().sort()
            offs = torch.bincount(sorted_ids, minlength=256).cumsum(
                0, dtype=torch.int32
            )
            sub = x[ix[start : start + row.numel()]]
            answer = torch.nn.functional.grouped_mm(
                sub[perm], dense.transpose(1, 2), offs=offs
            )
            ans.append(answer[perm.argsort()])
            start += row.numel()
        same(y[ix], torch.cat(ans))


def test_sentinels(gb10, same):
    dev = torch.device("cuda", torch.cuda.current_device())
    w = weights(gb10, dev)
    front = gb10.front
    binding = front.qualify(dev)
    jobs = torch.tensor([256, -1, 511, 4351, -1], device=dev, dtype=torch.int32)
    positive = jobs[jobs >= 0].long()
    offs = torch.bincount(positive, minlength=4352).cumsum(0, dtype=torch.int32)
    x = torch.randn((3, 512), device=dev, dtype=torch.bfloat16)
    out = x.new_full((3, 2048), float("nan"))
    gold = torch.empty_like(out)
    k = gb10.kernels
    bits, g = k._format(w)
    k._single[(512, 3)](
        x,
        *k._args(w),
        offs,
        positive.int(),
        gold,
        2048,
        512,
        bits,
        g,
        4,
        num_warps=1,
        num_stages=1,
    )
    fn = binding[1]["w3_one_down"]

    def launch():
        front._launch(
            fn,
            32,
            128,
            x,
            w.low,
            w.high,
            w.scale,
            w.column,
            w.bias,
            offs,
            jobs,
            out,
            rows=5,
        )

    launch()
    same(out, gold)
    side = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.graph(graph, stream=side):
        launch()
    x.neg_()
    jobs.copy_(jobs.flip(0))
    out.fill_(float("nan"))
    graph.replay()
    k._single[(512, 3)](
        x,
        *k._args(w),
        offs,
        positive.int(),
        gold,
        2048,
        512,
        bits,
        g,
        4,
        num_warps=1,
        num_stages=1,
    )
    same(out, gold)
