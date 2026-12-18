"""Independent selected payloads, grouped-mm bins, direct, gathered and replayed routes."""

from importlib import import_module

import pytest
import torch

import check_ptx


@pytest.mark.parametrize("side", ("up", "down"))
@pytest.mark.parametrize("part", ("", "tiles_", "one_", "short_", "mid_", "long_"))
def test_abi(part, side):
    name = f"mixed_{part}{side}"
    fields = [f".param .u64 .ptr .align 1 {name}_param_{i}" for i in range(12)]
    fields.append(f".param .u64 {name}_param_12")
    code = f".version 9.0\n.target sm_121\n.address_size 64\n.visible .entry {name}({', '.join(fields)}) {{ret;}}\n"
    assert check_ptx.signatures(code) == {name: 13}
    with pytest.raises(ValueError):
        check_ptx.signatures(
            code.replace(fields[-1], fields[-1].replace(".u64", ".u64 .ptr .align 1"))
        )


@pytest.mark.parametrize("span", (1, 2, 3, 31, 128, 255, 256))
def test_selection(kernel, span):
    mix = kernel.kernels.mixed
    bits = [3 if j % span == 0 else 4 for j in range(256)]
    low, high, lookup = mix.selection(bits)
    assert sorted(low + high) == list(range(256))
    assert [low[i] if i >= 0 else high[~i] for i in lookup] == list(range(256))
    assert [3 if i >= 0 else 4 for i in lookup] == bits
    assert len(set(lookup)) == 256
    for bad in (
        bits[:-1],
        bits + [4],
        bits[:-1] + [3.0],
        bits[:-1] + [2],
        bits[:-1] + [True],
    ):
        with pytest.raises(ValueError):
            mix.selection(bad)


def reference(x, labels, gold):
    states = x.repeat_interleave(8, dim=0) if gold.size(2) == 2048 else x
    return torch.cat(
        [
            torch.bmm(gold.index_select(0, row), z.unsqueeze(2)).squeeze(-1)
            for row, z in zip(labels, states.split(8), strict=True)
        ]
    )


def sample(api, m, k, same):
    dev = torch.device("cuda", torch.cuda.current_device())
    mix = api.kernels.mixed
    p = api.microscale.Expert((256, m, k), dev)
    p.low.random_(-(1 << 31), 1 << 31)
    w = api.trellis.Expert((256, m, k), 3, 128, dev, cyclic=True)
    w.low.random_(-32768, 32768)
    w.high.random_(-32768, 32768)
    w.scale.uniform_(-0.25, 0.25)
    w.scale.view(torch.int16)[:, 0, :4] = torch.tensor(
        [0, -32768, 1, -32767], device=dev, dtype=torch.int16
    )
    w.column.uniform_(0.25, 1.75)
    bits = [3 if i % 5 in (0, 3) else 4 for i in range(256)]
    bits[255] = 4
    choose = torch.tensor([b == 3 for b in bits], device=dev).view(256, 1, 1)
    gold = torch.where(choose, w.reference(), p.reference())
    mix.w3.transform(w)
    x = mix.select(w, p.low, bits)
    assert x.nbytes == x.three.nbytes + x.four.nbytes + 1024
    assert mix.select(w, p.low, [3] * 256) is w
    assert type(mix.select(w, p.low, [4] * 256)) is type(p)
    same(x.restore(), gold)
    ids = torch.tensor([254, 0, 1, 17, 255], device=dev)
    same(api.kernels.unpack(x, ids), gold[ids])
    return x, gold


@pytest.mark.parametrize("m,k", ((1024, 2048), (2048, 512)))
def test_mixed(gb10, same, m, k):
    dev = torch.device("cuda", torch.cuda.current_device())
    mix = gb10.kernels.mixed
    binding = gb10.front.qualify(dev)
    bank, gold = sample(gb10, m, k, same)
    part = "up" if k == 2048 else "down"

    def random(n):
        x = torch.randn(n, k, device=dev, dtype=torch.bfloat16)
        x[:, 3::47] = -0.0
        return x

    for width in (1, 2, 8, 16, 17, 32, 64, 128):
        ids = torch.arange(8, device=dev).repeat(width, 1)
        ids[:, 7] = 255
        for j, span in enumerate((1, 4, 8, 9, 16, 17, 32)):
            ids[span:, j] = (
                torch.arange(span, max(span, width), device=dev) * 7 + j
            ) % 238 + 8
        x = random(width if k == 2048 else width * 8)
        target = reference(x, ids, gold)
        same(gb10.kernels.project(x, bank, ids), target)
        jobs = gb10.front._gather(binding, ids) if width > 1 else None
        same(bank.project(x, ids, mapped=jobs), target)
        if width > 16:
            jobs = gb10.front._gather(binding, ids, tile=32)
            for job in (jobs, gb10.front._compact(binding, jobs)):
                with gb10.front.observe() as hits:
                    result = bank.project(x, ids, mapped=job)
                same(result, target)
                assert hits == [f"mixed_tiles_{part}"]
        if width == 1:
            wrong = ids.clone()
            wrong[0, :4] = torch.tensor([-1, 256, 1 << 32, -(1 << 63)], device=dev)
            safe = bank.project(x, wrong)
            assert not safe[:4].view(torch.int16).any()
            same(safe[4:], target[4:])
            with pytest.raises(ValueError):
                bank.project(x, ids.int())
    for counts in (
        [
            1,
            1,
            2,
            2,
            3,
            7,
            8,
            9,
            15,
            16,
            17,
            19,
            31,
            32,
            33,
            63,
            64,
            80,
            81,
            82,
            128,
            129,
        ],
        [512] * 64,
    ):
        rows = torch.repeat_interleave(
            torch.arange(len(counts), device=dev), torch.tensor(counts, device=dev)
        )
        _, plan = gb10.kernels.schedule(rows)
        x = random(len(rows))
        with gb10.front.observe() as hits:
            got = gb10.kernels.grouped(x, bank, plan)
        same(got, torch.nn.functional.grouped_mm(x, gold.transpose(1, 2), offs=plan[0]))
        if len(counts) < 64:
            assert set(hits) == {
                f"mixed_{z}_{part}" for z in ("one", "short", "mid", "long")
            }

    # Distinguish the slot in the private (prompt, expert) offsets from the
    # physical bank ID. In particular, pooled short jobs can cross 16 rows.
    lengths = [13, 32, 80, 81, 255] + [21] * 11
    labels = torch.stack(
        [
            torch.arange(8, device=dev).roll(j % 8)
            if j % 5
            else torch.arange(8, device=dev) * 31 + j % 31
            for j in range(sum(lengths))
        ]
    )
    data = random(labels.numel())
    expect = data.new_empty((labels.numel(), m))
    start = 0
    matrices = gold.transpose(1, 2)
    for local in labels.split(lengths):
        order, plan = gb10.kernels.schedule(local)
        pos = start + order
        expect[pos] = torch.nn.functional.grouped_mm(data[pos], matrices, offs=plan[0])
        start += local.numel()
    planner = import_module(gb10.__name__ + ".prefill_group")
    for cluster in (False, True):
        order, plan = planner.schedule(labels, lengths, cluster=cluster)
        same(bank.grouped(data[order], plan), expect[order])
    pending = []
    order, plan = gb10.kernels._device_schedule(labels, pending)
    computed = bank.grouped(data[order], plan)
    gb10.front._check_pending(pending)
    same(computed, torch.nn.functional.grouped_mm(data[order], matrices, offs=plan[0]))
    # A 512th tile uses a bit above the private prompt field. Exercise a
    # filtered schedule too, where all unassigned rows must be positive zero.
    labels = torch.arange(8, device=dev).repeat(32768, 1)
    _, plan = gb10.kernels._extended_schedule(labels)
    data = random(labels.numel())
    target = torch.nn.functional.grouped_mm(data, matrices[:8], offs=plan[0][:8])
    same(bank.grouped(data, plan), target)
    ends, jobs, sizes, mid, long = plan
    idx = 4 if k == 2048 else 5
    assert sizes[idx] == 4096
    jobs, sizes = list(jobs), list(sizes)
    jobs[idx] = jobs[idx][4095:4096].clone()
    sizes[idx] = 1
    got = bank.grouped(data, (ends, jobs, sizes, mid, long), clear=True)
    same(got[-64:], target[-64:])
    assert not got[:-64].view(torch.int16).any()
    del data, got, target

    ids = torch.arange(8, device=dev).repeat(40, 1)
    x = random(40 if k == 2048 else 320)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def run():
        return bank.project(x, ids, mapped=gb10.front._gather(binding, ids, tile=32))

    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    capture = mix.checks._CAPTURING
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        mark = capture.set(True)
        try:
            actual = run()
        finally:
            capture.reset(mark)
    for _ in range(3):
        x.normal_()
        ids.copy_(torch.stack([torch.randperm(256, device=dev)[:8] for _ in range(40)]))
        actual.fill_(float("nan"))
        graph.replay()
        same(actual, reference(x, ids, gold))
    before = bank.lookup
    bank.lookup = before.clone()
    with pytest.raises(ValueError):
        bank.check()
    bank.lookup = before
    bank.three.low = bank.three.low.clone()
    with pytest.raises(ValueError):
        bank.check()


@pytest.mark.parametrize("m,k", ((1024, 2048), (2048, 512)))
def test_mixed_guard(gb10, same, m, k):
    """Compact sanitizer case covering the first and last rows of each bank."""
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = gb10.front.qualify(dev)
    bank, gold = sample(gb10, m, k, same)
    for width in (1, 2, 17):
        ids = torch.tensor([0, 1, 2, 3, 4, 252, 253, 255], device=dev).repeat(width, 1)
        x = torch.randn(
            width if k == 2048 else width * 8, k, dtype=torch.bfloat16, device=dev
        )
        jobs = (
            None
            if width == 1
            else gb10.front._gather(binding, ids, tile=8 if width == 2 else 32)
        )
        same(bank.project(x, ids, mapped=jobs), reference(x, ids, gold))
    rows = torch.repeat_interleave(
        torch.tensor([0, 1, 2, 3, 4, 5, 253, 255], device=dev),
        torch.tensor([1, 1, 3, 3, 17, 17, 81, 81], device=dev),
    )
    _, plan = gb10.kernels.schedule(rows)
    x = torch.randn(len(rows), k, device=dev, dtype=torch.bfloat16)
    with gb10.front.observe() as seen:
        out = bank.grouped(x, plan)
    assert len(seen) == 4
    same(out, torch.nn.functional.grouped_mm(x, gold.transpose(1, 2), offs=plan[0]))
