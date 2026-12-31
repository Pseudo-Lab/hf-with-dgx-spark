"""Bit-exact causal commit, with disjoint storage and all tile boundaries."""

import importlib
from types import SimpleNamespace as NS

import check_ptx
import pytest
import torch


def module(api):
    return importlib.import_module(api.__name__ + ".linked_commit")


def test_commit_contract(kernel):
    tag = "linked_commit"
    p = [f".param .u64 .ptr .align 1 {tag}_param_{i}" for i in range(2)]
    p.append(".param .u64 linked_commit_param_2")
    header = ".version 9.0\n.target sm_121\n.address_size 64\n"
    src = header + f".visible .entry {tag}({', '.join(p)}) {{ret;}}\n"
    assert check_ptx.signatures(src) == {tag: 3}
    with pytest.raises(ValueError, match="integer control"):
        check_ptx.signatures(
            src.replace(p[-1], p[-1].replace(".u64 ", ".u64 .ptr .align 1 "))
        )
    m = module(kernel)
    assert m._separate([(32, 96), (0, 32)]) == ([32, 96], [0, 32])
    with pytest.raises(ValueError, match="Overlapping"):
        m._separate([(1, 33), (32, 96)])
    x = torch.zeros(1, 8192, 25, dtype=m.B)
    a = x[:, :, 3:12]
    assert m._ptr(a, a.device, m.PLE, m.B, 2, strided=True) == a.data_ptr()
    for bad in (a.contiguous(), x[:, :, 2:11:2], a.float(), x[:, :-1, :9]):
        with pytest.raises(ValueError):
            m._ptr(bad, a.device, m.PLE, m.B, 2, strided=True)
    assert not kernel.front._LINKED_COMMIT.get()
    with kernel.front.linked_commit():
        assert kernel.front._LINKED_COMMIT.get()
    assert not kernel.front._LINKED_COMMIT.get()


def synthetic(m):
    dev = torch.device("cuda", torch.cuda.current_device())

    def floats(*shape):
        return torch.randn(*shape, dtype=m.F, device=dev)

    def words(*shape):
        return torch.randint(-32768, 32768, shape, dtype=torch.int16, device=dev).view(
            m.B
        )

    width = 32
    state = floats(2, 30, *m.STATE)
    steps = floats(2, 30, *m.STEPS)
    state[..., 0, :8] = -0.0
    state[..., 1, 8:12] = 2.0**-130
    steps[..., 256] = 0.75
    steps[..., 0] = -0.0
    steps[..., 1] = 0.0
    steps[..., 128:136] = 1.0
    length = torch.full((31,), 901, dtype=m.I, device=dev)
    conv = words(30, *m.CONV)
    tail = words(10, *m.TAIL)
    groups = words(10, *m.GROUP)
    ids = torch.tensor([[51, 74]], dtype=m.I, device=dev)
    ple = words(*m.PLE)
    restored = NS(
        conv=words(31, 30, *m.CONV),
        tail=words(31, 10, *m.TAIL),
        key=words(31, 10, *m.KEY),
        ids=torch.arange(62, dtype=m.I, device=dev).view(31, 1, 2),
        ple=words(2, 1, 8192, 25),
        idx=(torch.arange(310, dtype=m.I, device=dev).view(31, 10, 1) * 8111) % 8192,
    )
    restored.idx[0, 1, 0] = 8191
    restored.idx[0, 2, 0] = 0

    def history(i, k=0):
        return (conv[i], ple, ids)[k]

    cache = NS(
        layers=[NS(cumulative_length_linear=length[i]) for i in range(30)],
        get_recurrent_state=lambda i: state[0, i],
        get_conv_state=history,
    )
    r = NS(
        device=dev,
        private=cache,
        stream=torch.cuda.current_stream(),
        coeff=dict.fromkeys(range(30)),
        position=length[30:],
        prefixes={i: NS(groups=groups[i], tail=tail[i]) for i in range(10)},
        rust_striped_k=False,
        capacity=32768,
    )
    pending = [(state[0, i], steps[0, i], state[1, i], steps[1, i]) for i in range(30)]
    snapshots = []
    for j in range(31):
        t, s = divmod(j, 16)
        undo = [(conv[i], restored.conv[j, i]) for i in range(30)]
        undo.extend(
            [(ple, restored.ple[t, :, :, s + 1 : s + 10]), (ids, restored.ids[j])]
        )
        for i in range(10):
            undo.extend(
                [
                    (groups[i], restored.key[j, i], restored.idx[j, i]),
                    (tail[i], restored.tail[j, i]),
                ]
            )
        snapshots.append(undo)
    block = NS(
        runner=r,
        width=width,
        stem=0,
        buffered=False,
        pending=pending,
        snapshots=snapshots,
    )
    return block, state, steps, (conv, tail, groups, ids, ple, length)


def test_prefixes(gb10, same):
    m = module(gb10)
    block, states, steps, live = synthetic(m)
    runner = block.runner
    plan = m._Plan(block)
    assert plan.ready(runner)
    initial = states[0].clone()
    # Both sides of each sixteen-row boundary and every intra-tile prefix.
    # Update the independent expected state once per row without contraction.
    for n in range(1, 33):
        tile, k = divmod(n - 1, 16)
        states[0].copy_(initial)
        if k == 0:
            expected = states[tile].clone()
        rec = steps[tile, :, k].unsqueeze(1)
        a = rec[..., :128, None]
        b = rec[..., None, 128:256]
        expected = expected * rec[..., 256, None, None] + a * b
        for x in live[:-1]:
            x.zero_()
        live[-1].fill_(901)
        plan.commit(block, runner, n)
        same(states[0], expected)
        same(live[-1], torch.full_like(live[-1], 901 - 32 + n))
        if n == 32:
            for x in live[:-1]:
                same(x, torch.zeros_like(x))
            continue
        for dst, src, *group in block.snapshots[n - 1]:
            if group:
                gold = torch.zeros_like(dst)
                gold.index_copy_(1, group[0], src)
                same(dst, gold)
            else:
                same(dst, src)
    torch.cuda.synchronize()


def test_guards(gb10):
    m = module(gb10)
    b, _, _, live = synthetic(m)
    r = b.runner
    plan = m._Plan(b)
    for bad in (1.0, True, 0, -1, 33):
        with pytest.raises(RuntimeError):
            plan.commit(b, r, bad)
    with torch.cuda.stream(torch.cuda.Stream()), pytest.raises(RuntimeError):
        plan.commit(b, r, 1)
    old = r.position
    r.position = old.clone()
    assert not plan.ready(r)
    r.position = old
    assert plan.ready(r)
    plan._tables[1].zero_()
    assert not plan.ready(r)
    with pytest.raises(RuntimeError):
        plan.commit(b, r, 1)
    b.snapshots[2][0] = (live[0][0], live[0][1])
    with pytest.raises(ValueError, match="aliases"):
        m._Plan(b)
    b.snapshots[2][0] = b.snapshots[2][1]
    with pytest.raises(ValueError, match="destinations"):
        m._Plan(b)
