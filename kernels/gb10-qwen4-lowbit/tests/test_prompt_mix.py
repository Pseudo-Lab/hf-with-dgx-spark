"""Bit comparisons around residual mixer tile and prompt boundaries."""

from importlib import import_module
from pathlib import Path

import pytest
import torch
from kernels import get_local_kernel


@pytest.fixture
def mix(gb10):
    device = torch.device("cuda", torch.cuda.current_device())
    att = get_local_kernel(
        Path(__file__).resolve().parents[2] / "gb10-qwen4-attention" / "build"
    )
    tables = att.tables.lookup(device)
    binding = gb10.front.qualify(device)
    assert binding is not None
    return import_module(gb10.__name__ + ".prompt_mix"), device, binding, att, tables


def _case(mix, same, n, inject):
    mod, dev, binding, att, tables = mix

    def value(*shape):
        return torch.randn(shape, device=dev, dtype=torch.bfloat16)

    w = value(8192, 256) * 0.053
    inner = value(1, n, 256)
    s = value(1, n, 8192)
    s[:, 0].fill_(-0.0)
    s[:, 1].mul_(2.0**-126)
    s[:, 2].mul_(2.0**-132)
    s[:, 3].mul_(2.0**90)
    s[:, 4, 2048:4096].copy_(-s[:, 4, :2048])
    s[:, 4, 6144:].copy_(-s[:, 4, 4096:6144])
    inner[:, 4].zero_()
    inner[:, 5].mul_(2.0**-125)
    inner[:, 6].mul_(2.0**80)
    inner[:, 7].fill_(-0.0)
    inner[:, -1].fill_(1.0)
    f = value(1, n, 4) if inject else None
    if inject:
        count = min(65536, n * 4)
        f.view(torch.int16).flatten()[:count].copy_(
            torch.arange(count, device=dev, dtype=torch.int32).short()
        )
    gate = torch.nn.functional.linear(inner, w)
    expected, expected_f = att.gates._combine(s, gate, f, tables)
    del gate
    out, actual_f = mod._run(binding, inner, w, s, f, tables)
    same(out, expected)
    if inject:
        same(actual_f, expected_f)
    else:
        assert actual_f is expected_f is None


@pytest.mark.parametrize("n", [256, 257, 514, 2048, 2049, 2177, 17475, 32768])
@pytest.mark.parametrize("inject", [False, True])
def test_mixer_tiles(mix, same, n, inject):
    _case(mix, same, n, inject)


def test_mixer_qualification(mix):
    from cuda.bindings import driver as cu

    mod, dev, _, att, _ = mix
    status, ctx = cu.cuCtxGetCurrent()
    assert status == cu.CUresult.CUDA_SUCCESS
    before = torch.cuda.get_rng_state()
    assert mod._probe(int(ctx), dev.index, att)
    assert torch.equal(before, torch.cuda.get_rng_state())


def test_mixer_guard(mix):
    mod, dev, binding, _, tables = mix

    def allocate(*s):
        return torch.empty(s, dtype=torch.bfloat16, device=dev)

    x = allocate(1, 256, 256)
    w = allocate(8192, 256)
    s = allocate(1, 256, 8192)
    f = allocate(1, 256, 4)
    misaligned = allocate(w.numel() + 1)[1:].view_as(w)
    for candidate in [
        (x[:, :255], w, s, f),
        (x, misaligned, s, f),
        (x, w.T, s, f),
        (x, w, s[:, :, :4096], f),
        (x, w, s, f.float()),
        (x, w, s, f[:, :, :3]),
    ]:
        with pytest.raises(ValueError):
            mod._run(binding, *candidate, tables)
    with pytest.raises(ValueError):
        mod._run(binding, x, w, s, f, (tables[0], tables[1][:-1], tables[2]))


@pytest.mark.parametrize("failure", [None, 0, 80, 81])
def test_scope_preserves_graph_guards(kernel, failure):
    from collections import Counter
    from contextlib import contextmanager
    from types import SimpleNamespace as NS

    prompt_mix = import_module(kernel.__name__ + ".prompt_mix")
    runner = NS()
    ops = [NS(forward=object()) for _ in range(81)]
    methods = tuple(op.forward for op in ops)
    active = Counter()

    @contextmanager
    def replace(op, fn, owner, calls):
        assert fn is prompt_mix._mix and runner is owner and calls is active
        i = ops.index(op)
        if i == failure:
            raise RuntimeError("load")
        op.forward = object()
        try:
            yield
        finally:
            op.forward = methods[i]

    runner.attention = NS(integration=NS(_replace=replace))
    tok = prompt_mix._PLAN.set((runner, tuple(ops), active))
    try:
        with prompt_mix.prefill(NS()):
            assert all(op.forward is tag for op, tag in zip(ops, methods, strict=True))
        for _ in range(2):
            try:
                with prompt_mix.prefill(runner):
                    assert all(
                        op.forward is not tag
                        for op, tag in zip(ops, methods, strict=True)
                    )
                    if failure == 81:
                        raise RuntimeError("forward")
            except RuntimeError:
                assert failure is not None
            else:
                assert failure is None
            assert all(op.forward is tag for op, tag in zip(ops, methods, strict=True))
    finally:
        prompt_mix._PLAN.reset(tok)
    assert prompt_mix._PLAN.get() is None
    with prompt_mix.prefill(runner):
        assert all(op.forward is tag for op, tag in zip(ops, methods, strict=True))


@pytest.mark.parametrize("taps", [(), (0, 1)])
@pytest.mark.parametrize("failure", [False, True])
def test_mixer_draft_taps(kernel, taps, failure, monkeypatch):
    """The fast mixer skips its old implementation, but never the outer taps."""
    from collections import Counter
    from contextlib import contextmanager
    from types import MethodType
    from types import SimpleNamespace as NS

    stream = import_module(kernel.__name__ + ".stream")
    mixer = import_module(kernel.__name__ + ".prompt_mix")

    @contextmanager
    def replace(layer, fn, *args):
        original = layer.forward
        layer.forward = MethodType(lambda self, x: fn(original, *args, x), layer)
        try:
            yield
        finally:
            layer.forward = original

    def stale(x):
        raise AssertionError("unexpected inner forward")

    layers = [NS(attn_hyper_connection=NS(forward=stale)) for _ in range(2)]
    last = NS(forward=stale)
    ops = [op.attn_hyper_connection for op in layers] + [last]
    runner = object.__new__(stream.Stream)
    runner.text = NS(layers=layers, hyper_connection_mixer=last)
    runner.attention = NS(integration=NS(_replace=replace))
    runner.predictor = NS(taps=taps, capacity=1)
    calls = Counter()

    def compute(original, owner, counts, x):
        assert original is stale and owner is runner and counts is calls
        counts["mix"] += 1
        return (x + 1,)

    def front(x, **kwargs):
        for layer in layers:
            x = layer.attn_hyper_connection.forward(x)[0]
        if failure:
            raise RuntimeError("interrupted prefill")
        return last.forward(x)[0]

    monkeypatch.setattr(mixer, "_mix", compute)
    runner._front = front
    token = mixer._PLAN.set((runner, tuple(ops), calls))
    try:
        x = torch.arange(4).view(1, 4, 1)
        if failure:
            with pytest.raises(RuntimeError, match="interrupted prefill"):
                runner._raw_inputs(x)
        else:
            out, used = runner._raw_inputs(x)
            assert torch.equal(out, x + 3) and calls == {"mix": 3}
            want = torch.cat((x + 1, x + 2), -1)[:, -2:] if taps else x + 2
            assert torch.equal(used, want)
        assert all(op.forward is stale for op in ops)
    finally:
        mixer._PLAN.reset(token)
