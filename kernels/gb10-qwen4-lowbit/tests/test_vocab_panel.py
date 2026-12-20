"""Static owners, independent vocabulary decoding and live graph replay."""

import importlib
from types import SimpleNamespace as NS

import pytest
import torch


def test_prepare_context(kernel):
    f = kernel.front
    assert not f._PREPARED_VOCAB.get()
    for bad in (1, "yes", None):
        with pytest.raises(TypeError), f.linked_vocab128(prepared=bad):
            pytest.fail()
    with pytest.raises(ValueError), f.linked_vocab128(False, prepared=True):
        pytest.fail()
    with f.linked_vocab128(prepared=True):
        assert f._PREPARED_VOCAB.get()
        with f.linked_vocab128():
            assert not f._PREPARED_VOCAB.get()
        assert f._PREPARED_VOCAB.get()
    assert not f._PREPARED_VOCAB.get()
    target = importlib.import_module(kernel.__name__ + ".target")
    block = NS(_vocab_panel=object(), runner=NS(_vocab_panel=object()))
    with pytest.raises(RuntimeError, match="vocabulary"):
        target.Block.verify(block, None, None)


@pytest.mark.parametrize("bits", [4, 12])
def test_prepared_vocabulary(gb10, same, bits, monkeypatch):
    module = importlib.import_module(gb10.__name__ + ".vocab_panel")
    dense = importlib.import_module(gb10.__name__ + ".dense")
    device = torch.device("cuda", torch.cuda.current_device())
    binding = gb10.front.qualify(device)
    assert binding
    x = torch.randn(128, 2048, dtype=torch.bfloat16, device=device)
    x[0::32].zero_()
    x[1::32].fill_(-0.0)
    for i, e in enumerate((-122, 51, -132, -113), 2):
        x[i] *= 2.0**e
    # Four shards exercise a full and a partial independent decode.
    data = torch.randn(4, 2560, 2048, dtype=x.dtype, device=device)
    data[:, ::507].zero_()
    if bits == 12:
        data[1, ::17, ::128] = 2**22
        data[3, ::17, 1::128] = -(2**-27)
        w = gb10.lossless.encode(data)
        assert w.literals.numel()
    else:
        w = gb10.pack(data, 4, group=32, starts=1, steps=2)
    head = w.reference().reshape(-1, 2048)
    gb10.lanes.transform(w)
    op = dense.PackedLinear(w)
    with pytest.raises(ValueError):
        module.prepare(NS(model=NS(lm_head=op), device=device))
    panel = module._Prepared(binding, op, device)
    assert panel.nbytes == data.nbytes
    assert panel.ready(op)
    with pytest.raises(ValueError):
        panel.project(binding, dense.PackedLinear(w), x)
    for bad in (x[:32], x.float(), torch._neg_view(x), x.T.contiguous().T):
        with pytest.raises(ValueError):
            panel.project(binding, op, bad)

    def forbidden(*args, **kw):
        pytest.fail("Repeated weight decoding")

    monkeypatch.setattr(w, "reference", forbidden)
    monkeypatch.setattr(gb10.lanes, "restore", forbidden)

    def gold():
        return torch.cat([torch.nn.functional.linear(t, head) for t in x.split(1)])

    def run():
        return panel.project(binding, op, x)

    same(run(), gold())
    same(panel.project(binding, op, x[:, None]), gold()[:, None])
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
        with torch.cuda.graph(graph, stream=stream):
            actual = run()
        for _ in range(3):
            x.copy_(x.flip(0).roll(7, dims=0))
            actual.fill_(float("nan"))
            graph.replay()
            same(actual, gold())
    torch.cuda.current_stream().wait_stream(stream)
    panel.buffer[2].zero_()
    assert not panel.ready(op)
    with pytest.raises(ValueError):
        run()
