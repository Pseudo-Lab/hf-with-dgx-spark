"""All signs, exponents and mantissas, plus the two sparse-to-literal boundaries."""

import importlib

import pytest
import torch


@pytest.mark.parametrize("shuffle", [False, True])
def test_token_bits(gb10, same, shuffle):
    api = importlib.import_module(gb10.__name__ + ".embeddings")
    w = torch.arange(65536, device="cuda").to(torch.int16)
    if shuffle:
        w = w[torch.randperm(w.numel(), device="cuda")]
    x = w.view(torch.bfloat16).reshape(-1, 2048)
    t = api._Tokens(x)
    ids = torch.arange(len(x), device=x.device)
    same(t(ids), x)
    same(t(ids.reshape(8, 4).T), x.reshape(8, 4, -1).transpose(0, 1))
    same(t(ids[0]), x[0])
    same(t(ids[:0]), x[:0])
    same(t(torch.tensor([len(x), -1, 2**48], device="cuda")), torch.zeros_like(x[:3]))
    # Empty lists (primary codes only), short codes, raw bytes, byte and
    # word crossings, and bitwise repeatability of overlapping atomic ORs.
    x.fill_(2.0**-7)
    z = api._Tokens(x)
    assert z.tail.numel() == 1
    same(z(ids), x)
    x = x.view(torch.int16)
    x[::2, :127] = 0
    x[1::3, :41] = 113 << 7
    x[3::4, ::2] = 122 << 7
    x[3::8, ::3] = 123 << 7
    x[6::8, ::5] = 118 << 7
    x = x.view(torch.bfloat16)
    a = api._Tokens(x)
    b = api._Tokens(x)
    same(a(ids), x)
    for key, v in a.state_dict().items():
        same(v, b.state_dict()[key])


def test_all_scale_words(gb10, same):
    api = importlib.import_module(gb10.__name__ + ".embeddings")
    table = gb10.trellis.Table(65536, 3, "cuda")
    words = torch.arange(65536, device="cuda").to(torch.int16)
    table.scale.view(torch.int16).copy_(words)
    same(api._Grams(table)._scales(), table.scale)
    table.scale.view(torch.int16).copy_(words[torch.randperm(65536, device="cuda")])
    same(api._Grams(table)._scales(), table.scale)


def test_scale_limits_and_history(gb10, same):
    api = importlib.import_module(gb10.__name__ + ".embeddings")
    n = 512 * 9
    table = gb10.trellis.Table(n, 3, "cuda")
    table.weight.random_(-32768, 32768)
    table.high.random_(0, 256)
    table.scale.fill_(0.2)
    packed = api._Grams(table)
    same(packed._scales(), table.scale)
    assert packed.offsets.tolist() == [0] * 10
    for g, count in enumerate((0, 1, 31, 32, 33, 255, 511, 512, 0)):
        table.scale[g * 512 : g * 512 + count] = -0.0 if g % 2 else 0.78
    edge = torch.tensor([12725, 12726, 13733, 13734], dtype=torch.int16, device="cuda")
    table.scale[-8:-4].copy_(edge.view(torch.float16))
    table.scale[-4:].copy_(-edge.view(torch.float16))
    q = api._Grams(table)
    assert q.offsets.diff().tolist() == [0, 1, 31, 32, 512, 512, 512, 512, 4]
    same(q._scales(), table.scale)
    ids = torch.randperm(n, device="cuda").view(16, -1).T
    same(q(ids), table(ids))
    same(q(ids.flatten()[0]), table(ids.flatten()[0]))
    invalid = torch.tensor([-1, 2**63 - 1, n], device="cuda")
    same(q(invalid), table(invalid))
    same(q(ids[:0]), table(ids[:0]))
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        same(q(ids), table.reference(ids))
    torch.cuda.current_stream().wait_stream(s)


def test_table_guards(gb10):
    api = importlib.import_module(gb10.__name__ + ".embeddings")
    for x in (
        torch.empty(1, 2048),
        torch.empty(1, 2047, device="cuda"),
        torch.empty(1, 2049, device="cuda", dtype=torch.bfloat16)[:, 1:],
    ):
        with pytest.raises(ValueError):
            api._Tokens(x)
    for n, bits in ((1024, 2), (513, 3)):
        with pytest.raises(ValueError):
            api._Grams(gb10.trellis.Table(n, bits, "cuda"))
    v = torch.zeros((2, 2048), device="cuda", dtype=torch.bfloat16)
    t = api._Tokens(v)
    for idx in (
        torch.arange(2),
        torch.arange(2, device="cuda", dtype=torch.int32),
        torch.arange(1, device="cuda").expand(2**21),
    ):
        with pytest.raises(ValueError):
            t(idx)
    ids = torch.arange(2, device="cuda")
    with pytest.raises(ValueError):
        t.train()(ids)
    t.eval()
    t.offsets = torch.zeros_like(t.offsets)
    with pytest.raises(ValueError):
        t(ids)
