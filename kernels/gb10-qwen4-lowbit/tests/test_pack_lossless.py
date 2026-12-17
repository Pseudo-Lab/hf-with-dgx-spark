"""Bitwise equality of both the encoder's physical layout and its reconstruction."""

import importlib
from types import SimpleNamespace

import pytest
import torch

import generate
import lossless_import_bits as representation


@pytest.mark.parametrize("direct", [None, "mmap", "pread"])
@pytest.mark.parametrize("rust", [False, True])
def test_profile(direct, rust):
    a = SimpleNamespace(
        root="local",
        cached=None,
        profile="lossless-plus",
        rust_pack=rust,
        direct_read=direct,
    )
    api = SimpleNamespace(
        load_lossless=lambda root, *, dense, rust_pack=False, direct_read=None: (
            root,
            dense,
            rust_pack,
            direct_read,
        )
    )
    assert generate.prepare(api, a) == ("local", "extended", rust, direct)
    if rust or direct:
        for a.cached, a.profile in ((None, "channel4"), ("cache", "lossless-plus")):
            with pytest.raises(ValueError, match="lossless-plus"):
                generate.prepare(api, a)


@pytest.mark.parametrize(
    "field,bad",
    [
        ("rust_pack", 1),
        ("rust_pack", None),
        ("direct_read", "disk"),
        ("direct_read", False),
    ],
)
def test_reject_options_before_cuda(kernel, field, bad):
    with pytest.raises(ValueError, match="direct_read"):
        kernel.load_lossless(None, **{field: bad})


def compare(gb10, same, parts):
    raw = torch.cat(parts).view(-1, 1, 128)
    ref = gb10.lossless.Verbatim(raw.shape, raw.device).fill(parts)
    result = gb10.lossless.Verbatim(raw.shape, raw.device).fill(parts, rust_pack=True)
    for k in ("low", "high", "tags", "literals"):
        same(getattr(ref, k), getattr(result, k))
    same(raw, result.reference())
    assert ref.nbytes == result.nbytes
    return result


@pytest.mark.parametrize("n", [0, 1, 2])
def test_strided_word_view(same, n):
    x = torch.arange(8, dtype=torch.int32)[1 : 1 + 3 * n : 3]
    assert x.stride() == (3,)
    y = torch.tensor(x.tolist(), dtype=x.dtype)
    same(x, y)
    assert torch.equal(representation.bits(x), y.view(torch.uint8))
    assert representation.checksum(x) == representation.checksum(y)
    if n:
        y[0] ^= 1
        with pytest.raises(AssertionError):
            same(x, y)
        assert representation.checksum(x) != representation.checksum(y)


def test_all_words(gb10, same):
    # One naturally ordered block for each high bit pattern, then all
    # patterns interleaved to make the escape plane mandatory.
    x = (
        torch.arange(65536, device="cuda", dtype=torch.int32)
        .short()
        .view(torch.bfloat16)
    )
    y = x.view(256, 256).T.contiguous().flatten()
    inline = compare(gb10, same, [x])
    assert inline.literals.numel() == 0
    literal = compare(gb10, same, [y])
    assert literal.literals.numel() == 65536
    both = compare(gb10, same, [y[:128], x[:384], y[128:], x[384:]])
    assert both.literals.numel() == 65536


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 31, 32, 33, 257, 1025])
def test_block_offsets(gb10, same, n):
    # A width of seven fits. Eight requires every high byte of the block.
    raw = torch.randint(0, 256, (n, 128), device="cuda", dtype=torch.int32)
    raw |= torch.randint(0, 2, (n, 128), device="cuda", dtype=torch.int32) << 15
    raw[:, 0] |= 119 << 8
    raw[:, 1:] |= 126 << 8
    raw[1::3, 127] |= 127 << 8
    raw = raw.short().view(torch.bfloat16)
    result = compare(gb10, same, [raw[:1], raw[1:]])
    assert result.literals.numel() == 128 * ((n + 1) // 3)
    if n > 1:
        same(
            result.tags[1::3],
            -torch.arange(1, (n + 1) // 3 + 1, device="cuda", dtype=torch.int32),
        )


def test_signed_and_zeros(gb10, same, monkeypatch):
    pack = importlib.import_module(gb10.__name__ + ".pack_lossless")
    monkeypatch.setattr(pack, "PIECE", 128 * 5)
    x = torch.randn(43, 1, 128, device="cuda", dtype=torch.bfloat16)
    x[1::3] = 0
    x[2::3] = -0.0
    x[::3, :, 0] = float("-inf")
    x[::3, :, 1] = float("nan")
    x[::3, :, 2] = -(2.0**-133)
    compare(gb10, same, [x])
    one = gb10.lossless.encode(x, rust_pack=True)
    same(one.reference(), x)
    ids = torch.tensor([0, 2, 42, 14, 7, 9, 34], device=x.device)
    table = gb10.lossless.VerbatimEmbedding(43, x.device).fill(
        [x[:7], x[7:]], rust_pack=True
    )
    same(table(ids), x[ids, 0])


def test_buffer_checks(gb10):
    pack = importlib.import_module(gb10.__name__ + ".pack_lossless")
    x = torch.ones(129, device="cuda", dtype=torch.bfloat16)
    w = gb10.lossless.Verbatim((1, 1, 128), x.device)
    for data, low, high, tags, prior in [
        (x[1:], w.low, w.high, w.tags, 0),
        (x[:127], w.low, w.high, w.tags, 0),
        (x[:128], x.view(torch.uint8)[:128], w.high, w.tags, 0),
        (x[:128], w.low, w.high[:-1], w.tags, 0),
        (x[:128], w.low, w.high, w.tags[:-1], 0),
        (x[:128], w.low, w.high, w.tags, -1),
        (x[:128], w.low, w.high, w.tags, True),
        (x[:128], w.low, w.high, w.tags, 2**31 - 1),
    ]:
        with pytest.raises(ValueError):
            pack._validate(data, low, high, tags, prior)


def test_stream(gb10, same):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        t = torch.randn(209, 1, 128, device="cuda", dtype=torch.bfloat16)
        compare(gb10, same, [t[:3], t[3:]])
    torch.cuda.current_stream().wait_stream(s)


@pytest.mark.parametrize("backend", ["mmap", "pread"])
def test_safetensors_io(gb10, same, tmp_path, backend):
    from safetensors.torch import save_file

    loader = importlib.import_module(gb10.__name__ + ".loader")
    words = torch.arange(65536, dtype=torch.int32).short().view(torch.bfloat16)
    ints = torch.tensor([0, -1, 2**62, -(2**63)], dtype=torch.int64)
    payload = {"x": words, "y": ints}
    f = tmp_path / "trial.safetensors"
    save_file(payload, f)

    def reader():
        # The method needs a full index only during construction. Exercise
        # its actual local reader with one synthetic, independently saved file.
        r = object.__new__(loader._Shards)
        r.root = tmp_path
        r.remaining = set(payload)
        r.files = dict.fromkeys(payload, f.name)
        return r

    device = torch.device("cuda", torch.cuda.current_device())
    r = reader()
    for key, expected in payload.items():
        v = r.tensor(
            key, expected.shape, expected.dtype, device=device, backend=backend
        )
        assert v.device == device
        same(v, expected.to(device))
    assert not r.remaining
    with pytest.raises(ValueError, match="signature"):
        reader().tensor("x", [1], words.dtype, device=device, backend=backend)
    with pytest.raises(ValueError, match="signature"):
        reader().tensor("x", words.shape, ints.dtype, device=device, backend=backend)
