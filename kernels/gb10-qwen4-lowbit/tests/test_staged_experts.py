"""Require complete equality, including signs of zeros and literal escapes."""

import importlib

import pytest
import torch


def operations(gb10):
    mod = importlib.import_module(gb10.__name__ + ".mapped_pack")
    device = torch.device("cuda", torch.cuda.current_device())
    torch.empty(1, device=device)
    return mod, device, mod.pack_lossless.binding(device)


@pytest.mark.parametrize("blocks", [1, 3, 4, 5, 512])
def test_compare_all_bits(gb10, blocks):
    m, dev, fn = operations(gb10)
    src = (
        torch.arange(128 * blocks, dtype=torch.int32, device=dev)
        .to(torch.int16)
        .view(torch.bfloat16)
    )
    for x in (
        src,
        torch.zeros_like(src),
        src.view(torch.int16)
        .view(-1, 128)
        .t()
        .contiguous()
        .ravel()
        .view(torch.bfloat16),
    ):
        for prior in (0, 37):
            low = torch.empty(len(x), device=dev, dtype=torch.uint8)
            high = torch.empty(len(x) // 8, device=dev, dtype=torch.int32)
            tags = torch.empty(blocks, device=dev, dtype=torch.int32)
            raw = m.pack_lossless.write(x, low, high, tags, prior, fn)
            failure = torch.empty_like(tags)

            def mask(
                x=x,
                low=low,
                high=high,
                tags=tags,
                raw=raw,
                failure=failure,
                prior=prior,
            ):
                failure.fill_(-1)
                m._compare(x, low, high, tags, raw, failure, prior, fn)
                return failure.tolist()

            assert mask() == [0] * blocks
            for index in (0, 63, len(x) - 1):
                old = x.view(torch.int16)
                for bit in (0, 7, 8, 15):
                    old[index].bitwise_xor_(1 << bit if bit < 15 else -32768)
                    expected = [0] * blocks
                    lane = index % 128 // 4
                    expected[index // 128] = 1 << lane if lane < 31 else -2147483648
                    assert mask() == expected
                    old[index].bitwise_xor_(1 << bit if bit < 15 else -32768)
            assert mask() == [0] * blocks
            low[-1].bitwise_xor_(1)
            assert mask()[-1] == -2147483648
            low[-1].bitwise_xor_(1)
            if len(raw):
                where = (tags == -(prior + 1)).nonzero().flatten().item()
                raw[0, 0].bitwise_xor_(128)
                assert mask()[where] == 1
                raw[0, 0].bitwise_xor_(128)
            else:
                # Each int32 stores two consecutive lanes of four nibbles.
                for bit, lane_mask in ((12, 1 << 30), (28, -2147483648)):
                    high[-1].bitwise_xor_(1 << bit)
                    assert mask()[-1] == lane_mask
                    high[-1].bitwise_xor_(1 << bit)
            assert mask() == [0] * blocks
            if prior:
                tags[0] = -prior
                assert mask()[0] == -1
            for bad in (-2147483648, 128, 2147483647, -(prior + len(raw) + 1)):
                tags[0] = bad
                assert mask()[0] == -1


def test_reject_file_pointer(gb10):
    m, dev, _ = operations(gb10)
    x = torch.zeros(128, dtype=torch.bfloat16)
    p = m.lossless.Verbatim((1, 1, 128), dev)
    with pytest.raises(ValueError, match="device"):
        m.pack_lossless._validate(x, p.low, p.high, p.tags, 0)


@pytest.mark.parametrize("damage", ["low", "high", "tags", "raw"])
@pytest.mark.parametrize("pinned", [False, True])
def test_fail_before_decoder(gb10, monkeypatch, damage, pinned):
    m, dev, fn = operations(gb10)
    shape = (1, 64, 256)
    monkeypatch.setattr(m, "PROJECTIONS", (shape,))
    monkeypatch.setattr(m.pack_lossless, "PIECE", 8192)
    x = torch.zeros(shape, dtype=torch.bfloat16)
    # Keep both direct and literal blocks on each side of the boundary.
    x.view(-1, 8192)[:, 128] = 1.0
    emit = m.pack_lossless._emit
    seen = []

    def corrupt(inputs, lo, hi, tag, prior, *args):
        assert inputs.data_ptr() != x.data_ptr()
        if pinned:
            assert (
                type(inputs) is m.pack_lossless._PinnedInput and inputs.host.is_pinned()
            )
        else:
            assert inputs.is_cuda
        raw = emit(inputs, lo, hi, tag, prior, *args)
        seen.append((inputs.numel(), prior))
        if prior:
            if damage == "low":
                lo[0].bitwise_xor_(1)
            if damage == "high":
                hi[0].bitwise_xor_(8)
            if damage == "tags":
                tag[0] = -2147483648
            if damage == "raw":
                raw[0, 0].bitwise_xor_(1)
        return raw

    monkeypatch.setattr(m.pack_lossless, "_emit", corrupt)
    with pytest.raises(RuntimeError, match="packed bytes"):
        m._encode(x, dev, fn, pinned=pinned)
    assert seen == [(8192, 0), (8192, 1)]
