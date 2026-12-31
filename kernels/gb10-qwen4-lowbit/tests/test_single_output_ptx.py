"""Check the operation order of the pinned one-position PTX entry on CPU."""

from pathlib import Path

import pytest


@pytest.mark.parametrize("symbol", ("attn_out_shared", "vattn_out_shared"))
def test_single_output_instructions(symbol):
    path = (
        Path(__file__).resolve().parents[1] / "torch-ext/gb10_qwen4_lowbit/device.ptx"
    )
    ptx = path.read_text()
    entry = ptx.split(f".entry {symbol}(")[1].split("\n}")[0]
    opcodes = [line.split()[0] for line in entry.splitlines() if line.strip()]
    # One static loop body. Loads are intentionally safe for odd BF16
    # offsets. mac1 in qkv.rs explicitly rounds each multiply-add once.
    # Separate mul and add can double-round a subnormal FP32 product.
    assert opcodes.count("ld.global.b16") == 16
    assert opcodes.count("st.global.b16") == 1
    assert opcodes.count("shfl.sync.idx.b32") == 32
    assert opcodes.count("fma.rn.f32") == 32
    assert opcodes.count("add.rn.f32") == 4
    assert "mul.rn.f32" not in opcodes
    assert not any(
        (op.startswith("fma.") and op != "fma.rn.f32")
        or op.startswith("mad.rn.f32")
        or ".ftz." in op
        for op in opcodes
    )
    shuffles = [line for line in entry.splitlines() if "shfl.sync." in line]
    assert len(shuffles) == 36
    assert all(line.endswith(", 31, 0xffffffff;") for line in shuffles)
    assert [int(line.split(", ")[2]) for line in shuffles[-4:]] == [8, 4, 2, 1]


def test_vector_ptx():
    path = (
        Path(__file__).resolve().parents[1] / "torch-ext/gb10_qwen4_lowbit/device.ptx"
    )
    ptx = path.read_text()
    symbols = ["vexp_restore", "vattn_out_shared"]
    symbols.extend(
        f"vattn_{direction}_d{d}"
        for direction in ("in", "out")
        for d in (1, 2, 4, 6, 8, 10, 12, 14, 16)
    )
    for symbol in symbols:
        body = ptx.split(f".entry {symbol}(")[1].split("\n}")[0]
        assert body.count("ld.global.v4.u32") >= 2
        assert body.count("ld.global.v2.u32") >= 1
        # Single positions use scalar mac1. Wider tiles use mac2 with
        # independent FP32 pairs. Exponent restoration uses neither.
        scalar = {
            "vattn_out_shared": 32,
            "vattn_in_d1": 64,
            "vattn_out_d1": 32,
        }.get(symbol, 0)
        width = int(symbol.split("_d")[-1]) if "_d" in symbol else 0
        halves = body.count("ld.global.v2.u32")
        paired = 16 * width * halves if width > 1 else 0
        assert halves in (1, 2)
        assert body.count("fma.rn.f32 ") == scalar
        assert body.count("fma.rn.f32x2 ") == paired
        assert body.count("fma.") == scalar + paired
        if scalar:
            assert "mul.rn.f32" not in body
            assert body.count("add.rn.f32") == 4
        if width:
            assert body.count("shfl.sync.bfly.") == width * 4
        assert ".ftz." not in body and "mad.rn.f32" not in body
