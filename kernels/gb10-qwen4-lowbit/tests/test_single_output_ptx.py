"""Check the operation order of the pinned one-position PTX entry on CPU."""

from pathlib import Path


def test_single_output_instructions():
    path = (
        Path(__file__).resolve().parents[1] / "torch-ext/gb10_qwen4_lowbit/device.ptx"
    )
    ptx = path.read_text()
    entry = ptx.split(".entry attn_out_shared(")[1].split("\n}")[0]
    opcodes = [line.split()[0] for line in entry.splitlines() if line.strip()]
    # One static loop body. Loads are intentionally safe for odd BF16
    # offsets. Do not contract the dot product or flush subnormals.
    assert opcodes.count("ld.global.b16") == 16
    assert opcodes.count("st.global.b16") == 1
    assert opcodes.count("shfl.sync.idx.b32") == 32
    assert opcodes.count("mul.rn.f32") == 32
    assert opcodes.count("add.rn.f32") == 36
    assert not any(
        op.startswith(("fma.", "mad.rn.f32")) or ".ftz." in op for op in opcodes
    )
    shuffles = [line for line in entry.splitlines() if "shfl.sync." in line]
    assert len(shuffles) == 36
    assert all(line.endswith(", 31, 0xffffffff;") for line in shuffles)
    assert [int(line.split(", ")[2]) for line in shuffles[-4:]] == [8, 4, 2, 1]
