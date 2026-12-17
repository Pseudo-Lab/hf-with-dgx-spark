"""Test the proposed HF benchmark bit comparison on every BF16 encoding.

Run with a local patched kernels client on PYTHONPATH. No model, network or
access token is required. The default is CPU. --cuda tests the same fixtures
on the current CUDA device.
"""

import argparse

import torch
from kernels._internals.cli.benchmark import _matches_reference


def check(flag, detail):
    if not flag:
        raise ValueError(detail)


def exact(out, ref):
    return _matches_reference(out, ref, bitwise=True)


def rounding(device):
    """Feed each recorded GB10 result through the actual candidate comparator."""
    import json

    from check_f32x2 import RECORD, validate

    data = json.loads(RECORD.read_text())
    validate(data, recorded=True)

    def tensor(hex_words):
        raw = bytearray.fromhex("".join(v for v in hex_words))
        # Hex values specify words, without regard to host byte order.
        return torch.tensor(
            [
                int.from_bytes(raw[i : i + 4], "big", signed=True)
                for i in range(0, len(raw), 4)
            ],
            dtype=torch.int32,
            device=device,
        ).view(torch.float32)

    ref = tensor(data["expected"]["separate"])
    changed = 0
    for entry in data["runs"]:
        for words in entry["output"].values():
            actual = tensor(words)
            expected = words == data["expected"]["separate"]
            check(
                _matches_reference(actual, ref, bitwise=False),
                "Tolerance control changed",
            )
            check(exact(actual, ref) == expected, "Wrong FP32 contraction decision")
            changed += int(not expected)
    check(changed == 8, "Expected five fused controls and three paired results")
    print(f"{device} 15 FP32 comparisons / {changed} differences / OK")


def singleton_tags(device):
    # The three slices below are the literal tags of 2, 3 and 4 blocks.
    # A length-one int32 slice can be contiguous while retaining stride 3.
    checked = 0
    for blocks in (2, 3, 4):
        storage = torch.arange(blocks, device=device, dtype=torch.int32)
        storage[1] = -1
        tag = storage[1::3]
        ref = torch.tensor([-1], device=device, dtype=torch.int32)
        check(tag.is_contiguous() and tag.stride() == (3,), "Wrong literal tag view")
        check(exact(tag, ref) and exact(ref, tag), "Strided singleton tag")
        for bit in range(32):
            changed = ref.bitwise_xor(1 << bit if bit != 31 else -(1 << 31))
            check(not exact(tag, changed), ("Wrong literal tag", blocks, bit))
            checked += 1
    print(f"{device} 3 singleton tags / {checked} int32 single-bit changes / OK")


def run(device):
    rounding(device)
    singleton_tags(device)
    bits = torch.arange(-32768, 32768, dtype=torch.int32, device=device).to(torch.int16)
    flat = bits.view(torch.bfloat16)
    transposed = flat.view(256, 256).T
    # Preserve NaN payloads and subnormals. Compare with independent storage,
    # a different physical order and a non-zero storage offset.
    other = torch.empty(65537, dtype=torch.int16, device=device)[1:].view(256, 256)
    other.copy_(bits.view(256, 256).T)
    check(exact(transposed, other.view(torch.bfloat16)), "BF16 copy changed")
    check(exact(flat, flat.clone()), "BF16 clone changed")
    check(exact(flat[:0], flat[:0].clone()), "Empty tensor")
    check(not exact(flat, bits), "Different dtype")
    check(not exact(flat, transposed), "Different shape")
    if device == "cuda":
        check(not exact(flat, flat.cpu()), "Different device")

    # Each negative trial below has one wrong bit in exactly one element.
    offsets = {
        0,
        1,
        2,
        3,
        4,
        7,
        8,
        15,
        16,
        31,
        32,
        63,
        64,
        127,
        128,
        255,
        256,
        1023,
        1024,
        32767,
        32768,
        65534,
        65535,
    }
    # Signed zero, infinity, signalling and quiet NaNs, normal/subnormal boundary.
    offsets.update(
        (v ^ 0x8000)
        for v in (
            0,
            0x8000,
            0x7F80,
            0xFF80,
            0x7F81,
            0x7FC1,
            0xFFC2,
            0x007F,
            0x0080,
            0x3F80,
        )
    )
    trials = 0
    for bit in range(16):
        flipped = bits.bitwise_xor(1 << bit if bit != 15 else -32768)
        check(not exact(flat, flipped.view(torch.bfloat16)), f"Unseen bit {bit}")
        for offset in sorted(offsets):
            i, j = divmod(offset, 256)
            other[j, i].copy_(flipped[offset])
            check(not exact(transposed, other.view(torch.bfloat16)), (offset, bit))
            other[j, i].copy_(bits[offset])
            trials += 1
        check(exact(transposed, other.view(torch.bfloat16)), "Unrestored fixture")
    # Same values, different zero signs. The default also accepts adjacent
    # positive normals around 1.0, preserving existing benchmark behavior.
    for a, b in ((0.0, -0.0), (1.0, 1.0078125)):
        left, right = torch.tensor([a, b], device=device, dtype=torch.bfloat16).unbind()
        check(_matches_reference(left, right, bitwise=False), "Default mode changed")
        check(not exact(left, right), "One-bit difference accepted")
    print(
        f"{device} {flat.numel()} encodings / {len(offsets)} positions / {trials} single-bit changes / OK"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cuda", action="store_true")
    run("cuda" if p.parse_args().cuda else "cpu")
