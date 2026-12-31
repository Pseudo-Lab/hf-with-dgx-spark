"""Exercise all QSA ownership boundaries without a model or GPU."""

from importlib import import_module

import pytest


def test_parts(kernel, monkeypatch):
    qsa = import_module(kernel.__name__ + ".group_qsa")

    class Owner:
        def __init__(self, runner, slots, *, rust):
            assert len(slots) == 32 and rust
            self.slots = tuple(slots)

        def part(self, s):
            return self.slots[s]

        def check(self, slots):
            if tuple(slots) != self.slots:
                raise RuntimeError("Slot order changed")

    monkeypatch.setattr(qsa, "Heads", Owner)
    slots = [object() for _ in range(128)]
    w = qsa.Wave(None, slots, rust=True)
    w.check(slots)
    for i in range(16):
        assert w.part(slice(8 * i, 8 * i + 8)) == tuple(slots[8 * i : 8 * i + 8])
    for i in range(0, 16, 4):
        assert w.select(slice(i, i + 4)).slots == tuple(slots[8 * i : 8 * i + 32])
    for s in (
        None,
        slice(0, 3),
        slice(-4, 0),
        slice(1, 5),
        slice(4, 12),
        slice(0, 4, -1),
        slice(16, 20),
    ):
        with pytest.raises(ValueError):
            w.select(s)
    for s in (
        None,
        slice(0, 4),
        slice(127, 135),
        slice(8, 24),
        slice(8, 16, 3),
        slice(128, 136),
    ):
        with pytest.raises(ValueError):
            w.part(s)
    with pytest.raises(ValueError):
        qsa.Wave(None, slots[:32] * 4, rust=True)
    with pytest.raises(RuntimeError):
        w.check(slots[:-1])
    slots[31], slots[32] = slots[32], slots[31]
    with pytest.raises(RuntimeError):
        w.check(slots)
    slots[31], slots[32] = slots[32], slots[31]
    w.panels = w.panels[::-1]
    with pytest.raises(RuntimeError):
        w.check(slots)


def test_grouped_requires_fusion(kernel):
    from types import SimpleNamespace

    stream = import_module(kernel.__name__ + ".stream")
    cls = stream.Stream
    for fused, grouped in ((False, True), (True, 1), (True, None)):
        with pytest.raises(ValueError, match="grouped wave"):
            cls.w3_batch128(SimpleNamespace(), fused=fused, grouped=grouped)


def test_interleaved_requires_grouped_wave(kernel):
    from itertools import product
    from types import SimpleNamespace

    stream = import_module(kernel.__name__ + ".stream")
    batch = import_module(kernel.__name__ + ".batch")
    for grouped, interleaved in ((False, True), (True, 1), (True, None)):
        with pytest.raises(ValueError, match="grouped wave"):
            stream.Stream.w3_batch128(
                SimpleNamespace(), fused=True, grouped=grouped, interleaved=interleaved
            )
    for width, rust in product((32, 64, 96, 128), (False, True)):
        if width != 128 or not rust:
            with pytest.raises(ValueError, match="128 slots"):
                batch.Batch(
                    None, width, group_qsa=True, rust_group_qsa=rust, interleaved=True
                )


def test_interleaved_warp_mapping():
    # One warp per four output channels for every panel, including both
    # sides of the QKV/Z boundary. Prove coverage and uniqueness.
    for m, warps in ((12288, 4), (8192, 2), (2048, 4)):
        used = set()
        for block in range(m // warps):
            for j in range(warps):
                w = block * warps + j
                panel = (w >> 7) & 3
                first = ((w & 127) | ((w >> 9) << 7)) * 4
                assert first % 4 == 0 and 0 <= first < m
                cols = 2048 if m == 2048 else (8192 if first < 8192 else 4096)
                offset = 0 if first < 8192 else 128 * 8192
                i = first % 8192
                for lane in range(4):
                    used.add(offset + panel * 32 * cols + i + lane)
        expected = {
            a * 128 + j * 32 * (b - a) + c
            for a, b in ([(0, m)] if m <= 8192 else [(0, 8192), (8192, m)])
            for j in range(4)
            for c in range(b - a)
        }
        assert len(used) == 4 * m and used == expected


def test_four_channel_warp_mapping(kernel):
    from types import SimpleNamespace

    stream = import_module(kernel.__name__ + ".stream")
    batch = import_module(kernel.__name__ + ".batch")
    for key, shared in ((None, True), (1, True), (True, False)):
        with pytest.raises(ValueError, match="Four-channel"):
            stream.Stream.w3_batch128(
                SimpleNamespace(),
                fused=True,
                grouped=True,
                interleaved=shared,
                quad=key,
            )
        with pytest.raises(ValueError, match="Four-channel"):
            batch.Batch(
                None,
                128,
                group_qsa=True,
                rust_group_qsa=True,
                interleaved=shared,
                quad=key,
            )

    # Enumerate 8-output by 16-position slices across the complete output.
    # Include both sides of the QKV and Z boundary and the final scalar.
    for rows, count, step in ((12288, 4, 7), (8192, 8, 7), (2048, 8, 5)):
        mask = (1 << step) - 1
        used = set()
        for warp in range(rows // 8 * count):
            start = ((warp & mask) | ((warp // count) & ~mask)) * 8
            piece = (warp >> step) & (count - 1)
            assert start + 7 < rows
            assert start // 16 == (start + 7) // 16
            size = 2048 if rows == 2048 else (8192 if start < 8192 else 4096)
            out = 8192 * 128 if start >= 8192 else 0
            base = out + (piece * 128 // count) * size + start % 8192
            for position in range(128 // count):
                address = base + position * size
                assert address % 8 == 0 and 0 <= address <= 128 * rows - 8
                assert address not in used
                used.add(address)
        assert len(used) == rows * 128 // 8
