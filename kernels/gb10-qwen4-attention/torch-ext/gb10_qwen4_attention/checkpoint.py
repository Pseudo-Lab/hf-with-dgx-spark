"""Lossless storage of BF16 DeltaNet prefix inputs and outputs.

Each word keeps its sign and low eleven bits. The remaining four bits
are unique within one 2048-code interval, separately for each sign.
Store an absolute index and those four bits for all other values.
Only trusted buffers from encode() are read. Never deserialize them.
"""

from typing import NamedTuple

import torch

from . import membership


class Packed(NamedTuple):
    words: torch.Tensor
    side: torch.Tensor
    base: int
    shape: tuple

    @property
    def nbytes(self):
        return self.words.nbytes + self.side.nbytes

    @property
    def control(self):
        # N and exception length, independently guarded by the device.
        return (self.words.numel() // 3 * 8 << 32) | self.side.numel()


def encode(fns, x, base):
    """Return None on unsupported layouts or too many exceptions."""
    n = x.numel()
    if not (
        x.is_cuda
        and x.device.index == torch.cuda.current_device()
        and 0 < n <= 2**28
        and n % 2048 == 0
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.data_ptr() % 16 == 0
        and not x.is_neg()
        and type(base) is int
        and 0 <= base <= 120
    ):
        return None
    data = x.new_empty(3 * n // 8, dtype=torch.int32)
    scratch = x.new_empty(n // 32, dtype=torch.int32)
    count = x.new_zeros(1, dtype=torch.int32)
    membership._launch(
        fns["save_bf12"], n // 2048, 256, x, data, scratch, count, control=base
    )
    length = int(count.item())
    if not 0 <= length <= scratch.numel():
        return None
    # Each lane owns its own element and atomically obtains a unique slot.
    # Entry order is immaterial. Keep no unused exception buffer capacity.
    return Packed(data, scratch[:length].clone(), base, tuple(x.shape))


def restore(fns, saved, dest):
    if not (
        tuple(dest.shape) == saved.shape
        and dest.dtype == torch.bfloat16
        and dest.is_contiguous()
        and dest.device == saved.words.device
        and dest.device.index == torch.cuda.current_device()
        and dest.data_ptr() % 16 == 0
        and not dest.is_neg()
    ):
        raise ValueError("Expected a fresh contiguous BF16 prefix")
    membership._launch(
        fns["read_bf12"],
        dest.numel() // 2048,
        256,
        saved.words,
        dest,
        control=saved.base,
    )
    if len(saved.side):
        membership._launch(
            fns["fix_bf12"],
            (len(saved.side) + 255) // 256,
            256,
            dest,
            saved.side,
            control=saved.control,
        )


def compare(fns, saved, x):
    """Return [current exception count, any mismatch] on the current stream.

    All 12-bit fields must match. The saved exceptions must also agree
    in their four high bits, so each one is still an exception. Equal
    cardinalities rule out any additional exceptions in the new prompt.
    """
    if not (
        tuple(x.shape) == saved.shape
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.device == saved.words.device
        and x.device.index == torch.cuda.current_device()
        and x.data_ptr() % 16 == 0
        and not x.is_neg()
    ):
        raise ValueError("Expected aligned BF16 inputs matching the checkpoint")
    status = saved.words.new_zeros(2)
    membership._launch(
        fns["match_bf12"],
        x.numel() // 2048,
        256,
        x,
        saved.words,
        status,
        control=saved.base,
    )
    if len(saved.side):
        membership._launch(
            fns["test_bf12"],
            (len(saved.side) + 255) // 256,
            256,
            x,
            saved.side,
            status,
            control=saved.control,
        )
    return status


def check(device):
    fns = membership._loaded(device)
    if fns is None:
        return False
    # All BF16 patterns, including signed zeros and all NaN payloads.
    raw = torch.full((65536 * 32,), 0x3900, device=device, dtype=torch.int16)
    raw[:65536] = torch.arange(65536, device=device, dtype=torch.int32).short()
    x = raw.view(torch.bfloat16)
    saved = encode(fns, x, 57)
    if saved is None or len(saved.side) != 65536 - 4096:
        return False
    out = torch.empty_like(x)
    restore(fns, saved, out)
    if not torch.equal(out.view(torch.int16), raw):
        return False
    target = [len(saved.side), 0]
    if compare(fns, saved, x).tolist() != target:
        return False
    # Same number of escapes and same twelve retained bits. Swap the
    # two positions. The stored high-bit comparison must detect it.
    raw[0x3100] = 0x3900
    raw[-1] = 0x3100
    return compare(fns, saved, x).tolist() == [len(saved.side), 1]
