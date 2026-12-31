"""Lossless BF16 storage for the original Qwen4 model on GB10.

Keep the low byte verbatim. In a block of 128 values, the sign and a
three-bit difference from the minimum cover most high bytes. Where the
range exceeds seven, preserve the entire high-byte block in a side table.
No exponent clipping, rounding, calibration or reserved BF16 bit patterns.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def decode(Low, High, Tags, Literals, base, valid, R: tl.constexpr, T: tl.constexpr):
    # Base addresses are multiples of 64, including the small prefill tiles.
    H: tl.constexpr = max(1, T // 128)
    S: tl.constexpr = T // H
    block = base[:, None] // 128 + tl.arange(0, H)[None, :]
    tag = tl.load(Tags + block, mask=valid, other=0)
    codes = tl.load(
        High + base[:, None] // 8 + tl.arange(0, T // 8)[None, :], mask=valid, other=0
    )
    d = tl.reshape(
        (codes[:, :, None] >> (tl.arange(0, 8)[None, None, :] * 4)) & 15, (R, H, S)
    )
    # For tl.dot, use 16-bit operands on *both* planes (same BF16 K order).
    W: tl.constexpr = 2 if Low.dtype.element_ty == tl.int16 else 1
    lo = tl.load(
        Low + base[:, None] // W + tl.arange(0, T // W)[None, :], mask=valid, other=0
    )
    col = tl.arange(0, S // W)
    source = -1 - tag
    if base.dtype == tl.int64:
        source = source.to(tl.int64)
    if T == 64:
        literal = (source[:, :, None] * 128 + (base % 128)[:, None, None]) // W + col[
            None, None, :
        ]
    else:
        literal = source[:, :, None] * (128 // W) + col[None, None, :]
    raw = tl.load(Literals + literal, mask=tag[:, :, None] < 0, other=0)
    if W == 2:
        splits = tl.arange(0, 2) * 8
        lo = tl.reshape(
            (lo[:, :, None].to(tl.int32) >> splits[None, None, :]) & 255, (R, T)
        )
        raw = tl.reshape(
            (raw[:, :, :, None].to(tl.int32) >> splits[None, None, None, :]) & 255,
            (R, H, S),
        )
    hi = tl.where(
        tag[:, :, None] >= 0, ((d & 7) + tag[:, :, None]) | ((d & 8) << 4), raw
    )
    bits = ((tl.reshape(hi, (R, T)) << 8) | lo).to(tl.uint16)
    return bits.to(tl.bfloat16, bitcast=True)


@triton.jit
def _lookup(Ids, Low, High, Tags, Literals, Output, N: tl.constexpr):
    i = tl.program_id(0)
    row = tl.load(Ids + i)
    value = decode(
        Low,
        High,
        Tags,
        Literals,
        row * 128 + tl.arange(0, 1),
        (row >= 0) & (row < N),
        1,
        128,
    )
    tl.store(Output + i * 128 + tl.arange(0, 128), tl.reshape(value, (128,)))


class Verbatim(torch.nn.Module):
    bits = 12
    group = 128

    def __init__(self, shape, device):
        super().__init__()
        self.shape = tuple(shape)
        n, m, k = shape
        if k % 128 or min(shape) <= 0:
            raise ValueError("Expected 128-element blocks")
        self.register_buffer(
            "low", torch.empty(n * m * k, device=device, dtype=torch.uint8)
        )
        self.register_buffer(
            "high", torch.empty(n * m * k // 8, device=device, dtype=torch.int32)
        )
        self.register_buffer(
            "tags", torch.empty(n * m * k // 128, device=device, dtype=torch.int32)
        )
        self.register_buffer("literals", None)
        self.eval()

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.buffers())

    def _write(self, x, offset, prior):
        a = x.view(torch.uint8).view(-1, 128, 2)
        h = a[:, :, 1]
        col = h & 127
        base = col.amin(-1)
        bad = (col.amax(-1) - base) > 7
        tags = base.int()
        raw = h[bad].contiguous()
        tags[bad] = -torch.arange(
            prior + 1, prior + len(raw) + 1, device=x.device, dtype=torch.int32
        )
        d = ((col - base[:, None]) & 7) | ((h & 128) >> 4)
        shifts = 4 * torch.arange(8, device=x.device, dtype=torch.int32)
        words = torch.sum(d.reshape(-1, 8).int() << shifts, dim=-1, dtype=torch.int32)
        end = offset + x.numel()
        self.low[offset:end].copy_(a[:, :, 0].reshape(-1))
        self.high[offset // 8 : end // 8].copy_(words)
        self.tags[offset // 128 : end // 128].copy_(tags)
        return raw

    def fill(self, blocks, *, rust_pack=False):
        if type(rust_pack) is not bool:
            raise ValueError("Pass a boolean to rust_pack")
        if rust_pack:
            from . import pack_lossless

            functions = pack_lossless.binding(self.low.device)
        parts = []
        prior = offset = 0
        for data in blocks:
            if (
                data.device != self.low.device
                or data.dtype != torch.bfloat16
                or not data.is_contiguous()
                or data.is_neg()
                or data.numel() % 128
            ):
                raise ValueError("Expected contiguous BF16 blocks")
            for x in data.flatten().split(pack_lossless.PIECE if rust_pack else 2**24):
                if not x.numel():
                    continue
                if rust_pack:
                    end = offset + x.numel()
                    part = pack_lossless.write(
                        x,
                        self.low[offset:end],
                        self.high[offset // 8 : end // 8],
                        self.tags[offset // 128 : end // 128],
                        prior,
                        functions,
                    )
                else:
                    part = self._write(x, offset, prior)
                prior += len(part)
                offset += x.numel()
                parts.append(part)
        if offset != self.low.numel():
            raise ValueError("Incomplete lossless input stream")
        self.literals = (
            parts[0] if rust_pack and len(parts) == 1 else torch.cat(parts, dim=0)
        ).flatten()
        return self

    def reference(self, start=0, end=None):
        if getattr(self, "fragment_words", False):
            from .loss_frag import reference

            return reference(self, start, end)
        n, m, k = self.shape
        start, end, _ = slice(start, end).indices(n)
        result = torch.empty(
            (max(0, end - start), m, k), device=self.low.device, dtype=torch.bfloat16
        )
        flat = result.view(torch.uint8).reshape(-1, 128, 2)
        lo = start * m * k // 128
        for dst in flat.split(2**16):
            span = slice(lo, lo + dst.size(0))
            lo += dst.size(0)

            def bytes_in_order(raw):
                if getattr(self, "lane_words", False):
                    return raw.reshape(-1, 2, 16, 4).transpose(2, 3).reshape(-1, 128)
                return raw

            low = self.low.view(-1, 128)[span]
            high_words = self.high.view(-1, 16)[span]
            tag = self.tags[span]
            if getattr(self, "lane_words", False):
                low = low.view(-1, k // 128, 2, 16, 64).permute(0, 3, 1, 2, 4)
                high_words = (
                    high_words.view(-1, k // 128, 16, 16)
                    .transpose(1, 2)
                    .reshape(-1, 16)
                )
                tag = tag.view(-1, k // 128, 16).transpose(1, 2).reshape(-1)
            dst[:, :, 0] = bytes_in_order(low)
            shifts = 4 * torch.arange(8, device=self.low.device, dtype=torch.int32)
            nibble = (high_words[..., None] >> shifts) & 15
            if getattr(self, "lane_words", False):
                nibble = nibble.transpose(-1, -2)
            d = nibble.reshape(-1, 128)
            high = (((d & 7) + tag[:, None]) | ((d & 8) << 4)).byte()
            outliers = tag < 0
            high[outliers] = bytes_in_order(
                self.literals.view(-1, 128)[-1 - tag[outliers].long()]
            )
            dst[:, :, 1] = high
        return result


class VerbatimEmbedding(Verbatim):
    def __init__(self, rows, device):
        super().__init__((rows, 1, 128), device)
        self.num_embeddings = rows
        self.embedding_dim = 128

    @property
    def weight(self):
        # Qwen4 uses only the device of this attribute.
        return self.low

    def forward(self, ids):
        if (
            self.training
            or ids.dtype != torch.int64
            or ids.numel() >= 2**24
            or ids.device != self.low.device
            or not ids.is_cuda
            or ids.device.index != torch.cuda.current_device()
        ):
            raise ValueError("Expected CUDA int64 indices")
        out = torch.empty((*ids.shape, 128), device=ids.device, dtype=torch.bfloat16)
        if ids.numel():
            _lookup[(ids.numel(),)](
                ids.contiguous(),
                self.low,
                self.high,
                self.tags,
                self.literals,
                out,
                self.num_embeddings,
                num_warps=1,
            )
        return out


def encode(w, *, rust_pack=False):
    if w.ndim != 3 or w.numel() >= 2**31:
        raise ValueError("Use three-dimensional matrices smaller than 2^31 elements")
    return Verbatim(w.shape, w.device).fill([w], rust_pack=rust_pack)
