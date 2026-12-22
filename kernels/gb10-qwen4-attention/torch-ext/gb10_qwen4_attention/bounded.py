"""One private, unpadded prefix for batch-one Qwen4 generation.

All three kernels read the live length from device memory. Only the K and V
strides use the capacity. Changing the number of softmax tiles would change
the rounding of the last accumulator, even with zero-filled extra rows.
"""

import torch
import triton
import triton.language as tl

from . import gates, qsa
from .integration import _rotated
from .sdpa import _pv_core, _qk_core, _soft

# The ordinary forward uses the unpruned 2048-token budget. Longer
# contexts are handled only in causal.append, including group selection.
CAPACITY = 2048
CAPACITIES = (2048, 4096, 8192, 16384, 32768)


@triton.jit
def _query(Q, K, L, Position, capacity: tl.constexpr):
    n = tl.load(Position).to(tl.int32) + 1
    padded = ((n + 127) // 128) * 128
    if tl.program_id(0) * 16 < padded:
        _qk_core(Q, K, None, L, n, padded, capacity)


@triton.jit
def _normalize(L, P, A, B, Position):
    t = tl.load(Position).to(tl.int32) // 128 + 1
    _soft(L, P, A, B, t)


@triton.jit
def _value(P, V, A, B, Y, Position, capacity: tl.constexpr):
    n = tl.load(Position).to(tl.int32) + 1
    t = (n + 127) // 128
    _pv_core(P, V, A, B, Y, n, t, capacity)


def _attention(q, k, v, position):
    capacity = k.size(-2)
    logits = torch.empty((16, capacity), device=q.device, dtype=torch.float32)
    prob = torch.empty_like(logits, dtype=q.dtype)
    alpha = torch.empty(16, device=q.device, dtype=torch.float32)
    scale = torch.empty((16, capacity // 128), device=q.device, dtype=torch.float32)
    y = torch.empty((1, 1, 16, 256), device=q.device, dtype=q.dtype)
    opt = {"num_warps": 1, "enable_fp_fusion": False}
    _query[(capacity // 16, 2)](q, k, logits, position, capacity, **opt)
    _normalize[(16,)](logits, prob, alpha, scale, position, **opt)
    _value[(16, 2)](prob, v, alpha, scale, y, position, capacity, **opt)
    return y


class Prefix:
    """Private fixed storage. Caller checks the monotone append position."""

    def __init__(self, device, capacity=CAPACITY, *, striped=False):
        if type(capacity) is not int or capacity not in CAPACITIES:
            raise ValueError("Unsupported GB10 cache capacity")
        if type(striped) is not bool or (striped and capacity == CAPACITY):
            raise ValueError("Striped keys require a ranked prefix")
        self.striped = striped
        options = {"device": device, "dtype": torch.bfloat16}
        self.unsafe = torch.zeros(capacity, dtype=torch.bool, device=device)
        self.keys = torch.empty((1, 2, capacity, 256), **options)
        self.values = torch.empty_like(self.keys)
        self.groups = torch.zeros((1, capacity // 4, 128), **options)
        self.tail = torch.empty((1, 4, 256), **options)

    def read_keys(self, n):
        """Return live keys in logical order for verification outside replay."""
        from . import watch

        keys = self.keys[:, :, :n]
        return watch._read(keys) if self.striped else keys

    def reset(self, layer):
        from . import watch

        n = layer.keys.size(2)
        if not 1 <= n <= self.keys.size(2):
            raise ValueError("Prefix is empty or exceeds the allocated cache")
        if self.striped:
            watch._write(self.keys[:, :, :n], layer.keys)
        else:
            self.keys[:, :, :n].copy_(layer.keys)
        self.values[:, :, :n].copy_(layer.values)
        self.groups[:, : (n + 3) // 4].copy_(layer.compressed_states["indexer"])
        if self.keys.size(-2) > CAPACITY:
            # mark is permutation invariant within one position.
            watch.mark(self.keys, self.values, self.unsafe, None, n)
        self.tail.copy_(layer.compression_tails["indexer"])

    def append(self, layer, x, angles, position, counts, group):
        if self.keys.size(2) != CAPACITY:
            raise ValueError("Long contexts require ranked causal attention")
        cos, sin = angles
        q, gate = layer.q_proj(x).view(1, 1, 16, 512).chunk(2, -1)
        k = layer.k_proj(x).view(1, 1, 2, 256)
        v = layer.v_proj(x).view(1, 1, 2, 256)
        q = _rotated(layer.q_norm, q, cos, sin, True, True)
        k = _rotated(layer.k_norm, k, cos, sin, True, True)
        self.keys.index_copy_(2, position, k)
        self.values.index_copy_(2, position, v.transpose(1, 2))
        # All groups are visible but retain the real compression state as
        # well. The trailing group is overwritten on its next incoming token.
        ix = layer.indexer
        raw = ix.index_qk_proj(x)[..., 512:]
        window = torch.cat((raw, cos, sin), dim=-1)
        groups, tail = qsa._compress(window, counts, self.tail)
        self.tail.copy_(tail)
        keys, c, s = groups.split((128, 64, 64), dim=-1)
        pooled = keys.float().mean(2).to(raw.dtype)
        key = _rotated(
            ix.k_layernorm, pooled.unsqueeze(2), c[:, :, 0], s[:, :, 0], False, True
        )
        self.groups.index_copy_(1, group, key.squeeze(2))
        y = _attention(q, self.keys, self.values, position)
        return layer.o_proj(gates.attention_output(y, gate))
