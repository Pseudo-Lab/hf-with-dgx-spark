"""One QSA launch per layer for independent short requests on one stream.

This is private storage for the decoder. Only permit append through the
bounded owner. It checks prompt lengths and reserves space before replay.
Every head still has a separate causal cutoff and final FP32 instruction.
"""

from copy import copy

import torch
import triton
import triton.language as tl

from . import bounded, gates, grouped, norm


@triton.jit
def _query(Q, K, L, Position, C: tl.constexpr):
    j = tl.program_id(2)
    bounded._query(Q + j * 4096, K + j * 512 * C, L + j * 16 * C, Position + j, C)


@triton.jit
def _normalize(L, P, A, B, Position, C: tl.constexpr):
    h = tl.program_id(1) * 16
    bounded._normalize(
        L + h * C, P + h * C, A + h, B + h * (C // 128), Position + tl.program_id(1)
    )


@triton.jit
def _value(P, V, A, B, Y, Position, C: tl.constexpr):
    j = tl.program_id(2)
    h = j * 16
    bounded._value(
        P + h * C,
        V + j * 512 * C,
        A + h,
        B + h * (C // 128),
        Y + j * 4096,
        Position + j,
        C,
    )


@triton.jit
def _insert(K, V, Keys, Values, Position, C: tl.constexpr):
    j = tl.program_id(1)
    g = tl.program_id(0)
    col = tl.arange(0, 256)
    step = tl.load(Position + j).to(tl.int32)
    src = (2 * j + g) * 256 + col
    dst = ((2 * j + g) * C + step) * 256 + col
    tl.store(Keys + dst, tl.load(K + src))
    tl.store(Values + dst, tl.load(V + src))


@triton.jit
def _pool(X, Tail, Position, Block):
    # One writer per element. Match the signed zero produced by scatter_add_.
    j = tl.program_id(1)
    row = tl.program_id(0)
    px = tl.load(Position + j).to(tl.int32) % 4
    col = tl.arange(0, 256)
    slot = (j * 4 + row) * 256 + col
    z = tl.load(X + j * 256 + col)
    z = tl.where(z == 0.0, 0.0, z)
    saved = tl.load(Tail + slot)
    val = tl.where(row < px, saved, tl.where(row == px, z, 0.0))
    tl.store(Block + slot, val)
    tl.store(Tail + slot, tl.where(px == 3, 0.0, val))


@triton.jit
def _keep(Next, Groups, Position, C: tl.constexpr):
    j = tl.program_id(0)
    pos = tl.load(Position + j).to(tl.int32)
    slot = j * (C // 4) + pos // 4
    col = tl.arange(0, 128)
    tl.store(Groups + slot * 128 + col, tl.load(Next + j * 128 + col))


def _attend(q, k, v, positions):
    c = bounded.CAPACITY
    n = q.size(0)
    logits = torch.empty((n, 16, c), device=q.device, dtype=torch.float32)
    prob = torch.empty_like(logits, dtype=q.dtype)
    alpha = logits.new_empty((n, 16))
    scale = logits.new_empty((n, 16, c // 128))
    y = torch.empty_like(q)
    opt = {"num_warps": 1, "enable_fp_fusion": False}
    _query[(c // 16, 2, n)](q, k, logits, positions, c, **opt)
    _normalize[(16, n)](logits, prob, alpha, scale, positions, c, **opt)
    _value[(16, 2, n)](prob, v, alpha, scale, y, positions, c, **opt)
    return y


class Group:
    """Views of disjoint storage, rebound once before graph capture."""

    rust = False

    def __init__(self, prefixes, *, panel=False, rust=False):
        if type(rust) is not bool or (rust and panel is not True):
            raise ValueError("Rust requires a full QSA panel")
        self.width = len(prefixes)
        if (
            type(panel) is not bool
            or not (self.width == 32 if panel else 2 <= self.width <= 8)
            or len({id(p) for p in prefixes}) != self.width
        ):
            raise ValueError(
                "Use two to eight distinct prefixes or a full 32-row panel"
            )
        parent = prefixes[0]
        if not all(
            type(p) is bounded.Prefix
            and not p.striped
            and p.keys.size(2) == bounded.CAPACITY
            and p.keys.device == parent.keys.device
            for p in prefixes
        ):
            raise ValueError("Short, unpadded QSA only")
        self.device = parent.keys.device
        if rust:
            grouped.qualify(parent.keys)
        self.rust = rust

        def rebind(field):
            whole = torch.cat([getattr(p, field) for p in prefixes], dim=0)
            for j, p in enumerate(prefixes):
                setattr(p, field, whole[j : j + 1])
            return whole

        self.keys = rebind("keys")
        self.values = rebind("values")
        self.groups = rebind("groups")
        self.tail = rebind("tail")

    def section(self, span):
        """A legacy stripe can only see its assigned eight cache rows."""
        if not (
            self.width == 32
            and type(span) is slice
            and (span.step is None or type(span.step) is int and span.step == 1)
            and type(span.start) is type(span.stop) is int
            and span.start in (0, 8, 16, 24)
            and span.stop == span.start + 8
        ):
            raise ValueError("Need one of four disjoint eight-row sections")
        group = copy(self)
        group.width = 8
        for key in ("keys", "values", "groups", "tail"):
            setattr(group, key, getattr(self, key)[span])
        return group

    def check(self, prefixes):
        """Each request must retain the same view used to capture this panel."""
        if len(prefixes) != self.width:
            raise RuntimeError("QSA slot count changed")
        for field in ("keys", "values", "groups", "tail"):
            base = getattr(self, field)
            stride = base.stride(0) * base.element_size()
            start = base.data_ptr()
            for i, prefix in enumerate(prefixes):
                item = getattr(prefix, field)
                if not (
                    item.shape == (1, *base.shape[1:])
                    and item.dtype == base.dtype
                    and item.device == self.device
                    and item.is_contiguous()
                    and not item.is_neg()
                    and item.data_ptr() == start + i * stride
                    and not prefix.striped
                ):
                    raise RuntimeError("QSA slot cache was replaced")

    def leading(self, n):
        """A smaller graph may reuse the first n complete cache rows."""
        if self.rust or type(n) is not int or not 2 <= n <= self.width:
            raise ValueError("Invalid prefix of the QSA batch")
        group = copy(self)
        group.width = n
        for key in ("keys", "values", "groups", "tail"):
            setattr(group, key, getattr(self, key)[:n])
        return group

    def append(self, op, query, kv, index, angles, positions):
        n = self.width
        if self.rust and n != 32:
            raise ValueError("Do not replay a section of a Rust QSA panel")
        if not (
            query.shape == (n, 1, 8192)
            and kv.shape == (n, 1024)
            and index.shape == (n, 128)
            and positions.shape == (n,)
            and positions.dtype == torch.long
            and len(angles) == 2
            and all(t.shape == (n, 1, 64) for t in angles)
            and all(t.dtype == torch.bfloat16 for t in (query, kv, index, *angles))
            and all(
                t.device == self.device and t.is_contiguous() and not t.is_neg()
                for t in (query, kv, index, *angles, positions)
            )
        ):
            raise ValueError("Changed per-request QSA projection layout")
        q, gate = query.view(n, 1, 16, 512).chunk(2, -1)
        k, v = kv.view(n, 2, 2, 256).unbind(1)
        q = norm._rotary(q, op.q_norm.weight, *angles, False, serial=True)
        k = norm._rotary(k[:, None], op.k_norm.weight, *angles, False, serial=True)
        c = bounded.CAPACITY
        _insert[(2, n)](
            k, v.contiguous(), self.keys, self.values, positions, c, num_warps=2
        )
        block = torch.empty_like(self.tail)
        combined = torch.cat((index[:, None, :], *angles), dim=-1)
        _pool[(4, n)](combined, self.tail, positions, block, num_warps=2)
        keys, cos, sin = block.split((128, 64, 64), dim=-1)
        pooled = keys.float().mean(1).to(index.dtype)
        key = norm._rotary(
            pooled.view(n, 1, 1, 128),
            op.indexer.k_layernorm.weight,
            cos[:, :1],
            sin[:, :1],
            False,
            serial=True,
        )
        _keep[(n,)](key, self.groups, positions, c, num_warps=1)
        attend = grouped.attend if self.rust else _attend
        return gates.attention_output(
            attend(q, self.keys, self.values, positions), gate
        )
