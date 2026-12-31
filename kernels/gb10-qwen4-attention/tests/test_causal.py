"""A rejected proposal must never affect any earlier QSA output or cache."""

from types import SimpleNamespace

import pytest
import torch


def bf(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def normalization(k):
    return SimpleNamespace(weight=bf(k), eps=1e-6, group_size=None)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8, 16])
@torch.inference_mode()
def test_causal_attention(kernel, gb10, same, n):
    q = bf(n, 1, 16, 256)
    k = bf(1, 2, 2048, 256)
    v = bf(1, 2, 2048, 256)
    for start in (2048 - n, 1023, 512, 511, 255, 127, 126, 12, 2, 1):
        pos = torch.tensor([start], device="cuda")
        k[:, :, start + n :] = float("nan")
        v[:, :, start + n :] = float("nan")
        y = kernel.causal.attend(q, k, v, pos)
        for j in range(n):
            length = start + j + 1
            mask = torch.ones((1, 1, 1, length), device=q.device, dtype=torch.bool)
            expected = torch.nn.functional.scaled_dot_product_attention(
                q[j].view(1, 2, 8, 256),
                k[:, :, :length].contiguous(),
                v[:, :, :length].contiguous(),
                mask,
                scale=0.0625,
            )
            same(y[j], expected.reshape_as(y[j]))
        # Even invalid numbers in an uncommitted future position are invisible.
        if n > 1:
            k[:, :, start + 1 : start + n] = float("nan")
            v[:, :, start + 1 : start + n] = float("nan")
            same(y[0], kernel.causal.attend(q, k, v, pos)[0])
            k[:, :, : start + n].normal_()
            v[:, :, : start + n].normal_()


@pytest.mark.parametrize("n", [1, 2, 3, 4, 6, 8, 16])
@torch.inference_mode()
def test_index_rollbacks(kernel, gb10, same, n):
    # Use separate calls for the serial control. For QSA the key normalization
    # lanes at n=8 would change if selected as for a batch of eight requests.
    kv = bf(n, 1024)
    ix = bf(n, 128)
    q = bf(n, 1, 8192)
    kv[::2, 0] = -0.0
    ix[:, ::4] = -0.0
    ix[:, 2::4] = 0.0
    angles = bf(n, 1, 64), bf(n, 1, 64)
    cursor = 0
    op = SimpleNamespace(
        q_proj=lambda x: q[cursor : cursor + 1],
        o_proj=lambda x: x,
        k_proj=lambda x: kv[cursor, :512],
        v_proj=lambda x: kv[cursor, 512:],
        q_norm=normalization(256),
        k_norm=normalization(256),
        indexer=SimpleNamespace(
            k_layernorm=normalization(128),
            index_qk_proj=lambda x: torch.nn.functional.pad(
                ix[cursor : cursor + 1, None], (512, 0)
            ),
        ),
    )
    for start in (1, 2, 3, 4, 126, 509, 1023, 2048 - n):
        a, b = kernel.bounded.Prefix(q.device), kernel.bounded.Prefix(q.device)
        for name in ("keys", "values", "tail", "groups"):
            x = getattr(a, name)
            x.normal_()
            if name == "tail":
                x[:, start % 4 :] = 0.0
            getattr(b, name).copy_(x)
        positions = start + torch.arange(n, device=q.device)
        ys, tails, groups = kernel.causal.append(b, op, q, kv, ix, angles, positions)
        for j in range(n):
            cursor = j
            pos = positions[j : j + 1]
            counts = torch.stack((pos, pos + 1), dim=-1)
            y = a.append(
                op,
                None,
                tuple(t[j : j + 1] for t in angles),
                pos,
                counts,
                pos >> 2,
            )
            same(y, ys[j : j + 1])
            same(tails[j : j + 1], a.tail)
            latest = (start + j) // 4
            same(groups[j : j + 1], a.groups[:, latest : latest + 1])
            # Rolling back only the final live group must restore every live byte.
            rolled = b.groups[:, : latest + 1].clone()
            rolled[:, latest:] = groups[j : j + 1]
            same(rolled, a.groups[:, : latest + 1])
        for name in ("keys", "values", "tail", "groups"):
            same(getattr(a, name), getattr(b, name))
    with pytest.raises(ValueError):
        kernel.causal.append(b, op, q, kv, ix[:, :127], angles, positions)


@pytest.mark.parametrize("cap", [4096, 8192, 16384, 32768])
@pytest.mark.parametrize("striped", [False, True])
@torch.inference_mode()
def test_ranked_suffix_all_committed_lengths(kernel, gb10, same, cap, striped):
    """Try all cuts, including 7/8/9, on both sides of the ranking switch."""
    op = SimpleNamespace(
        q_norm=normalization(256),
        k_norm=normalization(256),
        indexer=SimpleNamespace(
            q_layernorm=normalization(128),
            k_layernorm=normalization(128),
        ),
    )
    q, kv, ix = bf(16, 1, 8192), bf(16, 1024), bf(16, 640)
    angles = bf(16, 1, 64), bf(16, 1, 64)
    ix[::2, 512::4] = -0.0
    kv[1::2, 1::16] = 0.0
    buf = kernel.bounded.Prefix(q.device, cap, striped=striped)
    ref = kernel.bounded.Prefix(q.device, cap)
    for start in (2045, 2046, cap - 17, cap - 16):
        for name in ("keys", "values", "tail", "groups"):
            x = getattr(ref, name)
            x.normal_()
            if name == "tail":
                x[:, start % 4 :] = 0.0
            if name == "groups" and start == cap - 17:
                x.copy_(x[:, :16].repeat(1, cap // 64, 1))
            if name == "keys" and striped:
                kernel.watch._write(buf.keys, x)
            else:
                getattr(buf, name).copy_(x)
        positions = start + torch.arange(16, device=q.device)

        def append(prefix, sel, positions=positions):
            return kernel.causal.append(
                prefix,
                op,
                q[sel],
                kv[sel],
                ix[sel],
                tuple(a[sel] for a in angles),
                positions[sel],
            )

        with kernel.suffix.observe() as calls:
            actual, tails, keys = append(buf, slice(None))
        assert calls == [(cap, 16)]
        before = {
            name: getattr(ref, name).clone()
            for name in ("keys", "values", "tail", "groups", "unsafe")
        }
        with kernel.suffix.observe(split=True) as calls:
            reference = append(ref, slice(None))
        assert calls == [(cap, 8), (cap, 8)]
        for a, b in zip((actual, tails, keys), reference, strict=True):
            same(a, b)
        for name in ("keys", "values", "tail", "groups", "unsafe"):
            same(
                buf.read_keys(cap) if name == "keys" else getattr(buf, name),
                getattr(ref, name),
            )
        for name, value in before.items():
            getattr(ref, name).copy_(value)
        for j in range(16):
            y, tail, key = append(ref, slice(j, j + 1))
            same(actual[j : j + 1], y)
            same(tails[j : j + 1], tail)
            same(keys[j : j + 1], key)
            same(tail, ref.tail)
            live = (start + j) // 4
            recovered = buf.groups[:, : live + 1].clone()
            recovered[:, live:] = keys[j : j + 1]
            same(recovered, ref.groups[:, : live + 1])
        for name in ("keys", "values", "tail", "groups", "unsafe"):
            same(
                buf.read_keys(cap) if name == "keys" else getattr(buf, name),
                getattr(ref, name),
            )
    # Reject widths which would otherwise be silently truncated to 16.
    with pytest.raises(ValueError):
        append(buf, slice(0, 15))
    with pytest.raises(ValueError):
        kernel.causal.append(
            buf, op, q, kv, ix[:, :128].contiguous(), angles, positions
        )
