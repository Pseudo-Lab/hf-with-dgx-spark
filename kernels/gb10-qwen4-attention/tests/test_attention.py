"""Check every output bit, including NaNs and signed zeros."""

from unittest.mock import patch

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.models.qwen4_moe import modeling_qwen4_moe as m


def samples(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)


def inputs(n):
    return (
        samples(1, 16, 1, 256),
        samples(1, 2, n, 256),
        samples(1, 2, n, 256),
        torch.rand((1, 1, 1, n), device="cuda") > 0.2,
    )


def reference(q, k, v, mask):
    return torch.nn.functional.scaled_dot_product_attention(
        q.reshape(q.size(0), 2, 8, 256), k, v, mask
    ).reshape_as(q)


def test_cpu_and_gradient_fallback(kernel, same):
    q = torch.randn(1, 16, 1, 256, requires_grad=True)
    k, v = torch.randn(2, 1, 2, 17, 256)
    mask = torch.ones(1, 1, 1, 17, dtype=torch.bool)
    out = kernel.decode_attention(q, k, v, mask)
    same(out, reference(q, k, v, mask))
    out.sum().backward()
    assert q.grad is not None
    with pytest.raises(ValueError):
        kernel.decode_attention(q, k, v, mask.float())


@pytest.mark.parametrize(
    "n",
    [
        1,
        16,
        49,
        127,
        128,
        129,
        256,
        257,
        383,
        384,
        385,
        847,
        2048,
        2052,
        5120,
        5121,
        6143,
        8192,
        65536,
        131072,
    ],
)
@torch.inference_mode()
def test_decode(gb10, same, n):
    api = gb10.sdpa
    for scale in (0.03, 1.0, 8.0):
        q, k, v, mask = inputs(n)
        q.mul_(scale)
        k.mul_(scale)
        if scale == 8.0:
            mask[..., : n // 2] = False
        assert api.eligible(q, k, v, mask)
        same(api.decode_attention(q, k, v, mask), reference(q, k, v, mask))


@pytest.mark.parametrize(
    "mode", ["masked", "zeros", "infinity", "nan", "bits", "subnormal", "overflow"]
)
@torch.inference_mode()
def test_decode_edges(gb10, same, mode):
    q, k, v, mask = inputs(385)
    if mode == "masked":
        mask.zero_()
    if mode == "zeros":
        q.fill_(-0.0)
        v.fill_(-0.0)
    if mode in ("nan", "infinity"):
        k[..., 0, 0] = float(mode)
        mask[..., 0] = False
    if mode == "bits":
        for x in (q, k, v):
            x.view(torch.int16).random_(-32768, 32768)
    if mode == "subnormal":
        q.mul_(8.0)
        k.mul_(8.0)
        v.mul_(1.0e-38)
    if mode == "overflow":
        q.mul_(3.0e19)
        k.mul_(3.0e19)
    same(gb10.sdpa._decode(q, k, v, mask).transpose(1, 2), reference(q, k, v, mask))


@torch.inference_mode()
def test_dispatch_and_once_only(gb10, same):
    from importlib import import_module

    checks = import_module(gb10.__package__ + ".checks")
    api = gb10.sdpa
    args = inputs(257)
    expected = reference(*args)
    state = torch.cuda.get_rng_state()
    with (
        patch.object(checks, "_results", {}),
        patch.object(checks, "_check", wraps=checks._check) as probe,
    ):
        assert api.eligible(*args)
        assert torch.equal(state, torch.cuda.get_rng_state())
        with patch.object(
            torch.nn.functional,
            "scaled_dot_product_attention",
            side_effect=AssertionError,
        ):
            same(api.decode_attention(*args), expected)
            assert api.eligible(*inputs(49))
        assert probe.call_count == 1
    with (
        patch.object(checks, "_results", {}),
        patch.object(checks, "_check", return_value=False),
    ):
        assert not api.eligible(*args)
        same(api.decode_attention(*args), expected)
    with sdpa_kernel(SDPBackend.MATH):
        assert not api.eligible(*args)
        same(api.decode_attention(*args), reference(*args))
    with torch.autocast("cuda", torch.bfloat16):
        assert not api.eligible(*args)
    q, k, v, mask = args
    assert not api.eligible(q, k, v, mask[..., ::2])
    assert not api.eligible(q, k, v, samples(1, 1, 1, 257))
    invalid = k[:, :, :1].expand(1, 2, 1048577, 256)
    assert not api.eligible(q, invalid, invalid, mask)


@pytest.mark.parametrize(
    "n", [1, 3, 4, 5, 49, 513, 2047, 2048, 2049, 2052, 8192, 114114]
)
@torch.inference_mode()
@pytest.mark.parametrize("batch", [1, 3, 8])
def test_sparse_ties_and_tail(gb10, same, n, batch):
    cfg = m.Qwen4MoeTextConfig()
    cfg._attn_implementation = "sdpa"
    for size in sorted({1, min(n, 4), min(n, 5), min(n, 65)}):
        counts = torch.arange(n + 1, device="cuda")[None, :].repeat(batch, 1)
        for padding in (False, True):
            if padding:
                counts[:, 1:] = torch.randint(0, 2, (batch, n), device="cuda").cumsum(
                    -1
                )
            scores = torch.randn((batch, size, (n + 3) // 4), device="cuda")
            scores[..., ::2] = 1.0
            scores[..., ::11] = float("nan")
            scores[..., ::7] = -float("inf")
            idx = m.select_compression_indices(scores, counts, 2048, 4)
            same(gb10.qsa._select(scores, counts), idx)
            same(
                gb10.qsa._selection_mask(idx, n),
                m.build_attention_mask_from_topk(cfg, idx, None, n),
            )
            x = samples(batch, size, 256)
            tail = samples(batch, 4, 256) if n != size else None
            if padding:
                x.fill_(-0.0)
                x[..., 0] = float("nan")
            expected = m.prepare_compression_groups(x, counts, 4, tail)
            for ref, out in zip(
                expected, gb10.qsa._compress(x, counts, tail), strict=True
            ):
                same(ref, out)


@pytest.mark.parametrize("length", [1, 2, 3, 4, 7, 8, 15, 16, 17, 49, 847])
@torch.inference_mode()
@pytest.mark.parametrize("batch", [1, 2, 3, 8])
def test_partial_rotary_and_pitches(gb10, same, length, batch):
    for heads, width in ((1, 128), (4, 128), (2, 256), (16, 256)):
        transpose = width == 256
        layer = m.Qwen4MoeTextRMSNorm(width).bfloat16().cuda().eval()
        layer.weight.normal_()
        x = samples(batch, length, heads, width)
        if heads == 16:
            x = samples(batch, length, 16, 512)[..., :256]
        if heads == 4:
            x = samples(batch, length, 640)[..., :512].view(batch, length, 4, 128)
        cos, sin = samples(2, batch if length % 2 else 1, length, 64)
        if heads == 1:
            state = samples(batch, length + 1, 4, 256)[:, :length]
            cos, sin = state[:, :, 0, 128:192], state[:, :, 0, 192:]
        for edge in (False, True):
            if edge:
                x.view(torch.int16).random_(-32768, 32768)
            baseline = layer(x)
            expected = m.apply_rotary_pos_emb(
                baseline.transpose(1, 2) if transpose else baseline,
                cos=cos,
                sin=sin,
                unsqueeze_dim=1 if transpose else 2,
            )
            same(expected, gb10.norm._rotary(x, layer.weight, cos, sin, transpose))


@pytest.mark.parametrize("n", [49, 5120, 5121, 32768])
@torch.inference_mode()
def test_current_stream_dynamic_cache(gb10, same, n):
    api = gb10.sdpa
    for size in (n, n + 1):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            q, k, v, _ = inputs(size)
            mask = (torch.arange(size + 1, device=q.device) % 3 == 0)[1:].view(
                1, 1, 1, size
            )
            assert api.eligible(q, k, v, mask)
            same(api.decode_attention(q, k, v, mask), reference(q, k, v, mask))
            k[..., 0, 0] = float("nan")
            same(api.decode_attention(q, k, v, mask), reference(q, k, v, mask))


@pytest.mark.parametrize("n", [128, 129, 385, 5120, 5121, 8193])
@torch.inference_mode()
def test_online_softmax_boundaries(gb10, same, n):
    # One nonzero channel gives controlled logits with no dot-product noise.
    # Exercise entire masked tiles, maxima right at tile boundaries, near-zero
    # rescaling and exact ties, also when a single key starts the final tile.
    q, k, v, mask = inputs(n)
    q.zero_()
    q[..., 0] = 16
    q[:, 1::2, :, 0] = -16
    k.zero_()
    k[..., 0] = -89
    k[..., ::128, 0] = torch.arange((n + 127) // 128, device="cuda") * 0.125
    k[..., 127::128, 0] = -87
    v[..., ::2].mul_(1e36)
    v[..., 1::2].mul_(1e-38)
    for start in (0, 128, n - 1, n):
        mask[:] = torch.arange(n, device=q.device) >= start
        assert gb10.sdpa.eligible(q, k, v, mask)
        same(gb10.sdpa.decode_attention(q, k, v, mask), reference(q, k, v, mask))


@pytest.mark.parametrize("component", ["sdpa", "shared", "experts"])
@torch.inference_mode()
def test_one_bad_bit_disables_backend(gb10, same, component):
    from importlib import import_module

    checks = import_module(gb10.__package__ + ".checks")
    owner, method = {
        "sdpa": (gb10.sdpa, "_decode"),
        "experts": (gb10.experts, "_project"),
        "shared": (gb10.sdpa, "_shared"),
    }[component]
    original = getattr(owner, method)
    device = torch.device("cuda", torch.cuda.current_device())
    state = torch.cuda.get_rng_state()

    def corrupt(*args, **kwargs):
        result = original(*args, **kwargs)
        result.view(torch.int16).flatten()[0] ^= 1
        return result

    with (
        patch.object(checks, "_results", {}),
        patch.object(owner, method, side_effect=corrupt) as probe,
    ):
        assert not checks.qualified(component, device)
        assert not checks.qualified(component, device)
        assert torch.equal(state, torch.cuda.get_rng_state())
        if component == "sdpa":
            args = inputs(127)
            same(gb10.sdpa.decode_attention(*args), reference(*args))
        assert probe.call_count == 1


@torch.inference_mode()
def test_unaligned_and_strided_inputs_fall_back(gb10, same):
    args = inputs(49)
    for idx in range(3):
        x = args[idx]
        for skip in (1, 2):
            space = torch.empty(1 + x.numel() * skip, device=x.device, dtype=x.dtype)
            sample = space[1::skip].view_as(x)
            sample.copy_(x)
            modified = list(args)
            modified[idx] = sample
            assert not gb10.sdpa.eligible(*modified)
            same(gb10.sdpa.decode_attention(*modified), reference(*modified))


@pytest.mark.parametrize("batch", [2, 3, 4, 5, 8])
@torch.inference_mode()
def test_batched_dispatch_mask_and_boundaries(gb10, same, batch):
    """A different mask per row, including silent rows and both grid changes."""
    api = gb10.sdpa
    boundary = min(5120, 10240 // batch)
    for n in (1, 129, 847, 1024, 1025, boundary, boundary + 1, 16384, 16385):
        q = samples(batch, 16, 1, 256)
        k, v = samples(batch, 2, n, 256), samples(batch, 2, n, 256)
        mask = torch.rand((batch, 1, 1, n), device=q.device) > 0.25
        mask[0].zero_()
        mask[-1, ..., : n // 3] = False
        args = (q, k, v, mask)
        use_kernel = batch != 5 and (batch != 8 or n <= 1024)
        assert api.eligible(*args) == use_kernel
        expected = reference(*args)
        with (
            patch.object(api, "_decode", wraps=api._decode) as op,
            patch.object(
                torch.nn.functional,
                "scaled_dot_product_attention",
                wraps=torch.nn.functional.scaled_dot_product_attention,
            ) as fallback,
        ):
            same(api.decode_attention(*args), expected)
            assert (op.call_count, fallback.call_count) == (
                int(use_kernel),
                int(not use_kernel),
            )


@pytest.mark.parametrize("component", ["sdpa", "experts"])
@torch.inference_mode()
def test_checks_are_per_batch(gb10, component):
    from importlib import import_module

    checks = import_module(gb10.__package__ + ".checks")
    device = torch.device("cuda", torch.cuda.current_device())
    state = torch.cuda.get_rng_state()
    with (
        patch.object(checks, "_results", {}),
        patch.object(checks, "_check", wraps=checks._check) as probe,
    ):
        for batch in (2, 3, 2, 8, 8, 1):
            assert checks.qualified(component, device, batch)
        assert [call.args[-1] for call in probe.call_args_list] == [2, 3, 8, 1]
    assert torch.equal(state, torch.cuda.get_rng_state())


@torch.inference_mode()
def test_unaligned_packed_inputs_use_sdpa(gb10, same):
    api = gb10.sdpa
    args = list(inputs(257))
    for i in (0, 1, 2):
        original = args[i]
        args[i] = samples(original.numel() + 1)[1:].view_as(original)
        assert not api.eligible(*args)
        same(api.decode_attention(*args), reference(*args))
        args[i] = original


@pytest.mark.parametrize(
    "tokens,n",
    [(2, 2), (49, 49), (128, 512), (5, 847), (4, 1803), (3, 2052), (64, 8192)],
)
@torch.inference_mode()
def test_shared_kv(gb10, same, tokens, n):
    api = gb10.sdpa
    from transformers.integrations.sdpa_attention import repeat_kv

    for transpose in (False, True):
        q = samples(1, 16, tokens, 256)
        k = samples(1, 2, n, 256)
        v = (
            samples(1, n, 2, 256).transpose(1, 2)
            if transpose
            else samples(1, 2, n, 256)
        )
        mask = torch.rand((1, 1, tokens, n), device=q.device) > 0.2
        mask[..., 0, :] = False
        assert api.can_share(q, k, v, mask) == (n >= 256 and tokens <= min(512, n // 2))
        for extreme in (False, True):
            if extreme:
                q.view(torch.int16).random_(-32768, 32768)
                v.view(torch.int16).random_(-32768, 32768)
            gold = torch.nn.functional.scaled_dot_product_attention(
                q, repeat_kv(k, 8), repeat_kv(v, 8), mask, scale=0.0625
            ).transpose(1, 2)
            out = api._shared(q, k, v, mask)
            assert out.is_contiguous()
            same(gold, out)
        # Preserve both the packed input convention and the backend guard.
        assert not api.can_share(q, k, v, mask.float())
        assert not api.can_share(q[:, :, :1], k, v, mask[:, :, :1])
        assert not api.can_share(q, k, v[:, :1], mask)
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            assert not api.can_share(q, k, v, mask)
