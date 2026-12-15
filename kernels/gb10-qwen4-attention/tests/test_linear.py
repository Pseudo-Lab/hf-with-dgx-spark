from unittest.mock import Mock

import pytest
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as m


def samples(*shape):
    return torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * 0.03


def state():
    return torch.randn(1, 32, 128, 128, device="cuda")


@pytest.mark.parametrize(
    "case",
    ["base", "negative_zero", "subnormal", "infinity", "bf16_bits", "state_bits"],
)
@torch.inference_mode()
def test_recurrent(gb10, same, case):
    x = samples(1, 1, 8192)
    q, k, v = [a.view(1, 1, -1, 128) for a in x.split((2048, 2048, 4096), -1)]
    g = -torch.rand(1, 1, 32, device="cuda")
    beta = samples(1, 1, 32).sigmoid()
    s = state()
    if case == "negative_zero":
        q.fill_(-0.0)
        k.zero_()
        v.zero_()
        s.fill_(1.0)
    if case == "subnormal":
        q.fill_(-1.0e-39)
        g.fill_(-12)
        beta.zero_()
        s.fill_(1.0e-16)
    if case == "infinity":
        g.fill_(-float("inf"))
    if case == "bf16_bits":
        x.view(torch.int16).random_(-32768, 32768)
    if case == "state_bits":
        s.view(torch.int32).random_(-(2**31), 2**31)
    args = (q, k, v, g, beta)
    params = {
        "initial_state": s,
        "output_final_state": True,
        "use_qk_l2norm_in_kernel": True,
    }
    expected = m.torch_recurrent_gated_delta_rule(*args, **params)
    original = s.clone()
    fallback = Mock(side_effect=AssertionError)
    actual = gb10.delta.recurrent(fallback, *args, **params)
    same(s, original)
    for a, b in zip(actual, expected, strict=True):
        same(a, b)
    assert actual[1].data_ptr() != s.data_ptr()


@pytest.mark.parametrize("tokens", [1, 2, 4, 49, 63, 64, 65, 127, 128, 129, 257, 847])
@torch.inference_mode()
@pytest.mark.parametrize("batch", [1, 2, 3, 4, 8])
def test_prefill_state(gb10, same, tokens, batch):
    for layout in ("strided", "packed", "cached", "nonfinite"):
        x = samples(batch, 8192, tokens).transpose(1, 2)
        if layout == "packed":
            x = samples(batch, tokens, 8192)
        if layout == "nonfinite":
            x.view(torch.int16).random_(-32768, 32768)
        q, k, v = [
            a.view(batch, tokens, -1, 128) for a in x.split((2048, 2048, 4096), -1)
        ]
        g = samples(batch, tokens, 32).float().abs().neg()
        beta = samples(batch, tokens, 32).sigmoid()
        s = (
            torch.randn(batch, 32, 128, 128, device="cuda")
            if layout == "cached"
            else None
        )
        expected = m.torch_chunk_gated_delta_rule(
            q,
            k,
            v,
            g,
            beta,
            initial_state=s,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        actual = gb10.prefill.prefill(
            Mock(side_effect=AssertionError),
            q,
            k,
            v,
            g,
            beta,
            initial_state=s,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        for a, b in zip(actual, expected, strict=True):
            same(a, b)


@pytest.mark.parametrize("case", ["base", "zero", "bits", "subnormal", "extreme"])
@torch.inference_mode()
@pytest.mark.parametrize("batch", [1, 2, 3, 4, 8])
def test_causal_conv_update(gb10, same, case, batch):
    w = samples(8192, 4)
    x = samples(batch, 49, 8192).transpose(1, 2)
    s = samples(batch, 8192, 4)
    for t in (w, x, s):
        if case == "bits":
            t.view(torch.int16).random_(-32768, 32768)
        if case == "subnormal":
            t.mul_(1.0e-37)
        if case == "zero":
            t.fill_(-0.0)
        if case == "extreme":
            t.mul_(
                torch.exp2(
                    torch.randint(-100, 100, t.shape, device="cuda").float()
                ).bfloat16()
            )
    fast = gb10.conv
    guard = Mock(side_effect=AssertionError)
    for layout in (x, x.contiguous()):
        expected = m.causal_conv1d_fn(layout, w, activation="silu")
        same(expected, fast.causal(guard, layout, w, activation="silu"))
    y = x[:, :, :1].contiguous()
    old = s.clone()
    expected = m.causal_conv1d_update(y, old, w, activation="silu")
    out = fast.decode(guard, y, s, w, activation="silu")
    same(expected, out)
    same(old, s)


@torch.inference_mode()
def test_unsupported_dispatch(gb10):
    fn = Mock(return_value=object())
    x = samples(1, 8192, 1)
    w = samples(8192, 4)
    state = samples(1, 8192, 4)
    assert gb10.conv.decode(fn, x, state, w, activation="relu") is fn.return_value
    assert gb10.conv.causal(fn, x, w, activation="silu", seq_idx=x) is fn.return_value
    assert gb10.delta.recurrent(fn, x, x, x, x, x) is fn.return_value
    assert gb10.prefill.prefill(fn, x, x, x, x, x, chunk_size=16) is fn.return_value
    assert fn.call_count == 4


@pytest.mark.parametrize("length", [1, 2, 3, 4, 8, 16, 49, 257, 8193, 16321, 32768])
@torch.inference_mode()
def test_four_way_mix(gb10, same, length):
    cfg = m.Qwen4MoeTextConfig()
    layer = m.Qwen4MoeTextGatedResidual(cfg).bfloat16().cuda().eval()
    x = samples(1, length, 8192)
    for mode in ("normal", "zero", "extreme"):
        if mode == "zero":
            x.fill_(-0.0)
        if mode == "extreme":
            x.view(torch.int16).random_(-32768, 32768)
        ref = layer(x)
        with gb10.optimize(layer):
            got = layer(x)
        for a, b in zip(ref, got, strict=True):
            same(a, b)
        assert x is got[1]


@torch.inference_mode()
def test_bf16_tables_and_gate_indexing(gb10, same):
    # Include both zeros, both infinities and every NaN encoding.
    pattern = torch.arange(65536, device="cuda", dtype=torch.int32).short()
    x = pattern.view(torch.bfloat16)
    silu, sigmoid, injection = gb10.gates.lookup(x.device)
    same(silu, torch.nn.functional.silu(x))
    same(sigmoid, x.sigmoid())
    same(injection, 2 * (x / 4).sigmoid())

    gates = torch.empty(1, 16, 16, 512, device=x.device, dtype=x.dtype)[..., 256:]
    gates.copy_(x.view_as(gates))
    values = torch.ones_like(gates, memory_format=torch.contiguous_format)
    out = gb10.gates.attention_output(values, gates)
    same(out, (values * gates.sigmoid()).flatten(-2))


@torch.inference_mode()
def test_recurrent_chain_and_immutable_inputs(gb10, same):
    original = state()
    fast = original.clone()
    for i in range(24):
        q, k = samples(2, 1, 1, 16, 128)
        v = samples(1, 1, 32, 128)
        g = -torch.rand(1, 1, 32, device="cuda") * (i % 8)
        if i % 3 == 1:
            g[..., ::2] = -90
        beta = samples(1, 1, 32).sigmoid()
        inputs = q, k, v, g, beta
        before = fast.clone()
        y, updated = gb10.delta._recurrent(*inputs, fast)
        ref, original = m.torch_recurrent_gated_delta_rule(
            *inputs,
            initial_state=original,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
        )
        same(before, fast)
        same(y, ref)
        same(updated, original)
        fast = updated


@pytest.mark.parametrize("batch", [2, 3, 4, 8])
@torch.inference_mode()
def test_batched_recurrent_chain(gb10, same, batch):
    w = samples(8192, 4)
    state = samples(batch, 8192, 4)
    old = state.clone()
    s = torch.randn(batch, 32, 128, 128, device="cuda")
    guard = Mock(side_effect=AssertionError)
    for _ in range(5):
        x = samples(batch, 8192, 1)
        expected = m.causal_conv1d_update(x, old, w, activation="silu")
        out = gb10.conv.decode(guard, x, state, w, activation="silu")
        same(out, expected)
        same(old, state)
        q, k, v = [a.view(batch, 1, -1, 128) for a in out.split((2048, 2048, 4096), 1)]
        g = -torch.rand(batch, 1, 32, device="cuda")
        beta = samples(batch, 1, 32).sigmoid()
        kwargs = {
            "initial_state": s,
            "output_final_state": True,
            "use_qk_l2norm_in_kernel": True,
        }
        expected = m.torch_recurrent_gated_delta_rule(q, k, v, g, beta, **kwargs)
        actual = gb10.delta.recurrent(guard, q, k, v, g, beta, **kwargs)
        same(actual[0], expected[0])
        same(actual[1], expected[1])
        assert actual[0].is_contiguous()
        s = actual[1]
    # A copy with a different batch stride must use the original operation.
    fallback = Mock(return_value=object())
    assert (
        gb10.delta.recurrent(fallback, q.contiguous(), k, v, g, beta, **kwargs)
        is fallback.return_value
    )
    fallback.assert_called_once()
