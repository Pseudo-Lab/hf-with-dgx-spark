"""Guard the one-token adapter against mutable parameters and cache misuse."""

from unittest.mock import patch

import pytest
import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe import modeling_qwen4_moe as m


def linear():
    cfg = m.Qwen4MoeTextConfig(
        indexer_head_dim=128,
        output_gate_type="sigmoid",
        rope_parameters={
            "rope_type": "default",
            "partial_rotary_factor": 0.25,
            "rope_theta": 1e7,
        },
    )
    # Build ordinary, versioned parameters as in from_pretrained.
    with torch.inference_mode(False), torch.no_grad():
        with torch.device("meta"):
            layer = m.Qwen4MoeTextGatedDeltaNet(cfg, layer_idx=0).bfloat16().eval()
        layer.to_empty(device="cuda")
        for param in layer.parameters():
            param.normal_(std=0.023)
        layer.A_log.zero_()
        layer.dt_bias.fill_(-3.0)
    return layer, cfg


@torch.inference_mode()
def test_coefficient_table_domain(gb10, same):
    layer, _ = linear()
    d = gb10.step.decay
    patterns = (
        torch.arange(65536, dtype=torch.int32, device="cuda")
        .short()
        .view(torch.bfloat16)
    )
    expected = (
        -layer.A_log.float().exp()
        * torch.nn.functional.softplus(patterns[:, None].float() + layer.dt_bias)
    ).exp()
    stamp, (table, indices) = d.coefficients(layer)
    same(table.index_select(0, indices), expected)
    assert table.shape == (13056, 32)
    with patch.object(d, "_make", wraps=d._make) as probe:
        assert d.coefficients(layer)[0] == stamp
        assert probe.call_count == 0
        layer.A_log.add_(0.5)
        assert d.coefficients(layer)[0] != stamp
        assert probe.call_count == 1
        # Merging the magnitude tails would change results for this bias.
        layer.dt_bias.fill_(-262144.0)
        assert d.coefficients(layer) is None
        assert d.coefficients(layer) is None
        assert probe.call_count == 2


@pytest.mark.parametrize("batch", [1, 8])
@torch.inference_mode()
def test_decode_cache_and_mutation(gb10, same, batch):
    layer, cfg = linear()
    cache, fast = DynamicCache(config=cfg), DynamicCache(config=cfg)
    inputs = [
        torch.randn(batch, n, 2048, device="cuda", dtype=torch.bfloat16)
        for n in [49, 1, 1, 1, 4, 1]
    ]

    def run(x):
        y = layer(x, cache=cache)
        return [
            t.clone()
            for t in [
                y,
                cache.get_conv_state(0),
                cache.get_recurrent_state(0),
                cache.layers[0].cumulative_length_linear,
            ]
        ]

    def mutate():
        layer.dt_bias.sub_(0.5)

    references = []
    for i, x in enumerate(inputs):
        if i == 3:
            mutate()
        references.append(run(x))
    layer.dt_bias.fill_(-3.0)
    with (
        gb10.optimize(layer),
        patch.object(gb10.delta, "_recurrent", wraps=gb10.delta._recurrent) as step,
    ):
        for i, x in enumerate(inputs):
            if i == 3:
                mutate()
            y = layer(x, cache=fast)
            for ref, out in zip(
                references[i],
                [
                    y,
                    fast.get_conv_state(0),
                    fast.get_recurrent_state(0),
                    fast.layers[0].cumulative_length_linear,
                ],
                strict=True,
            ):
                same(ref, out)
    assert [c.kwargs.get("coefficients") is not None for c in step.call_args_list] == [
        True,
        True,
        False,
        False,
    ]


@torch.inference_mode()
def test_integrity_guards(gb10):
    layer, _ = linear()
    step = gb10.step
    assert step.standard(layer)
    with patch.object(layer.conv1d, "dilation", (2,)):
        assert not step.standard(layer)
    with patch.object(layer, "_hf_hook", object(), create=True):
        assert not step.standard(layer)
    target = layer._kernel_funcs["causal_conv1d_update"]
    with target.register_forward_hook(lambda *args: None):
        assert not step.standard(layer)
    with patch.object(target, "forward", wraps=target.forward):
        assert not step.standard(layer)
    with patch.dict(layer._kernel_funcs, {}, clear=True):
        assert not step.standard(layer)
