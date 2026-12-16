"""Share only the routed expert reads of independently prefilling prompts.

Every prompt has its own position ids, attention, state, router and dense
projections. The per-token top eight never mix across prompts. Split the
routed result back before adding the shared expert and applying the gate.
"""

from types import SimpleNamespace

import torch

from . import front


def spans(lengths, width):
    """Consecutive requests only. Never pack a short decode-style projection."""
    if type(width) is not int or not 1 <= width <= 16:
        raise ValueError("Use a prefill group of 1..16 requests")
    start = 0
    total = 0
    for end, n in enumerate(lengths):
        if type(n) is not int or n <= 0:
            raise ValueError("Expected positive prompt lengths")
        if start < end and (end - start == width or n < 13 or total + n > 2048):
            yield start, end
            start = end
            total = 0
        if n < 13 or n > 2048:
            yield end, end + 1
            start = end + 1
            total = 0
        else:
            total += n
    if start < len(lengths):
        yield start, len(lengths)


def _request(text, ids):
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        create_compression_mask,
        create_recurrent_attention_mask,
    )

    # Follow the unpadded text-only prefix of Qwen4MoeTextModel.forward.
    # DynamicCache belongs to a request, never to the packed matrix.
    x = text.embed_tokens(ids)
    config = text.config
    cache = DynamicCache(config=config)
    masks = {
        "config": config,
        "inputs_embeds": x,
        "attention_mask": torch.ones_like(ids),
        "cache": cache,
    }
    indexed = create_compression_mask(**masks)
    conv = create_recurrent_attention_mask(**masks)
    ple = ids
    if conv is not None:
        eos = config.eos_token_id
        ple = torch.where(conv.bool(), ids, eos[0] if isinstance(eos, list) else eos)
    pos = torch.arange(ids.size(1), device=ids.device).view(1, 1, -1).expand(3, 1, -1)
    return SimpleNamespace(
        cache=cache,
        ple=ple,
        angles=text.rotary_emb(x, pos),
        indexed=indexed,
        conv=conv,
        x=x.repeat(1, 1, config.hc_count),
    )


def _attend(layer, req):
    x = req.x
    if layer.ple is not None:
        x = x + layer.ple(x, req.ple, req.cache, conv_mask=req.conv)
    y, skip, factors = layer.attn_hyper_connection(x)
    if layer.layer_type == "linear_attention":
        update = layer.linear_attn(y, cache=req.cache, attention_mask=req.conv)
    else:
        update, _ = layer.self_attn(
            hidden_states=y,
            position_embeddings=req.angles,
            attention_mask=req.indexed,
            cache=req.cache,
        )
    x = front._inject(skip, update, factors)
    y, req.x, req.factors = layer.mlp_hyper_connection(x)
    return y.view(-1, 2048)


def _experts(op, inputs):
    # Preserve all individual GEMM and topk dispatch shapes. Only the routed
    # experts use the grouped GB10 MMA jobs and original per-row reductions.
    local = []
    gates = []
    routes = []
    for x in inputs:
        shared = op.shared_expert(x)
        _, weights, ids = op.gate(x)
        local.append(torch.sigmoid(op.shared_expert_gate(x)) * shared)
        gates.append(weights)
        routes.append(ids)
    all_rows = op.experts(torch.cat(inputs), torch.cat(routes), torch.cat(gates))
    parts = all_rows.split([x.size(0) for x in inputs])
    return [
        (part + other).unsqueeze(0) for part, other in zip(parts, local, strict=True)
    ]


def packed(runner, prompts):
    """Private, already validated GB10 text path, at most 2,048 rows in all."""
    if not (
        2 <= len(prompts) <= 16
        and all(x.size(1) >= 13 for x in prompts)
        and sum(x.size(1) for x in prompts) <= 2048
    ):
        raise ValueError("Expected a bounded group of ordinary unpadded prompts")
    with front.active(runner.front, prompts[0]):
        requests = [_request(runner.text, x) for x in prompts]
        for layer in runner.text.layers:
            inputs = [_attend(layer, req) for req in requests]
            for req, output in zip(requests, _experts(layer.mlp, inputs), strict=True):
                req.x = front._inject(req.x, output, req.factors)
        results = []
        for req in requests:
            top = runner.text.hyper_connection_mixer(req.x)
            scores = runner.model.lm_head(top[:, -1:])
            results.append(SimpleNamespace(cache=req.cache, logits=scores))
    return results


def qualify(group):
    """Exercise varying lengths once. No user inputs or reference in production."""
    from .stream import _check

    runner = group.runner
    seeds = [
        (torch.arange(n, device=runner.device) * 91 + j + 241).view(1, n)
        for j, n in enumerate((13, 67, 120, 139)[: group.width])
    ]
    actual = packed(runner, seeds)
    for j, (ids, out) in enumerate(zip(seeds, actual, strict=True)):
        slot = group.slots[j]
        slot._load(out.cache, ids.size(1))
        ref = runner._prefill(ids)
        _check(out.logits, ref.logits, "prefill head")
        for name, x, y in slot._views(ref.cache):
            _check(x, y, "prefill " + name)


def load(group, slots, prompts, begin=None):
    """Yield scores in admission order, initializing only the named slots."""
    if len(slots) != len(prompts):
        raise ValueError("Mismatched slots and prompts")
    runner = group.runner
    lengths = [x.size(1) for x in prompts]
    for a, b in spans(lengths, group.prefill_group):
        if begin:
            for j in slots[a:b]:
                begin(j)
        if b == a + 1:
            rows = [runner._prefill(prompts[a])]
        else:
            rows = packed(runner, prompts[a:b])
        for i, item in enumerate(rows, start=a):
            group.slots[slots[i]]._load(item.cache, lengths[i])
            yield item.logits
        del rows, item
