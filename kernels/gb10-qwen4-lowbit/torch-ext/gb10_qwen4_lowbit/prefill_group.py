"""Share routed expert and output weight reads during independent prefills.

Every prompt has its own position ids, attention, state, router and hidden
projections. The per-token top eight never mix across prompts. Split the
routed result back before adding the shared expert and applying the gate.
"""

from contextvars import ContextVar
from types import SimpleNamespace

import torch
import triton
import triton.language as tl

from . import front

_PADDED = ContextVar("gb10_group_schedule", default=False)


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


def _request(text, ids, cache=None):
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        create_compression_mask,
        create_recurrent_attention_mask,
    )

    # Follow the unpadded text-only prefix of Qwen4MoeTextModel.forward.
    # DynamicCache belongs to a request, never to the packed matrix.
    x = text.embed_tokens(ids)
    config = text.config
    fixed = cache is not None
    if not fixed:
        cache = DynamicCache(config=config)
    masks = {
        "config": config,
        "inputs_embeds": x,
        "attention_mask": None if fixed else torch.ones_like(ids),
        "cache": cache,
    }
    indexed = create_compression_mask(**masks)
    conv = None if fixed else create_recurrent_attention_mask(**masks)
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


def _partition(ids, lengths):
    """Keep *each* local sort. The medium kernel uses the position within the run."""
    if not (
        2 <= len(lengths) <= 16
        and all(type(n) is int and n >= 13 for n in lengths)
        and sum(lengths) <= 2048
        and ids.shape == (sum(lengths), 8)
        and ids.dtype == torch.long
    ):
        raise ValueError("Invalid private prompt routing shape")
    valid = ((ids >= 0) & (ids < 256)).all()
    # Even for a corrupted label we only index within allocated buffers.
    # The plan's single host transfer will reject it before any projection.
    labels, indices = [], []
    offset = 0
    for request, rows in enumerate(ids.clamp(0, 255).split(lengths)):
        keys, order = rows.flatten().sort()
        labels.append(keys + request * 256)
        indices.append(order + offset)
        offset += order.numel()
    keys = torch.cat(labels)
    counts = torch.zeros(len(lengths) * 256, device=ids.device, dtype=torch.int32)
    counts.scatter_add_(0, keys, torch.ones_like(keys, dtype=torch.int32))
    # Short and long share one MMA order for both projections. The other
    # groups keep their exact local sizes, row positions and tile offsets.
    share = ((counts >= 2) & (counts <= 16)) | (counts > 80)
    target = torch.where(share[keys], keys % 256, keys + 256)
    perm = target.argsort(stable=True)
    keep = torch.where(share, 0, counts)
    pool = (counts - keep).view(-1, 256).sum(0, dtype=torch.int32)
    return torch.cat(indices)[perm], torch.cat((pool, keep)), valid


@triton.jit
def _lists(
    Counts, Jobs, Sizes, S: tl.constexpr, P: tl.constexpr, cluster: tl.constexpr
):
    # Slot 0..255 pools only groups using the one-accumulator MMA path.
    # Other slots carry an independent prompt number in bits 16..20.
    seq = tl.arange(0, P)
    if cluster:
        # Each job still names its original prompt and offsets. The grid
        # visits adjacent copies of the same weight before moving on.
        slot = (seq % (S // 256)) * 256 + seq // (S // 256)
    else:
        slot = seq
    count = tl.load(Counts + slot, mask=seq < S, other=0)
    part = tl.program_id(0)
    private = slot >= 256
    limit = tl.where(part == 2, 80, 32)
    if part == 0:
        length = (count == 1).to(tl.int32)
    elif part == 1:
        length = ((count >= 2) & (count <= 16)).to(tl.int32)
    elif part < 4:
        length = tl.where(
            private & (count >= 17) & (count <= limit), tl.cdiv(count, 32), 0
        )
    else:
        # A pool of short groups can total 17..80 rows. It must *not*
        # switch to the medium kernel, which has three accumulators.
        lower = tl.where(private, tl.where(part == 4, 80, 32), 16)
        length = tl.where(count > lower, tl.cdiv(count, 64), 0)
    start = tl.cumsum(length, 0) - length
    tl.store(Sizes + part, tl.sum(length, 0))
    base = Jobs + part * 4096 + start
    if part == 0:
        tl.store(base, slot, mask=length > 0)
    else:
        word = (slot % 256) | ((slot // 256) << 16)
        for i in range(tl.max(length, 0)):
            tl.store(base + i, word | (i << 8), mask=i < length)


def _job_bounds(lengths):
    """Six static limits for padded per-prompt queues. One job per row at worst."""
    if not (
        type(lengths) is tuple
        and 2 <= len(lengths) <= 16
        and all(type(n) is int and n >= 13 for n in lengths)
        and sum(lengths) <= 2048
    ):
        raise ValueError(
            "Use 2..16 unpadded prompts with 13..2048 tokens each, at most 2048 total"
        )
    n = 8 * sum(lengths)
    # Each prompt can keep a distinct singleton per expert. Only the
    # pooled table can have counts in 2..16. Private medium up groups
    # start at 17, 33 and 65 for one, two and three tiles respectively.
    # Private medium down uses exactly one tile for 17..32. Both long
    # paths include pooled groups of 17..80, hence the 17 denominator.
    return (
        sum(min(256, 8 * k) for k in lengths),
        min(256, n // 2),
        n // 16,
        n // 17,
        n // 17,
        n // 17,
        n,
        n,
    )


def schedule(ids, lengths, *, cluster=True):
    if type(cluster) is not bool:
        raise ValueError("Expected a boolean prefill order")
    if cluster:
        front._hit("cluster_plan")
    indices, counts, valid = _partition(ids, lengths)
    offsets = counts.cumsum(0, dtype=torch.int32)
    # At most 16 * 256 private singletons, 256 pooled short jobs, and
    # at most 16,384/16 jobs in any other list. Each run <= 2,048.
    padded = _PADDED.get()
    pending = front._PENDING.get()
    if padded and (pending is None or not cluster):
        raise RuntimeError("Use a private ordered prefill for the padded schedule")
    jobs = counts.new_full((6, 4096), -1) if padded else counts.new_empty((6, 4096))
    sizes = counts.new_empty(6)
    n = counts.numel()
    _lists[(6,)](
        counts, jobs, sizes, n, triton.next_power_of_2(n), cluster, num_warps=8
    )
    if padded:
        limits = _job_bounds(lengths)
        # Queue consumers ignore all -1 sentinels. Any invalid ID or
        # incorrect extent poisons the deferred record for this layer.
        bound = limits[6]
        extent = torch.where(valid & (offsets[-1] == bound), offsets[-1], -1)
        pending.append(torch.cat((sizes, extent.view(1), counts.amax().view(1))))
        front._hit("packed_device_jobs")
        return indices, (offsets, jobs.unbind(), limits, 32, 64)
    info = torch.cat(
        (sizes, offsets[-1:], counts.amax().view(1), valid.int().view(1))
    ).tolist()
    front._hit("job_transfer")
    if not info.pop() or info[6] != ids.numel() or max(info[:6]) > 4096:
        raise ValueError("Invalid per-request expert schedule")
    return indices, (offsets, jobs.unbind(), info, 32, 64)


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
    lengths = tuple(x.size(0) for x in inputs)
    token = front._PROMPTS.set(lengths)
    try:
        all_rows = op.experts(torch.cat(inputs), torch.cat(routes), torch.cat(gates))
    finally:
        front._PROMPTS.reset(token)
    parts = all_rows.split(lengths)
    return [
        (part + other).unsqueeze(0) for part, other in zip(parts, local, strict=True)
    ]


def _heads(runner, rows, *, share=True):
    """Share the final projection across independent prompts, one row each."""
    from . import pairs
    from .dense import PackedLinear

    op = runner.model.lm_head
    if type(share) is not bool or not 2 <= len(rows) <= 16:
        raise ValueError("Expected a group of 2..16 prompt features")
    if not (
        share
        and type(op) is PackedLinear
        and (op.packed.bits == 12 or (op.packed.bits == 4 and op.packed.group == 32))
        and getattr(op.packed, "lane_words", False)
        and op.packed.shape == (97, 2560, 2048)
    ):
        return tuple(op(x) for x in rows)
    if (
        op.training
        or op._storage != op._signature()
        or runner.front is None
        or any(
            x.shape != (1, 1, 2048)
            or x.device != op.packed.low.device
            or x.dtype != torch.bfloat16
            or x.is_neg()
            for x in rows
        )
    ):
        raise ValueError("Incompatible prefill output projection")
    # pairs.project preserves the per-row reduction including padding.
    # No row is an input to any other prompt's output or cache.
    scores = pairs.project(runner.front, torch.cat(rows), op.packed)
    front._hit("shared_prompt_head")
    return scores.split(1)


def packed(
    runner,
    prompts,
    *,
    caches=None,
    deferred=None,
    projections=None,
    retain_hidden=False,
    before_layer=None,
):
    """Private, already validated GB10 text path, at most 2,048 rows in all."""
    if not (
        2 <= len(prompts) <= 16
        and all(x.size(1) >= 13 for x in prompts)
        and sum(x.size(1) for x in prompts) <= 2048
    ):
        raise ValueError("Expected a bounded group of ordinary unpadded prompts")
    if before_layer is not None and (
        not callable(before_layer)
        or not retain_hidden
        or caches is not None
        or deferred is not None
        or projections is not None
        or _PADDED.get()
    ):
        raise ValueError("Only ordinary fresh MTP prompts allow prefix steps")
    layout = None
    gate_plan = None
    if projections is not None:
        from .prefill_join import eligible

        if caches is not None or deferred is not None or _PADDED.get():
            raise ValueError("Use independent fresh prompts for shared projections")
        sizes = tuple(x.size(1) for x in prompts)
        if not eligible(sizes, exact=projections.exact):
            projections = None
        elif projections.chunks:
            from . import prefill_chunk

            if not projections.flat:
                layout = prefill_chunk.plan(sizes, runner.device, quartet=retain_hidden)
            if layout is None and retain_hidden and projections.ragged:
                layout = prefill_chunk.plan_rows(sizes, runner.device, quartet=True)
            if projections.pair is not None:
                from . import prompt_gate

                if not isinstance(layout, prefill_chunk.Rows):
                    raise ValueError(
                        "Use fresh packed prompts with coefficient sharing"
                    )
                gate_plan = prompt_gate.Plan(sizes, runner.device)
    if caches is not None and not _PADDED.get():
        raise ValueError("Only a private captured group owns preallocated caches")
    if caches is None:
        caches = [None] * len(prompts)
    with front.active(runner.front, prompts[0], deferred=deferred):
        requests = [
            _request(runner.text, x, cache)
            for x, cache in zip(prompts, caches, strict=True)
        ]
        for index, layer in enumerate(runner.text.layers):
            if before_layer is not None:
                before_layer(index)
            inputs = (
                [_attend(layer, req) for req in requests]
                if projections is None
                else projections.attend(layer, requests, sizes, layout, gate_plan)
            )
            for req, output in zip(requests, _experts(layer.mlp, inputs), strict=True):
                req.x = front._inject(req.x, output, req.factors)
        rows = [runner.text.hyper_connection_mixer(req.x)[:, -1:] for req in requests]
        scores = _heads(runner, rows)
        result = [
            SimpleNamespace(cache=req.cache, logits=logits)
            for req, logits in zip(requests, scores, strict=True)
        ]
        if retain_hidden:
            for row, req in zip(result, requests, strict=True):
                row.hidden = req.x
        return result


def qualify(group, *, projections=None):
    """Exercise varying lengths once. No user inputs or reference in production."""
    from .batch import _expert_layout
    from .stream import _check

    runner = group.runner
    if not _expert_layout(runner):
        raise ValueError("Use lossless, cyclic or microscaled grouped experts")
    if projections is not None and projections.chunks:
        # Use dummy prompts at both boundaries. No per-request recomputation.
        for ns in (
            (33, 34, 39, 40, 45, 57, 63, 64),
            (65, 66, 95, 96, 97, 108, 120, 128),
        ):
            _qualify_lengths(group, projections, ns, _check)
            _qualify_lengths(group, projections, ns * 2, _check)
        return
    _qualify_lengths(
        group,
        projections,
        (13, 67, 120, 139)
        if projections is None
        else (33, 64, 65, 96, 97, 129, 327, 512)
        if projections.exact
        else (33, 64, 65, 96, 97, 128),
        _check,
    )


def _qualify_lengths(group, projections, lengths, check):
    runner = group.runner
    seeds = [
        (torch.arange(n, device=runner.device) * 91 + j + 241).view(1, n)
        for j, n in enumerate(lengths[: group.width])
    ]
    actual = (
        packed(runner, seeds)
        if projections is None
        else packed(runner, seeds, projections=projections)
    )
    for j, (ids, out) in enumerate(zip(seeds, actual, strict=True)):
        slot = group.slots[j]
        slot._load(out.cache, ids.size(1))
        ref = runner._prefill(ids)
        check(out.logits, ref.logits, "prefill head")
        for name, x, y in slot._views(ref.cache):
            check(x, y, "prefill " + name)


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
            plan = getattr(group, "_prefill_groups", {}).get(tuple(lengths[a:b]))
            projections = getattr(group, "_prompt_projections", None)
            if projections is not None:
                rows = packed(runner, prompts[a:b], projections=projections)
            elif plan is None:
                rows = packed(runner, prompts[a:b])
            else:
                rows = plan.replay(prompts[a:b])
        for i, item in enumerate(rows, start=a):
            group.slots[slots[i]]._load(item.cache, lengths[i])
            yield item.logits
        del rows, item
