"""Batch one causal lexical history in the private GB10 verifier.

The two returned histories include the old state and all speculative inputs.
Keep prefix views of these same arrays for a partial commit. They own no
mutable cache storage and include no position beyond the chosen prefix.
"""

import math

import torch

from . import front

GRAMS = "ple_grams"
CONV = "ple_residual"


def _tensor(a, device, shape, dtype):
    return (
        isinstance(a, torch.Tensor)
        and a.layout == torch.strided
        and tuple(a.shape) == shape
        and a.device == device
        and a.dtype == dtype
        and a.is_contiguous()
        and not a.is_neg()
    )


def qualify(layer, binding, *, attention=None):
    from transformers.models.qwen4_moe.modeling_qwen4_moe import (
        Qwen4MoeTextNGramEmbedding,
        Qwen4MoeTextRMSNorm,
    )

    embedding = layer.ple_embedding
    device = layer.key_proj.weight.device
    conv = layer.conv1d
    if not (
        binding is not None
        and type(embedding) is Qwen4MoeTextNGramEmbedding
        and embedding.layer_idx == 1
        and embedding.ngram_size == 3
        and embedding.context_len == 2
        and embedding.heads_per_ngram == 8
        and embedding.eos_token_id == 248044
        and "forward" not in vars(embedding)
        and "_shift_right_ignore_eos" not in vars(embedding)
        and device.type == "cuda"
        and device.index == torch.cuda.current_device()
        and _tensor(embedding.layer_multipliers, device, (3,), torch.int64)
        and _tensor(embedding.ngram_heads_vocab_sizes, device, (16,), torch.int64)
        and _tensor(embedding.ngram_heads_offsets, device, (16,), torch.int64)
        and all(
            type(norm) is Qwen4MoeTextRMSNorm
            and norm.eps == 1e-6
            and norm.group_size == 2048
            and not norm.training
            and (
                "forward" not in vars(norm)
                or (
                    attention is not None
                    and getattr(norm.forward, "_gb10_target", None)
                    is attention.norm.rms
                )
            )
            and "_norm" not in vars(norm)
            and _tensor(norm.weight, device, (8192,), torch.bfloat16)
            for norm in (layer.norm_key, layer.norm_query, layer.norm_conv)
        )
        and type(conv) is torch.nn.Conv1d
        and layer.short_conv_state_len == 9
        and conv.dilation == (3,)
        and conv.bias is None
        and _tensor(conv.weight, device, (8192, 1, 4), torch.bfloat16)
    ):
        raise ValueError("Expected the frozen Qwen4 PLE on the current GB10 device")
    # Reject a table from a different tokenizer before capturing any graph.
    if not (
        embedding.ngram_heads_vocab_sizes.tolist() == embedding.head_vocab_sizes
        and embedding.ngram_heads_offsets.tolist() == embedding.head_offsets
        and all(
            0 < v <= (2**63 - 1) // 248320 for v in embedding.layer_multipliers.tolist()
        )
        and embedding.total_vocab_size <= embedding.ngram_embedding.num_embeddings
    ):
        raise ValueError("Unexpected n-gram table or hash coefficients")


def _grams(binding, seq, embedding, *, linked=False):
    n = seq.numel() - 2
    if not (
        (1 <= n <= 16 or (linked is True and n in (32, 64, 128, 256, 512, 1024)))
        and _tensor(seq, embedding.layer_multipliers.device, (1, n + 2), torch.long)
    ):
        raise ValueError("Expected two history IDs and one to sixteen new IDs")
    _, functions, launch = binding
    ids = seq.new_empty((n, 1, 16))
    launch(
        functions[GRAMS],
        n,
        16,
        seq,
        embedding.layer_multipliers,
        embedding.ngram_heads_vocab_sizes,
        embedding.ngram_heads_offsets,
        ids,
    )
    front._hit(GRAMS)
    return ids


def _residual(binding, all_states, weight, table, z, x):
    n = x.size(0)
    device = weight.device
    if not (
        1 <= n <= 16
        and _tensor(all_states, device, (1, 8192, n + 9), torch.bfloat16)
        and _tensor(table, device, (65536,), torch.bfloat16)
        and _tensor(z, device, (n, 1, 8192), torch.bfloat16)
        and _tensor(x, device, (n, 1, 8192), torch.bfloat16)
    ):
        raise ValueError("Expected a contiguous PLE filter history on GB10")
    _, functions, launch = binding
    out = torch.empty_like(x)
    launch(functions[CONV], n * 32, 256, all_states, weight, table, z, x, out)
    front._hit(CONV)
    return out


def _norm(attention, x, weight):
    # ATen selects its FP32 reduction tree from the *logical* row
    # count. The reference always has four groups, even when the
    # speculative verifier handles 16 tokens in one invocation. Keep
    # its 128-lane fold, including on the strided K half of (K,V).
    out = x.new_empty(x.shape)
    attention.norm._rms[(x.size(0) * 4,)](
        x,
        weight,
        out,
        2048,
        128,
        4,
        2048,
        x.stride(0),
        4,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


def _gate(attention, layer, x, y):
    k, v = y.split((8192, 2048), -1)
    product = _norm(attention, k, layer.norm_key.weight) * _norm(
        attention, x, layer.norm_query.weight
    )
    # The dot reduction must also have the same logical shape as
    # _condition, including when mixed exponents nearly cancel.
    pieces = product.view(x.size(0), 1, 4, 2048).split(1)
    parts = [p.sum(-1, keepdim=True) for p in pieces]
    score = (torch.cat(parts) if len(parts) > 1 else parts[0]) / math.sqrt(2048)
    logits = score.abs().clamp_min(1e-6).sqrt() * score.sign()
    z = (logits.sigmoid() * v.unsqueeze(-2)).flatten(-2)
    return z, _norm(attention, z, layer.norm_conv.weight)


def window(runner, layer, x, ids, undo, *, early=None):
    from .lexical import projections

    n = ids.size(0)
    cache = runner.private
    embedding = layer.ple_embedding
    # Both counters belong to PLE. Neither advances the recurrent layer clock.
    tokens = cache.get_conv_state(1, 2)
    states = cache.get_conv_state(1, 1)
    if not (
        1 <= n <= 16
        and len(undo) in (n - 1, n)
        and _tensor(x, embedding.layer_multipliers.device, (n, 1, 8192), torch.bfloat16)
        and _tensor(ids, x.device, (n, 1), torch.long)
        and _tensor(tokens, x.device, (1, 2), torch.long)
        and _tensor(states, x.device, (1, 8192, 9), torch.bfloat16)
        and not cache.layers[1].record_past
    ):
        raise ValueError("Expected warmed private GB10 histories for one request")
    history = cache.update_conv_state(
        ids.view(1, n), 1, state_idx=2, conv_kernel_size=2
    )
    if early is None:
        keys = _grams(runner.front, history, embedding)
        rows = embedding.ngram_embedding(keys).view(n, 1, 2048)
    else:
        rows = early.take(layer, n)
    y = (
        rows
        if early is not None and early.projected
        else projections(rows, layer.key_proj.weight, layer.value_proj.weight)
    )
    z, normalized = _gate(runner.attention, layer, x, y)
    values = normalized.view(1, n, 8192).transpose(1, 2)
    all_states = cache.update_conv_state(values, 1, state_idx=1, conv_kernel_size=9)
    result = _residual(
        runner.front, all_states, layer.conv1d.weight, runner.tables[0], z, x
    )
    for j, changes in enumerate(undo):
        changes.append((tokens, history[:, j + 1 : j + 3]))
        changes.append((states, all_states[:, :, j + 1 : j + 10]))
    return result
