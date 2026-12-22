"""Keep independent histories while sharing selected BF16 prompt projections.

Private path for the pinned, unpadded W3 and lossless text decoders. Only eligible prompt
groups use it. No cached prefix or padded CUDA graph reaches this code.
"""

from importlib import import_module

import torch
import torch.nn.functional as F

from . import checks, dense, front, prefill_chunk, prefill_cut


def eligible(lengths, *, exact=False):
    limit = 512 if exact else 128
    return (
        type(exact) is bool
        and 2 <= len(lengths) <= 16
        and all(type(v) is int and 33 <= v <= limit for v in lengths)
        and sum(lengths) <= 2048
    )


def _linear(m, shape, device):
    w = getattr(m, "_gb10_prompt_weight", None)
    return (
        type(m) is dense.PackedLinear
        and not m.training
        and m._signature() == m._storage
        and "forward" not in vars(m)
        and w is not None
        and w.shape == shape
        and prefill_cut._eligible(w, device)
    )


def _attention_format(w, role, *, exact, vector):
    """Validate the storage behind each retained BF16 projection."""
    from . import lossless, qkv
    from .symmetric import Symmetric

    if vector:
        # load_lossless followed by prepare_(rust_vector_attn=True)
        # turns all three Verbatim matrices into exponent tiles. The
        # prompt path still consumes their restored BF16 matrices.
        kind, shape = (
            (qkv.QKV, qkv.QKV.shape)
            if role == "in_proj_qkv"
            else (qkv.Projection, qkv.EXTRA[role])
        )
        return (
            exact
            and type(w) is kind
            and w.bits == 11
            and w.shape == shape
            and w.tiles.vectorized is True
        )
    return type(w) is (lossless.Verbatim if exact else Symmetric) and w.bits == (
        12 if exact else 8
    )


class _GatePair:
    """Pinned, immutable projections of the same fresh text decoder."""

    def __init__(self, layers, device, mode):
        from . import prompt_gate

        self.binding = prompt_gate.qualify(device)
        self.tables = {}
        self.mode = mode
        self.table_bytes = 0
        shared = None
        for layer in layers:
            if layer.layer_type != "linear_attention":
                continue
            op = layer.linear_attn
            for m in (op.in_proj_a, op.in_proj_b):
                if (
                    type(m) is not torch.nn.Linear
                    or m.training
                    or m.bias is not None
                    or "forward" in vars(m)
                    or m._forward_hooks
                    or m._forward_pre_hooks
                    or not prompt_gate._valid(m.weight, (32, 2048), device)
                ):
                    raise ValueError("Use original BF16 gate projections")
            table = None
            if mode != "gate":
                table = prompt_gate.Rates(
                    op.A_log, op.dt_bias, shared=shared, compact=mode == "decay"
                )
                self.table_bytes += table.decay.nbytes
                if shared is None:
                    shared = table.scale
                    self.table_bytes += shared.nbytes
            self.tables[op] = table
        if len(self.tables) != 30:
            raise ValueError("Expected 30 independent DeltaNet coefficient sets")

    def apply(self, op, packed, plan):
        table = self.tables[op]
        if table is not None:
            table.check(op.A_log, op.dt_bias)
        return plan.apply(
            self.binding, packed, op.in_proj_a.weight, op.in_proj_b.weight, table
        )


class Projections:
    def __init__(
        self,
        runner,
        *,
        cuts,
        exact=False,
        chunks=False,
        ragged=False,
        flat=False,
        coefficients=None,
        _cohort_draft=None,
    ):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            Qwen4MoeTextGatedDeltaNet,
            apply_mask_to_padding_states,
            causal_conv1d_forward,
        )

        from . import qkv, trellis
        from .exponent import Exponents

        layers = runner.text.layers
        if (
            type(cuts) is not bool
            or type(exact) is not bool
            or type(chunks) is not bool
            or type(ragged) is not bool
            or type(flat) is not bool
            or (flat and not ragged)
            or (
                coefficients is not None
                and (
                    not flat
                    or type(coefficients) is not str
                    or coefficients not in ("gate", "rates", "decay")
                )
            )
            or (ragged and (not chunks or _cohort_draft is None))
            or (exact and not cuts)
            or (chunks and (not cuts or (exact and _cohort_draft is None)))
            or runner.head is not None
            # Only an MTP cohort may supply its own bound draft. This
            # path always retains each prompt's final hidden stream.
            or runner.predictor is not _cohort_draft
            or (_cohort_draft is not None and (not cuts or _cohort_draft.taps))
            or runner.prefill_bytes <= 0
            or runner.capacity != 2048
            or not checks.supported(runner.device)
            or len(layers) != 40
            or any(
                (type(w) is not Exponents)
                if exact
                else (
                    type(w) is not trellis.Expert
                    or w.bits != 3
                    or not getattr(w, "rust_w3", False)
                )
                for layer in layers
                for w in (layer.mlp.experts.up, layer.mlp.experts.down)
            )
        ):
            raise ValueError(
                "Use matching lossless or W3 experts, retained prompt matrices and 2048 positions"
            )
        # Do not mix the two lossless layouts across layers. Expose the
        # vector layout only on the separately qualified MTP path.
        first = getattr(getattr(layers[0], "linear_attn", None), "in_proj_qkv", None)
        vector = (
            exact
            and _cohort_draft is not None
            and type(getattr(first, "packed", None)) is qkv.QKV
        )
        active = 0
        for layer in layers:
            if layer.layer_type == "linear_attention":
                active += 1
                op = layer.linear_attn
                if not (
                    type(op) is Qwen4MoeTextGatedDeltaNet
                    and not op.training
                    and (
                        not chunks
                        or (
                            op.activation == "silu"
                            and op.conv1d.bias is None
                            and op.conv1d.weight.shape == (8192, 1, 4)
                            and op.conv1d.kernel_size == (4,)
                            and op.conv1d.dilation == (1,)
                            and op.conv1d.groups == 8192
                        )
                    )
                    and (op.key_dim, op.value_dim, op.head_k_dim, op.head_v_dim)
                    == (2048, 4096, 128, 128)
                    and all(
                        _linear(m, shape, runner.device)
                        and _attention_format(
                            m.packed, role, exact=exact, vector=vector
                        )
                        for m, shape, role in (
                            (op.in_proj_qkv, (8192, 2048), "in_proj_qkv"),
                            (op.in_proj_z, (4096, 2048), "in_proj_z"),
                            (op.out_proj, (2048, 4096), "out_proj"),
                        )
                    )
                ):
                    raise ValueError("Use three matching retained DeltaNet projections")
            for op in (layer.attn_hyper_connection, layer.mlp_hyper_connection):
                if (
                    op.training
                    or op.hc_count != 4
                    or op.block_inject_weight is None
                    or not _linear(op.input_mix_weight_up, (8192, 256), runner.device)
                ):
                    raise ValueError("Unsupported hyper-connection mixer")
        if active != 30:
            raise ValueError("Expected 30 linear-attention blocks")
        self.pair = (
            None
            if coefficients is None
            else _GatePair(layers, runner.device, coefficients)
        )
        self.mask = apply_mask_to_padding_states
        self.conv = causal_conv1d_forward
        self.tables = runner.tables
        self.cuts = cuts
        self.chunks = chunks
        self.ragged = ragged
        self.flat = flat
        self.short = (
            import_module(runner.attention.__name__ + ".short_prefill")
            if chunks
            else None
        )
        self.exact = exact
        self.prefill = import_module(runner.attention.__name__ + ".prefill")
        self.gates = import_module(runner.attention.__name__ + ".gates")

    def mix(self, op, inputs, sizes):
        x = torch.cat(inputs, dim=1)
        norm = op.hc_norm(x)
        parts = norm.split(sizes, dim=1)
        # Small-output GEMMs change reduction shape when stacked. Only
        # stack after projection into the low rank, before the expansion.
        hidden = torch.cat([op.input_mix_weight_down(v) for v in parts], dim=1)
        gate = op.input_mix_weight_up(F.silu(hidden / 4))
        factors = torch.cat([op.block_inject_weight(v) for v in parts], dim=1)
        out, weight = self.gates._combine(norm, gate, factors, self.tables)
        return out.split(sizes, dim=1), x, weight

    def _coefficients(self, op, values, packed, plan):
        if self.pair is None:
            a = torch.cat([op.in_proj_a(x) for x in values], dim=1)
            b = torch.cat([op.in_proj_b(x) for x in values], dim=1)
        else:
            if plan is None:
                raise ValueError("Missing the fresh gate schedule")
            a, b = self.pair.apply(op, packed, plan)
            if self.pair.mode != "gate":
                return a, b
        return -op.A_log.float().exp() * F.softplus(a.float() + op.dt_bias), b.sigmoid()

    def linear(self, op, inputs, reqs, sizes, layout, plan=None):
        values = [self.mask(x, r.conv) for x, r in zip(inputs, reqs, strict=True)]
        packed = torch.cat(values, dim=1)
        front._hit("prompt_qkv_z")
        qkv = op.in_proj_qkv(packed)
        z = op.in_proj_z(packed)
        # Even with packed rows, the coefficient reduction belongs to
        # each individual request, including the two narrow split ranges.
        g, beta = self._coefficients(op, values, packed, plan)
        if layout is not None:
            front._hit(
                "prompt_flat"
                if self.flat
                else "prompt_rows"
                if isinstance(layout, prefill_chunk.Rows)
                else "prompt_chunk"
            )
            y = prefill_chunk.run(
                self.short,
                op,
                qkv,
                reqs,
                sizes,
                self.tables[0],
                g,
                beta,
                layout,
                flat=self.flat,
            )
        else:
            outputs = []
            for r, x, decay, scale in zip(
                reqs,
                qkv.split(sizes, dim=1),
                g.split(sizes, dim=1),
                beta.split(sizes, dim=1),
                strict=True,
            ):
                if (
                    r.cache.get_recurrent_states_to_keep(op.layer_idx)
                    or r.cache.get_recurrent_state(op.layer_idx, state_idx=0)
                    is not None
                ):
                    raise ValueError("Only fresh, independent text prompts")
                # Convolution and every 64-token state update stay within
                # one request, even when neighboring requests differ in length.
                t = self.conv(
                    op.conv1d,
                    x.transpose(1, 2),
                    r.cache,
                    op.layer_idx,
                    activation=op.activation,
                ).transpose(1, 2)
                q, k, v = [
                    u.unflatten(-1, (-1, 128))
                    for u in t.split((2048, 2048, 4096), dim=-1)
                ]
                result, state = self.prefill._chunk(q, k, v, decay, scale, None)
                r.cache.update_recurrent_state(state, op.layer_idx)
                outputs.append(result)
            y = torch.cat(outputs, dim=1)
        y = op.norm(y.reshape(-1, 128), z.reshape(-1, 128)).reshape(1, -1, 4096)
        if self.cuts:
            front._hit("prompt_cut")
            return prefill_cut.packed(y, op.out_proj, sizes, wide=self.exact)
        return [op.out_proj(row) for row in y.split(sizes, dim=1)]

    def attend(self, layer, reqs, sizes, layout=None, plan=None):
        front._hit("prompt_projection")
        if layer.ple is not None:
            for r in reqs:
                r.x = r.x + layer.ple(r.x, r.ple, r.cache, conv_mask=r.conv)
        xs, skip, gate = self.mix(
            layer.attn_hyper_connection, [r.x for r in reqs], sizes
        )
        if layer.layer_type == "linear_attention":
            updates = self.linear(layer.linear_attn, xs, reqs, sizes, layout, plan)
        else:
            updates = [
                layer.self_attn(
                    hidden_states=x,
                    position_embeddings=r.angles,
                    attention_mask=r.indexed,
                    cache=r.cache,
                )[0]
                for x, r in zip(xs, reqs, strict=True)
            ]
        mixed = front._inject(skip, torch.cat(updates, dim=1), gate)
        ys, skip, gate = self.mix(
            layer.mlp_hyper_connection, mixed.split(sizes, dim=1), sizes
        )
        for r, x, factors in zip(
            reqs, skip.split(sizes, dim=1), gate.split(sizes, dim=1), strict=True
        ):
            r.x = x
            r.factors = factors
        return [v.view(-1, 2048) for v in ys]
