"""Private serial GB10 target with optional exact greedy block verification."""

from contextlib import ExitStack

import torch

from . import dense, target
from .decoder import Decoder
from .draft import Predictor, Proposal
from .model import PackedExperts
from .parallel import WIDTHS, Parallel, width_for
from .replay import _hooks, _same

_EOS = (248044, 248046)


def accepted(proposed, choices, fixed):
    """Return the verified length, including the first correction or bonus."""
    if len(choices) != len(proposed) + 1:
        raise ValueError("Incomplete target block")
    take = 1
    for guess, actual in zip(proposed, choices[:-1], strict=True):
        if guess != actual or (not fixed and actual in _EOS):
            break
        take += 1
    return take


def _valid(layer, shape, device):
    w = layer.weight
    return (
        type(layer) is torch.nn.Linear
        and layer.bias is None
        and "forward" not in vars(layer)
        and w.shape == shape
        and w.dtype == torch.bfloat16
        and w.device == device
        and w.is_contiguous()
        and not w.is_neg()
    )


def _layout(model):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m

    text = model.model.language_model
    dev = text.embed_tokens.weight.device
    ple = text.layers[1].ple
    if not (
        type(ple) is m.Qwen4MoeTextPLELayer
        and ple.layer_idx == 1
        and ple.hc_count == 4
        and ple.hidden_size == 2048
        and "forward" not in vars(ple)
        and "_short_conv" not in vars(ple)
        and _valid(ple.key_proj, (8192, 2048), dev)
        and _valid(ple.value_proj, (2048, 2048), dev)
    ):
        raise ValueError("Unexpected lexical projection or convolution")
    modules = []
    for owner, attr in dense.targets(model, "extended"):
        op = getattr(owner, attr)
        if not (
            type(op) is dense.PackedLinear
            and op._signature() == op._storage
            and "forward" not in vars(op)
        ):
            raise ValueError("Use prepare_ on the original packed model")
        w = op.packed
        hc = (op.out_features, op.in_features) in dense.HYPER
        if not (
            w.low.device == dev
            and getattr(w, "fragment_words" if hc else "lane_words", False)
            and w.bits in (4, 8, 12)
        ):
            raise ValueError("Expected an interleaved extended dense projection")
        modules.append(op)
    if len(modules) != 273:
        raise ValueError("Unexpected Qwen4 projection count")
    for block in text.layers:
        mlp = block.mlp
        exp = mlp.experts
        shared = mlp.shared_expert
        if not (
            type(block) is m.Qwen4MoeTextDecoderLayer
            and type(mlp) is m.Qwen4MoeTextSparseMoeBlock
            and type(exp) is PackedExperts
            and exp._signature() == exp._storage
            and all(getattr(w, "fragment_words", False) for w in (exp.up, exp.down))
            and type(shared) is m.Qwen4MoeTextMLP
            and _valid(shared.gate_proj, (512, 2048), dev)
            and _valid(shared.up_proj, (512, 2048), dev)
            and _valid(shared.down_proj, (2048, 512), dev)
            and _valid(mlp.shared_expert_gate, (1, 2048), dev)
            and mlp.gate.weight.is_contiguous()
            and not mlp.gate.weight.is_neg()
            and mlp.gate.weight.device == dev
            and all("forward" not in vars(mod) for mod in (block, mlp, exp, shared))
        ):
            raise ValueError("Unexpected Qwen4 router, shared or packed experts")
        modules.append(exp)
        for op in (block.attn_hyper_connection, block.mlp_hyper_connection):
            if not _valid(op.block_inject_weight, (4, 8192), dev):
                raise ValueError("Unexpected residual injection")
        if block.layer_type == "linear_attention":
            linear = block.linear_attn
            if not all(
                _valid(op, (32, 2048), dev)
                for op in (linear.in_proj_a, linear.in_proj_b)
            ):
                raise ValueError("Unexpected DeltaNet coefficients")
        else:
            indexed = block.self_attn
            if not (
                _valid(indexed.k_proj, (512, 2048), dev)
                and _valid(indexed.v_proj, (512, 2048), dev)
                and _valid(indexed.indexer.index_qk_proj, (640, 2048), dev)
                and indexed.indexer.compress_ratio == 4
                and indexed.indexer.token_budget >= 2048
            ):
                raise ValueError("Unexpected QSA projection")
            for layer, width in (
                (indexed.q_norm, 256),
                (indexed.k_norm, 256),
                (indexed.indexer.k_layernorm, 128),
            ):
                if not (
                    layer.eps == 1e-6
                    and layer.group_size is None
                    and layer.weight.shape == (width,)
                    and layer.weight.dtype == torch.bfloat16
                    and layer.weight.device == dev
                    and layer.weight.is_contiguous()
                    and not layer.weight.is_neg()
                ):
                    raise ValueError("Unexpected QSA normalization")
    if text.hyper_connection_mixer.block_inject_weight is not None:
        raise ValueError("Unexpected final mixer")
    return tuple(modules)


def _check(a, b, what):
    if (
        a.shape != b.shape
        or a.dtype != b.dtype
        or not _same(a.contiguous(), b.contiguous())
    ):
        raise RuntimeError(f"Block verification failed synthetic {what}")


class Stream(Decoder):
    def __init__(self, model, attention, draft, stack):
        self.packed_modules = _layout(model)
        super().__init__(model, attention)
        self.predictor = None
        self.accepted = []
        self.checked = []
        if draft is not None:
            if (
                type(draft) is not Proposal
                or type(draft.depth) is not int
                or type(draft.adaptive) is not bool
                or (draft.adaptive and (draft.kind != "dflash" or draft.depth != 7))
                or draft.kind not in ("mtp", "dflash")
                or not 1 <= draft.depth <= (3 if draft.kind == "mtp" else 7)
            ):
                raise ValueError("Expected a local draft from load_mtp or load_dflash")
            self._attach(draft, stack)

    def _capture(self):
        att = self.attention
        self.tables = att.tables.lookup(self.device)
        self.coeff = {}
        for i, layer in enumerate(self.text.layers):
            if i not in self.prefixes:
                values = att.decay.coefficients(layer.linear_attn)
                if values is None:
                    raise ValueError("Missing prequalified decay tables")
                self.coeff[i] = values[1]
        if self.cpu or self.tables is None or self.capacity != 2048:
            raise ValueError(
                "Use fully resident packed weights and verified activation tables"
            )
        super()._capture()

    def _body(self):
        return target.forward(self, self.token)[0]

    def _attach(self, draft, stack):
        modules = tuple(draft.network.modules()) + tuple(draft.head.modules())
        if _hooks(modules) or any(m.training for m in modules):
            raise ValueError("Use an uninstrumented proposal model in eval mode")
        if any(
            v.device != self.device
            for m in modules
            for d in (m._parameters, m._buffers)
            for v in d.values()
            if v is not None
        ):
            raise ValueError("Expected a local draft on the target GPU")
        if draft.kind == "mtp":
            stack.enter_context(self.attention.optimize(draft.network))
        cls = Predictor if draft.kind == "mtp" else Parallel
        self.adaptive = draft.adaptive
        widths = WIDTHS if draft.adaptive else (draft.depth + 1,)
        self.blocks = {n: target.Block(self, n, cls.taps) for n in widths}
        self.block = self.blocks[widths[-1]]
        self.minimum = widths[0]
        self.predictor = cls(self, draft)
        self.modules += modules
        self.methods += tuple((m, vars(m).get("forward")) for m in modules)
        self.children += tuple(
            (m._modules, k, v) for m in modules for k, v in m._modules.items()
        )
        self.tensors += tuple(
            (d, k, v, v.data_ptr(), None if v.is_inference() else v._version)
            for m in modules
            for d in (m._parameters, m._buffers)
            for k, v in d.items()
            if v is not None
        )
        for block in self.blocks.values():
            self._preflight(block)

    def _ready(self):
        return super()._ready() and all(
            op._storage == op._signature() for op in self.packed_modules
        )

    def _preflight(self, block):
        # Only synthetic inputs at graph construction, never the user's prompt.
        width = block.width
        ids = (torch.arange(19, device=self.device) * 13 + 135).view(1, -1)
        cache = self._prefill(ids).cache
        tokens = (torch.arange(width, device=self.device) * 23 + 112).view(-1, 1)
        for take in range(1, width + 1):
            self._load(cache, ids.size(1))
            scores = torch.cat([self._step(t).clone() for t in tokens[:take].split(1)])
            expected = [(name, x.clone()) for name, x, _ in self._views(cache)]
            self._load(cache, ids.size(1))
            actual = block.verify(tokens[:1], tokens[1:])
            block.commit(self, take)
            _check(actual[:take], scores, "logits")
            if self.position.item() != self.length or self.length != ids.size(1) + take:
                raise RuntimeError("Unexpected rollback length")
            for (name, x), (key, y, _) in zip(
                expected, self._views(cache), strict=True
            ):
                if key != name:
                    raise RuntimeError("Unexpected cache order")
                _check(x, y, name)

    def _inputs(self, ids):
        captured = {}

        def save_input(fn, x):
            captured[0] = x
            return fn(x)

        def observe(index):
            def save_output(fn, *args, **kwargs):
                result = fn(*args, **kwargs)
                captured[index] = result[0]
                return result

            return save_output

        taps = self.predictor.taps
        replace = self.attention.integration._replace
        with ExitStack() as stack:
            if taps:
                for i in taps:
                    stack.enter_context(
                        replace(self.text.layers[i].attn_hyper_connection, observe(i))
                    )
            else:
                stack.enter_context(
                    replace(self.text.hyper_connection_mixer, save_input)
                )
            out = self._prefill(ids)
        features = torch.cat([captured[i] for i in taps], -1) if taps else captured[0]
        return out, features

    def _pick(self, logits, fixed, forced):
        if forced is not None:
            return forced.view(-1, 1)
        values = logits[:, -1].float()
        if fixed:
            values.index_fill_(1, self.eos, -torch.inf)
        return values.argmax(-1, keepdim=True)

    def _generate(self, ids, count, fixed, streamer, output_logits, replay):
        self.accepted = []
        self.checked = []
        if self.predictor is None or count <= self.minimum:
            return super()._generate(ids, count, fixed, streamer, output_logits, replay)
        if streamer:
            streamer.put(ids.cpu())
        forced = (
            None
            if replay is None
            else torch.tensor(replay, device=self.device, dtype=torch.long)
        )
        out, features = self._inputs(ids)
        token = self._pick(out.logits, fixed, None if forced is None else forced[:1])
        first = token.cpu().view(1)
        outputs = [first.item()]
        saved = [out.logits.clone()] if output_logits else []
        if streamer:
            streamer.put(first)
        if fixed or outputs[0] not in _EOS:
            self._load(out.cache, ids.size(1))
            self.predictor.prime(features, ids)
            self.predictor.tokens[:, :1].copy_(token)
        del out, features
        take = 1
        while len(outputs) < count and (fixed or outputs[-1] not in _EOS):
            offset = len(outputs)
            if count - offset < self.minimum:
                # Never even evaluate a speculative token past the cache limit.
                logits = self._step(token)
                token = self._pick(
                    logits,
                    fixed,
                    None if forced is None else forced[offset : offset + 1],
                )
                item = token.cpu().view(1)
                outputs.append(item.item())
                if output_logits:
                    saved.append(logits.clone())
                if streamer:
                    streamer.put(item)
                continue
            prediction = self.predictor.predict(take)
            if self.adaptive:
                candidates, probability = prediction
                width = width_for(probability.tolist(), count - offset)
                guess = candidates[: width - 1]
            else:
                width = self.block.width
                guess = prediction
            block = self.blocks[width]
            logits = block.verify(token, guess)
            picks = self._pick(
                logits,
                fixed,
                None if forced is None else forced[offset : offset + width],
            )
            # Transfer proposal IDs and all target choices together.
            observed = torch.cat((guess, picks)).flatten().cpu()
            candidates = observed[: width - 1].tolist()
            selected = observed[width - 1 :]
            actual = selected.tolist()
            take = accepted(candidates, actual, fixed)
            block.commit(self, take)
            self.checked.append(width - 1)
            self.accepted.append(take - 1)
            outputs.extend(actual[:take])
            if streamer:
                for piece in selected[:take].split(1):
                    streamer.put(piece)
            if output_logits:
                saved.extend(logits[:take].clone().split(1))
            self.predictor.remember(block.features, picks, take)
            token = picks[take - 1 : take]
        if streamer:
            streamer.end()
        return outputs, saved
