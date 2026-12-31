"""Local, optional draft models. Only the verifier determines the answer."""

from dataclasses import dataclass
from pathlib import Path

import torch

from . import rough, shortlist
from .loader import _Shards


@dataclass(frozen=True)
class Proposal:
    network: torch.nn.Module
    head: torch.nn.Module
    depth: int
    kind: str = "mtp"
    adaptive: bool = False
    wide_suffix: bool = False
    double_suffix: bool = False
    quad_suffix: bool = False
    octet_suffix: bool = False
    expert_tile: int = 8
    rust_screen: bool = False
    attn_tile: int = 16
    rust_mixer: bool = False
    rust_shortlist: bool = False
    thresholds: tuple[float, float] | None = None
    cycle_width: int = 128
    compact_graphs: bool = False

    @property
    def nbytes(self):
        return (
            sum(t.nbytes for t in self.network.state_dict().values()) + self.head.nbytes
        )


# Prefix rows are common subwords in this BPE vocabulary. Include every
# whole or partial subword containing a decoded Hangul code point and all
# added/padded rows. No prompt, answer or calibration corpus is consulted.
_KO_PREFIXES = (8192, 16384, 32768, 65536)
_VOCAB_SHA256 = "af00aa80af1c7596b813f6f4123ffc70791aeafcf903f66dc5506cf8d93b7b42"


def _draft_indices(words, prefix, decode, *, size=248320):
    if type(prefix) is not int or prefix not in _KO_PREFIXES:
        raise ValueError("Expected a supported MTP vocabulary prefix")
    if not (prefix < len(words) < size and size % 32 == 0):
        raise ValueError("Unexpected MTP vocabulary size")
    if any(type(i) is not int for i in words.values()) or set(words.values()) != set(
        range(len(words))
    ):
        raise ValueError("Expected dense vocabulary ids")
    keep = set(range(prefix)) | set(range(len(words), size))
    for word, row in words.items():
        if row >= prefix and any(
            0xAC00 <= ord(c) <= 0xD7AF
            or 0x1100 <= ord(c) <= 0x11FF
            or 0x3130 <= ord(c) <= 0x318F
            for c in decode([word])
        ):
            keep.add(row)
    # BinaryDraft maps one block to 32 consecutive selected rows. Include
    # additional low IDs to fill the last block without duplicate logits.
    row = prefix
    while len(keep) % 32:
        keep.add(row)
        row += 1
    return torch.tensor(sorted(keep), dtype=torch.long, device="cpu")


def _draft_rows(root, prefix):
    import hashlib
    import json

    from tokenizers.decoders import ByteLevel

    blob = (root / "tokenizer-compat" / "vocab.json").read_bytes()
    if hashlib.sha256(blob).hexdigest() != _VOCAB_SHA256:
        raise ValueError(
            "Use the matching Qwen4 tokenizer-compat vocabulary for the draft"
        )
    return _draft_indices(json.loads(blob), prefix, ByteLevel().decode)


class _CompactDraft(torch.nn.Module):
    """Lookup only. No scatter into the full vocabulary or target projection."""

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, w, rows, device, binary, *, single_row=False):
        super().__init__()
        if not (
            rows.ndim == 1
            and rows.dtype == torch.long
            and rows.device.type == "cpu"
            and 128 <= rows.numel() <= w.size(0)
            and rows.numel() % 32 == 0
            and 0 <= rows[0].item()
            and rows[-1].item() < w.size(0)
            and bool((rows[1:] > rows[:-1]).all())
        ):
            raise ValueError(
                "Expected distinct increasing draft rows within the original vocabulary"
            )
        self.register_buffer("ids", rows.to(device, copy=True))
        self._mapping = self.ids, self.ids.data_ptr(), self.ids._version
        self.search = _binary_head(
            binary, w.index_select(0, rows).to(device), single_row
        )
        self.eval()

    @property
    def nbytes(self):
        return self.search.nbytes + self.ids.nbytes

    def project(self, z):
        return self.search.project(z)

    def local_eos(self, eos):
        # Run once on attachment, before capture. A target ID cannot index
        # this smaller score buffer, even if we always keep that token.
        ids = torch.searchsorted(self.ids, eos)
        if not torch.equal(self.remap(ids.clamp(max=self.ids.numel() - 1)), eos):
            raise ValueError("Draft vocabulary must include every EOS token")
        return ids

    def remap(self, shortlist_ids):
        # This runs during capture. Stream._attach guards this buffer
        # (including the version) throughout replay, with no device sync.
        owner, ptr, version = self._mapping
        if (
            self.ids is not owner
            or self.ids.data_ptr() != ptr
            or self.ids._version != version
        ):
            raise ValueError("Changed draft vocabulary mapping")
        return self.ids.index_select(0, shortlist_ids.reshape(-1)).view_as(
            shortlist_ids
        )


class _TieredDraft(_CompactDraft):
    """Two prepacked suggestion vocabularies with independent EOS maps."""

    def __init__(self, w, rows, small, device, binary):
        super().__init__(w, rows, device, binary, single_row=True)
        self.narrow = _CompactDraft(w, small, device, binary, single_row=True)
        all_ids, first = frozenset(rows.tolist()), frozenset(small.tolist())
        if not first < all_ids:
            raise ValueError("Expected strictly nested draft vocabularies")
        self.extra = all_ids - first
        self.eval()

    @property
    def nbytes(self):
        return super().nbytes + self.narrow.nbytes


class _Tiers:
    """Consult prompt and committed IDs only. The target head never changes."""

    def __init__(self, extra, short, long):
        self.extra = extra
        self.short = short
        self.long = long
        self.expanded_at = None

    def begin(self, predictor, ids):
        # Recompute on every request, including a reused prompt prefix.
        self.expanded_at = None if self.extra.isdisjoint(ids) else 0
        predictor.graphs, predictor.predictions = (
            self.short if self.expanded_at is None else self.long
        )

    def commit(self, predictor, ids, length):
        # length is the number of output tokens already committed, INCLUDING
        # this block. Rejected candidates and speculative tails are invisible.
        if self.expanded_at is None and not self.extra.isdisjoint(ids):
            self.expanded_at = length
            predictor.graphs, predictor.predictions = self.long


def _binary_head(binary, w, single_row):
    if single_row:
        return binary.BinaryDraft(w, group=256, single_row=True)
    return binary.BinaryDraft(w, group=256)


def _draft_head(
    reader, device, binary=None, ko_prefix=None, *, single_row=False, tiered=False
):
    # A separate low-cost vocabulary projection for proposals only. It is
    # never installed on the target, including on the first or final step.
    w = reader.tensor("lm_head.weight", (248320, 2048), torch.bfloat16)
    if ko_prefix is not None:
        rows = _draft_rows(reader.root, ko_prefix)
        if tiered:
            small = _draft_rows(reader.root, 32768)
            return _TieredDraft(w, rows, small, device, binary)
        return _CompactDraft(w, rows, device, binary, single_row=single_row)
    w = w.to(device)
    if binary is not None:
        return _binary_head(binary, w, single_row)
    return rough.Rough(w)


class _DraftExperts(torch.nn.Module):
    """Keep the router and shared MLP, pack only the proposal's routed experts."""

    def __init__(self, mlp, binary, bits):
        super().__init__()
        self.gate = mlp.gate
        self.shared_expert = mlp.shared_expert
        self.shared_expert_gate = mlp.shared_expert_gate
        self.experts = torch.nn.Module()
        self.experts.up = binary.prepare_mtp_projection(
            mlp.experts.gate_up_proj, bits=bits
        )
        self.experts.down = binary.prepare_mtp_projection(
            mlp.experts.down_proj, bits=bits
        )
        self.eval()

    def forward(self, x, tables):
        from . import moe

        if x.ndim != 3 or x.size(0) not in (1, 4, 8) or x.shape[1:] != (1, 2048):
            raise ValueError("The packed MTP network proposes one position per lane")
        parts = moe._prepare(self, x, tables)
        return moe._finish(self, x, tables, *parts, None, proposal=True)


def _compress_mtp(layer, binary, bits):
    for name in ("q_proj", "o_proj"):
        op = getattr(layer.self_attn, name)
        setattr(
            layer.self_attn,
            name,
            binary.prepare_mtp_projection(op.weight, bits=bits[0]),
        )
    layer.mlp = _DraftExperts(layer.mlp, binary, bits[1])


@torch.inference_mode(False)
@torch.no_grad()
def _thresholds(value, depth, adaptive):
    if value is None:
        return None
    if not (
        depth == 7
        and adaptive
        and type(value) in (tuple, list)
        and len(value) == 2
        and all(type(n) in (int, float) for n in value)
        and 0 <= value[0] <= value[1] <= 1
    ):
        raise ValueError(
            "Use thresholds with adaptive depth seven and 0 <= keep <= extend <= 1"
        )
    return tuple(map(float, value))


def load_mtp(
    root,
    *,
    depth=1,
    adaptive=False,
    binary=None,
    projection_bits=None,
    wide_suffix=False,
    double_suffix=False,
    quad_suffix=False,
    octet_suffix=False,
    cycle_width=128,
    compact_graphs=False,
    expert_tile=8,
    rust_screen=False,
    attn_tile=16,
    rust_mixer=False,
    ko_prefix=None,
    tiered=False,
    rust_shortlist=False,
    thresholds=None,
):
    """Load the 31 native MTP tensors and a separate proposal head.

    The default two-bit search can be replaced with the Hugging Face
    gb10-binary-draft module. Neither search can accept a token.
    With this module, projection_bits=(8, 4) selects W8A8 for MTP Q/O
    and W4A8 for MTP routed experts. Each entry can be 4 or 8. The base
    model has no shared projection, activation quantizer or weights.

    Fixed depths are 1..3. Adaptive depth 5 or 7 limits the proposal
    length. Optional wide_suffix additionally prepares a 16-position
    verification graph. double_suffix adds a 32-position graph for two
    consecutive 16-row tiles. quad_suffix enables four linked tiles.
    octet_suffix enables eight tiles. cycle_width=256, 512 and 1024 add
    sixteen-, thirty-two- and sixty-four-tile verifiers for periodic fields.
    At 512 and above a fixed QSA group bounds graph allocation.
    At 1024 select compact_graphs to bound draft capture.
    compact_graphs=True captures the adaptive MTP proposal for lengths
    0..16 and each larger power of two. Use the same draft body directly
    on all other committed lengths. Never approximate the prefix length
    or change the verifier, its preflight, or any rollback.
    With wide_suffix, rust_screen shares the grouped W4 output index.
    With double_suffix, expert_tile=32 shares lossless, cyclic or P4 Rust expert
    reads across as many as 32 positions in the linked verifier.
    attn_tile=32 shares QKV+Z or sparse query input weights
    across adjacent 16-row blocks. With rust_int8 it also shares output
    projections. The attention updates still run in order. Requires double_suffix.
    rust_mixer shares the residual projections across 32, 64 or 128
    linked positions without changing any per-position state update.
    Neural proposals still stop at depth seven.

    At adaptive depth seven, thresholds=(keep, extend) overrides the
    cumulative confidence cutoffs (0.45, 0.75). A low score drops only
    the last proposal if possible. A high score permits another step.
    Suffix matching and target verification use their original rules.

    Set rust_shortlist=True for vectorized single-position W1A8 and the
    pinned unsorted BF16 top-128 selection in adaptive binary MTP.
    The verifier and the distribution for choosing draft length are unchanged.

    Set ko_prefix to 8192, 16384, 32768 or 65536 for adaptive binary
    MTP. Search only that vocabulary prefix, Hangul pieces, added rows
    and alignment rows. Map the top 128 proposals back to original ids
    before BF16 rescoring. Target verification keeps the full vocabulary.
    With tiered=True and ko_prefix=65536, the Rust MTP7 shortlist begins
    with the 32768 prefix until a prompt or verified ID needs the larger
    mapping. Both heads and both graph sets stay resident.
    """
    from transformers import AutoConfig
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m

    if (
        type(depth) is not int
        or type(adaptive) is not bool
        or (depth not in (5, 7) if adaptive else not 1 <= depth <= 3)
    ):
        raise ValueError("Use depth 1..3, or depth 5 or 7 with adaptive=True")
    thresholds = _thresholds(thresholds, depth, adaptive)
    if type(rust_shortlist) is not bool or (
        rust_shortlist
        and not (
            adaptive
            and callable(
                getattr(getattr(binary, "BinaryDraft", None), "select128", None)
            )
        )
    ):
        raise ValueError(
            "Use rust_shortlist with adaptive MTP and the matching Rust draft package"
        )
    if ko_prefix is not None and not (
        type(ko_prefix) is int
        and ko_prefix in _KO_PREFIXES
        and adaptive
        and callable(getattr(binary, "BinaryDraft", None))
    ):
        raise ValueError("ko_prefix requires a supported size and adaptive binary MTP")
    if type(tiered) is not bool or (
        tiered and not (depth == 7 and rust_shortlist and ko_prefix == 65536)
    ):
        raise ValueError(
            "tiered needs adaptive Rust MTP7 with rust_shortlist and ko_prefix=65536"
        )
    if type(compact_graphs) is not bool or (
        compact_graphs
        and not (
            depth == 7
            and adaptive
            and octet_suffix
            and rust_shortlist
            and not tiered
            and ko_prefix is None
            and not rust_screen
        )
    ):
        raise ValueError(
            "Use compact_graphs with adaptive Rust MTP7, eight linked tiles and an untiered full search"
        )
    if type(wide_suffix) is not bool or (wide_suffix and not (depth == 7 and adaptive)):
        raise ValueError("Wide suffix proposals require adaptive depth seven")
    if type(rust_screen) is not bool or (rust_screen and not wide_suffix):
        raise ValueError("Use rust_screen with wide_suffix")
    if type(double_suffix) is not bool or (double_suffix and not wide_suffix):
        raise ValueError("Double verification also needs wide suffix proposals")
    if type(quad_suffix) is not bool or (quad_suffix and not double_suffix):
        raise ValueError("Quad verification also needs double suffix proposals")
    if type(octet_suffix) is not bool or (octet_suffix and not quad_suffix):
        raise ValueError("Eight tiles also require four-tile verification")
    if (
        type(cycle_width) is not int
        or cycle_width not in (128, 256, 512, 1024)
        or (cycle_width == 1024 and not compact_graphs)
        or (
            cycle_width >= 256
            and not (
                octet_suffix
                and rust_mixer
                and rust_shortlist
                and expert_tile == attn_tile == 32
                and not rust_screen
            )
        )
    ):
        raise ValueError(
            "Wide periodic verification needs adaptive unscreened 32-row Rust panels"
        )
    if (
        type(expert_tile) is not int
        or expert_tile not in (8, 32)
        or (expert_tile == 32 and not double_suffix)
    ):
        raise ValueError("Use expert_tile=32 only with double_suffix")
    if (
        type(attn_tile) is not int
        or attn_tile not in (16, 32)
        or (attn_tile == 32 and not double_suffix)
    ):
        raise ValueError("Use attn_tile=32 only with double_suffix")
    if type(rust_mixer) is not bool or (rust_mixer and not double_suffix):
        raise ValueError("Use rust_mixer only with double_suffix")
    if projection_bits is not None and not (
        isinstance(projection_bits, (tuple, list))
        and len(projection_bits) == 2
        and all(type(value) is int and value in (4, 8) for value in projection_bits)
        and callable(getattr(binary, "prepare_mtp_projection", None))
        and callable(getattr(binary, "BinaryDraft", None))
    ):
        raise ValueError(
            "Packed MTP requires gb10-binary-draft and two widths of 4 or 8"
        )
    device = torch.device("cuda", torch.cuda.current_device())
    root = Path(root)
    reader = _Shards(root)
    cfg = AutoConfig.from_pretrained(root, local_files_only=True).text_config
    if cfg.hidden_size != 2048 or cfg.num_hidden_layers != 40 or cfg.num_experts != 256:
        raise ValueError("Expected Qwen/Qwen4-35B-A3B")
    cfg._attn_implementation = "sdpa"
    cfg._experts_implementation = "auto"
    with torch.device("meta"):
        mt = torch.nn.Module()
        # The checkpoint's single draft layer is a full-attention layer.
        mt.layers = torch.nn.ModuleList([m.Qwen4MoeTextDecoderLayer(cfg, 3)])
        mt.hyper_connection_mixer = m.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
        mt.fc_hidden = torch.nn.Linear(2048, 2048, bias=False)
        mt.fc_embedding = torch.nn.Linear(2048, 2048, bias=False)
        mt.pre_fc_norm_hidden = m.Qwen4MoeTextRMSNorm(8192, eps=cfg.rms_norm_eps)
        mt.pre_fc_norm_embedding = m.Qwen4MoeTextRMSNorm(2048, eps=cfg.rms_norm_eps)
    keys = {name for name in reader.files if name.startswith("mtp.")}
    shapes = mt.state_dict()
    if len(keys) != 31 or keys != {"mtp." + name for name in shapes}:
        raise ValueError("Unexpected draft layer layout")
    reader.remaining.update(keys)
    state = {
        name: reader.tensor("mtp." + name, param.shape, torch.bfloat16).to(device)
        for name, param in shapes.items()
    }
    mt.load_state_dict(state, assign=True, strict=True)
    if projection_bits is not None:
        _compress_mtp(mt.layers[0], binary, projection_bits)
    mt.rope = m.Qwen4MoeTextRotaryEmbedding(cfg).to(device)
    return Proposal(
        mt.eval(),
        _draft_head(
            reader, device, binary, ko_prefix, single_row=rust_shortlist, tiered=tiered
        ),
        depth,
        adaptive=adaptive,
        wide_suffix=wide_suffix,
        double_suffix=double_suffix,
        quad_suffix=quad_suffix,
        octet_suffix=octet_suffix,
        cycle_width=cycle_width,
        compact_graphs=compact_graphs,
        expert_tile=expert_tile,
        rust_screen=rust_screen,
        attn_tile=attn_tile,
        rust_mixer=rust_mixer,
        rust_shortlist=rust_shortlist,
        thresholds=thresholds,
    )


class Predictor:
    """Maintain only the shifted, already verified prefix in the draft cache."""

    taps = ()

    def __init__(self, runner, draft):
        self.runner = runner
        self.head = draft.head
        self.rust_shortlist = draft.rust_shortlist
        self.compact_graphs = getattr(draft, "compact_graphs", False)
        self.thresholds = _thresholds(draft.thresholds, draft.depth, draft.adaptive)
        self.search_eos = (
            self.head.local_eos(runner.eos)
            if isinstance(self.head, _CompactDraft)
            else runner.eos
        )
        self.depth = draft.depth
        self.width = (
            draft.cycle_width
            if draft.octet_suffix
            else 64
            if draft.quad_suffix
            else 32
            if draft.double_suffix
            else 16
            if draft.wide_suffix
            else draft.depth + 1
        )
        self.mt = draft.network
        self.layer = self.mt.layers[0]
        self.l = self.layer.self_attn
        self.position = runner.position
        self.device = runner.device
        self.keys = torch.zeros(
            1, 2, runner.capacity, 256, device=self.device, dtype=torch.bfloat16
        )
        self.values = torch.zeros_like(self.keys)
        self.h = self.keys.new_zeros((1, self.width, 8192))
        self.tokens = torch.ones(1, self.width, device=self.device, dtype=torch.long)
        self.positions = torch.arange(runner.capacity, device=self.device)
        self.capture()

    def context(self, hidden, tokens, pos):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            apply_rotary_pos_emb,
        )

        n = hidden.size(1)
        mt = self.mt
        emb = self.runner.text.embed_tokens(tokens)
        hs = mt.pre_fc_norm_hidden(hidden).view(1, n, 4, 2048)
        esim = mt.fc_embedding(mt.pre_fc_norm_embedding(emb))
        inp = (mt.fc_hidden(hs) + esim.unsqueeze(-2)).flatten(-2)
        x, res, factors = self.layer.attn_hyper_connection(inp)
        v = self.l.v_proj(x).view(1, n, 2, 256).transpose(1, 2)
        k = self.l.k_proj(x).view(1, n, 2, 256)
        angles = mt.rope(emb, pos.view(1, 1, n))
        k = apply_rotary_pos_emb(self.l.k_norm(k).transpose(1, 2), None, *angles)
        self.keys.index_copy_(2, pos, k)
        self.values.index_copy_(2, pos, v)
        return x[:, -1:], res[:, -1:], factors[:, -1:], tuple(z[:, -1:] for z in angles)

    def prime(self, hidden, ids):
        n = hidden.size(1) - 1
        if n:
            self.context(hidden[:, :n], ids[:, 1:], self.positions[:n])
        self.h[:, :1].copy_(hidden[:, -1:])

    def body(self, n):
        pos = self.position - n + self.positions[:n]
        inputs = self.context(self.h[:, :n], self.tokens[:, :n], pos)
        guesses = []
        pos = pos[-1:]
        for i in range(self.depth):
            token, hidden = self.step(*inputs, pos)
            guesses.append(token)
            if i + 1 < self.depth:
                pos = pos + 1
                inputs = self.context(hidden, token, pos)
        return guesses[0] if self.depth == 1 else torch.cat(guesses, dim=0)

    def _features(self, x, res, factors, angles, pos):
        y = self._attend(self.l.q_proj(x), angles, pos)
        return self._after_attention(self.l.o_proj(y), res, factors)

    def _attend(self, projected, angles, pos):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            apply_rotary_pos_emb,
        )

        attention = self.runner.attention
        q, gate = projected.view(1, 1, 16, 512).chunk(2, -1)
        q = apply_rotary_pos_emb(self.l.q_norm(q).transpose(1, 2), None, *angles)
        y = attention.bounded._attention(q, self.keys, self.values, pos)
        return attention.gates.attention_output(y, gate)

    def _after_attention(self, out, res, factors):
        x, res, factors = self._before_mlp(out, res, factors)
        mlp = self.layer.mlp
        y = mlp(x, self.runner.tables) if isinstance(mlp, _DraftExperts) else mlp(x)
        return self._after_mlp(y, res, factors)

    def _before_mlp(self, out, res, factors):
        x = res + (out.unsqueeze(-2) * factors.unsqueeze(-1)).flatten(-2)
        return self.layer.mlp_hyper_connection(x)

    def _after_mlp(self, y, res, factors):
        end = res + (y.unsqueeze(-2) * factors.unsqueeze(-1)).flatten(-2)
        return self.mt.hyper_connection_mixer(end), end

    def step(self, x, res, factors, angles, pos):
        z, end = self._features(x, res, factors, angles, pos)
        scores = self.head.project(z)
        scores.index_fill_(1, self.search_eos, -torch.inf)
        return self.select(z, scores), end

    def select(self, z, scores):
        return shortlist.select(self.runner, z, scores, 1)

    def capture(self):
        self._capture(range(1, self.width + 1))

    def _warmup(self, lengths):
        # Target graph setup leaves an unrelated, short synthetic prefix.
        # MTP may gather a full previously accepted block, starting at
        # position - n. Supply a separate cursor for this dry run only.
        live = self.position
        self.position = torch.full_like(live, self.width)
        try:
            for n in lengths:
                self.body(n)
        finally:
            # Every captured graph must read the original target cursor.
            self.position = live

    def _capture(self, lengths):
        self.graphs = {}
        self.predictions = {}
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(self.runner.stream)
        with torch.cuda.stream(stream):
            self._warmup(lengths)
        self.runner.stream.wait_stream(stream)
        for n in lengths:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.predictions[n] = self.body(n)
            self.graphs[n] = graph

    def predict(self, n):
        self.graphs[n].replay()
        return self.predictions[n]

    def remember(self, features, picks, n):
        self.tokens[:, :n].copy_(picks[:n].view(1, n))
        self.h[:, :n].copy_(features[:n].view(1, n, -1))


def branch(probability, length, budget, *, depth=5):
    """Keep at least one proposal. Use confidence only to cap verification cost."""
    if depth not in (5, 7) or not 1 <= length <= budget <= depth:
        raise ValueError("Invalid adaptive MTP depth or remaining budget")
    # Use the policy of the chosen graph set even for a shorter final block.
    # The cumulative score only changes how many guesses reach verification.
    keep, extend = (0.35, 0.8) if depth == 5 else (0.45, 0.75)
    return _decide(probability, length, budget, keep, extend)


def _decide(probability, length, budget, keep, extend):
    if not keep <= probability <= 1.0:
        return max(1, length - 1)
    if probability >= extend and length < budget:
        return None
    return length


def _draft_lengths(width):
    if type(width) is not int or width not in (128, 256, 512, 1024):
        raise ValueError("Expected 128, 256, 512 or 1024 linked positions")
    return tuple(range(17)) + tuple(
        n for n in (32, 64, 128, 256, 512, 1024) if n <= width
    )


class Adaptive(Predictor):
    """Draft one token per graph. Only the exact target can accept a token.

    The first graph writes the shifted, verified prefix over speculative
    rows. Unused later rows stay masked. One continuation graph reuses the hidden state just produced.
    No proposal is evaluated past the requested or allocated context.
    """

    def select(self, z, scores):
        if self.rust_shortlist:
            search = (
                self.head.search if isinstance(self.head, _CompactDraft) else self.head
            )
            ids = search.select128(scores)
        else:
            ids = scores.topk(128, dim=-1, sorted=False).indices
        if isinstance(self.head, _CompactDraft):
            ids = self.head.remap(ids)
        values = shortlist.rescore(
            z.contiguous(), self.runner.model.lm_head.packed, ids
        )
        top = values.argmax(-1, keepdim=True)
        choices = top
        if getattr(self, "alternate", None) is not None:
            # Preserve argmax tie order, then find the next distinct shortlist index.
            second = values.scatter(1, top, -torch.inf).argmax(-1, keepdim=True)
            self.alternate.copy_(ids.gather(1, second))
            choices = torch.cat((top, second), dim=1)
        self.probability = values.float().softmax(-1).gather(1, choices)
        return ids.gather(1, top)

    def body(self, n):
        if n:
            positions = self.position - n + self.positions[:n]
            inputs = self.context(self.h[:, :n], self.tokens[:, :n], positions)
            pos = positions[-1:]
        else:
            pos = self.edge
            inputs = self.context(self.previous, self.last, pos)
        token, hidden = self.step(*inputs, pos)
        self.last.copy_(token)
        self.previous.copy_(hidden)
        self.edge.copy_(pos + 1)
        return self.probability

    def capture(self):
        self.last = torch.ones_like(self.tokens[:, :1])
        self.previous = torch.zeros_like(self.h[:, :1])
        self.edge = torch.zeros_like(self.position)
        self.guesses = self.tokens.new_zeros((self.width - 1, 1))
        self.tiers = None
        self.direct = []
        if self.compact_graphs:
            if isinstance(self.head, _CompactDraft):
                raise ValueError("Compact graph capture needs one full draft search")
            self._capture(_draft_lengths(self.width))
        else:
            self._capture(range(self.width + 1))
        if isinstance(self.head, _TieredDraft):
            # Capture only the draft a second time. Both graph sets use
            # the same shifted KV, verified prefix, hidden and token buffers.
            large = self.head
            large_eos = self.search_eos
            wide = self.graphs, self.predictions
            self.head = large.narrow
            # search_eos is read by index_fill_ on replay. The graph does
            # not own this preallocated tensor. Retain it alongside large_eos.
            self._narrow_eos = self.head.local_eos(self.runner.eos)
            self.search_eos = self._narrow_eos
            try:
                self._capture(range(self.width + 1))
                short = self.graphs, self.predictions
            finally:
                self.head, self.search_eos = large, large_eos
                self.graphs, self.predictions = wide
            self.tiers = _Tiers(large.extra, short, wide)

    def predict(self, n):
        if (
            self.compact_graphs
            and type(n) is int
            and 16 < n <= self.width
            and n & (n - 1)
        ):
            # This is a draft context update for the accepted prefix. The
            # same body reads exactly n shifted tokens and n hidden vectors.
            # It never runs the target, nor pads or truncates a single row.
            if self.tiers is not None or torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Expected the untiered draft outside graph capture")
            self.direct.append(n)
            return self.body(n)
        return super().predict(n)

    def propose(self, take, room, continuation=()):
        self.copied = 0
        budget = min(self.depth, room - 1)
        product = 1.0
        thresholds = getattr(self, "thresholds", None)
        for i in range(budget):
            confidence = self.predict(take)
            self.guesses[i : i + 1].copy_(self.last)
            if getattr(self, "alternate", None) is None:
                product *= confidence.item()
            else:
                # Read both probabilities with the draft's usual one host sync.
                ((primary, self.secondary),) = confidence.tolist()
                product *= primary
            # The first real MTP call also updates its private KV prefix
            # for the previously committed block. Skip only later draft
            # steps. The next call writes the entire accepted prefix.
            if (
                i == 0
                and (
                    4 <= len(continuation) <= budget
                    or (
                        len(continuation) in (15, 31, 63, 127, 255, 511, 1023)
                        and room > len(continuation)
                        and self.guesses.size(0) >= len(continuation)
                    )
                )
                and 0.75 <= product <= 1.0
                and self.last.item() == continuation[0]
            ):
                n = len(continuation)
                self.guesses[1:n, 0].copy_(self.guesses.new_tensor(continuation[1:]))
                self.copied = n - 1
                return self.guesses[:n], n
            keep = (
                branch(product, i + 1, budget, depth=self.depth)
                if thresholds is None
                else _decide(product, i + 1, budget, *thresholds)
            )
            if keep is not None:
                return self.guesses[:keep], i + 1
            take = 0
        raise ValueError("No room for verification")
