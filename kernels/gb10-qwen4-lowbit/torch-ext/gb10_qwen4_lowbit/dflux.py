"""DFlux auxiliary proposals for the pinned, 2,048-position GB10 verifier.

Our 128-candidate W1A8 search differs from the authors' full-vocabulary
proposal head. All confirmed tokens, logits and state still come exclusively
from Qwen4. No third-party model or runtime code is imported.
"""

from functools import cache
from hashlib import file_digest
from pathlib import Path

import torch
import torch.nn.functional as F

from . import checks, front, parity, shortlist
from .draft import _KO_PREFIXES, Proposal, _CompactDraft, _draft_head
from .loader import _Shards
from .parallel import Parallel, _compress

MODEL = "SJTU-DAI-Sys/Qwen4-35B-A3B-DFlux"
REVISION = "0472de7712b894087f2fa9b59d8a9f6ae3cac2c4"
DIGEST = "1aced99041664208881feeeec8c8aae25f477a6c4e4b82807da7fb6fc8fa54c6"


def reference(base, ids, delta):
    """Greedy correction on the same candidate pool. Used only for testing."""
    previous = ids.new_zeros((1,))
    output, path = [], []
    for i in range(7):
        d = delta[i].index_select(0, previous.clamp(max=15))[0].float()
        top = base[i, :16].float() + torch.where(previous < 16, d, 0.0)
        scores = torch.cat((top, base[i, 16:].float()))
        output.append(scores)
        # Min token ID on a tie, including ties across the correction boundary.
        mask = (scores == scores.max()) | scores.isnan()
        winner = torch.where(mask, ids[i], torch.iinfo(torch.int64).max).min()
        path.append(winner)
        previous = (ids[i] == winner).long().argmax().reshape(1)
    return torch.stack(path).view(7, 1), torch.stack(output)


def _path(base, ids, delta):
    # All indices come from an actual topk on 248,320 rows. The kernel
    # never dereferences a vocabulary ID, even for malformed test inputs.
    if not (
        isinstance(base, torch.Tensor)
        and base.is_cuda
        and checks.supported(base.device)
        and not torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and all(
            isinstance(t, torch.Tensor)
            and t.layout == torch.strided
            and t.shape == shape
            and t.dtype == dtype
            and t.device == base.device
            and not t.is_neg()
            and t.is_contiguous()
            and t.data_ptr() != 0
            and t.data_ptr() % t.element_size() == 0
            for t, shape, dtype in (
                (base, (7, 128), torch.bfloat16),
                (ids, (7, 128), torch.int64),
                (delta, (7, 16, 16), torch.bfloat16),
            )
        )
    ):
        raise ValueError(
            "Use seven contiguous candidate rows and 16-way corrections on GB10"
        )
    scores = base.new_empty((7, 128), dtype=torch.float32)
    tokens = ids.new_empty((7, 1))
    front._hit("residual_path7")
    front._launch(
        parity._functions(base.device)["residual_path7"],
        1,
        32,
        base,
        ids,
        delta,
        scores,
        tokens,
    )
    return tokens, scores


def _window(position, cursor, tokens):
    """Update only the private draft cursor, emitting one fixed-width context."""
    if not (
        isinstance(position, torch.Tensor)
        and position.is_cuda
        and checks.supported(position.device)
        and all(
            isinstance(t, torch.Tensor)
            and t.layout == torch.strided
            and t.shape == shape
            and t.dtype == torch.int64
            and t.device == position.device
            and not t.is_neg()
            and t.is_contiguous()
            and t.data_ptr() != 0
            and t.data_ptr() % 8 == 0
            for t, shape in ((position, (1,)), (cursor, (1,)), (tokens, (1, 8)))
        )
        and cursor.data_ptr() != position.data_ptr()
        and not (tokens.data_ptr() <= cursor.data_ptr() < tokens.data_ptr() + 64)
    ):
        raise ValueError("Use disjoint GB10 i64 draft cursor and contiguous inputs")
    noise = torch.empty_like(tokens)
    history = tokens.new_empty((8,))
    query = tokens.new_empty((8,))
    keep = tokens.new_empty((1, 1, 1, 2056), dtype=torch.bool)
    front._hit("dflux_window8")
    front._launch(
        parity._functions(position.device)["dflux_window8"],
        9,
        256,
        position,
        cursor,
        tokens,
        noise,
        history,
        query,
        keep,
    )
    return noise, history, query, keep


@cache
def _qualify(device):
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Load the draft before capturing CUDA graphs")
    g = torch.Generator(device=device).manual_seed(47812)
    base = torch.randn(7, 128, generator=g, device=device, dtype=torch.bfloat16)
    ids = torch.arange(127, -1, -1, device=device).expand(7, -1).contiguous()
    delta = torch.randn(7, 16, 16, generator=g, device=device, dtype=torch.bfloat16)
    base[0].zero_()
    delta[0].fill_(-32)
    for got, want in zip(
        _path(base, ids, delta), reference(base, ids, delta), strict=True
    ):
        if not torch.equal(got.view(torch.uint8), want.view(torch.uint8)):
            raise RuntimeError("DFlux correction changed a candidate or score")


def _rename(name):
    # Reuse the five-block projection and grouped causal filters. The
    # actual layer taps, heads, rotary dimensions and path rule differ.
    return (
        name.removeprefix("backbone.")
        .replace("context.projection.", "fc.")
        .replace("context.norm.", "hidden_norm.")
        .replace(".attention.", ".self_attn.")
        .replace(".input_norm.", ".input_layernorm.")
        .replace(".post_attention_norm.", ".post_attention_layernorm.")
    )


@torch.inference_mode(False)
@torch.no_grad()
def load_dflux(
    root,
    draft_root,
    *,
    rust,
    block_bits=None,
    fused=True,
    cost=8,
    ko_prefix=None,
    shared_graph=False,
    compact_kv=False,
):
    """Load a SHA-pinned, data-only DFlux file for seven parallel guesses.

    rust must be the local gb10-binary-draft package. With block_bits=None
    the five blocks stay in BF16. 4 or 8 packs only their Q/O and MLP.
    Set fused=False to compare the greedy path with tensor operations.
    cost is the percentage penalty for each extra verifier position.
    It affects the schedule only. The default remains 8%.
    shared_graph computes draft context in eight rows for every replay.
    compact_kv implies shared_graph and selects a graph by prefix length.
    Only the timing and proposals may change, never the target precision.
    ko_prefix limits only the proposal search, with the same mapping as MTP.
    """
    from safetensors.torch import load_file

    if (
        not callable(getattr(rust, "BinaryDraft", None))
        or type(fused) is not bool
        or type(shared_graph) is not bool
        or type(compact_kv) is not bool
        or type(cost) is not int
        or cost not in (4, 8, 20, 24)
        or (
            ko_prefix is not None
            and not (type(ko_prefix) is int and ko_prefix in _KO_PREFIXES)
        )
        or (
            block_bits is not None
            and (
                type(block_bits) is not int
                or block_bits not in (4, 8)
                or not callable(getattr(rust, "prepare_block_linear", None))
            )
        )
    ):
        raise ValueError(
            "DFlux requires the GB10 binary draft package and optional 4 or 8 bits"
        )
    path = Path(draft_root) / "model.safetensors"
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != DIGEST:
            raise ValueError("Expected the pinned Qwen4 DFlux weights")
    device = torch.device("cuda", torch.cuda.current_device())
    if not checks.supported(device):
        raise ValueError("DFlux requires the pinned GB10 environment")
    if fused:
        _qualify(device)
    raw = load_file(path, device=str(device))
    params = {_rename(k): v for k, v in raw.items()}
    if len(params) != 81 or len(params) != len(raw):
        raise ValueError("Unexpected DFlux tensor set")
    del raw
    network = torch.nn.Module()
    network.shared_graph = shared_graph or compact_kv
    network.compact_kv = compact_kv
    network.fused = fused
    network.cost = cost
    if block_bits is not None:
        network.blocks = _compress(params, rust, block_bits)
    network.names = tuple(sorted(params))
    for i, name in enumerate(network.names):
        network.register_buffer(f"tensor_{i}", params[name])
    return Proposal(
        network.eval(),
        _draft_head(_Shards(Path(root)), device, rust, ko_prefix),
        7,
        "dflux",
        True,
    )


_LIMITS = (128, 256, 512, 1024, 2048)


def _kv_limit(end):
    """The last eight rows of this private view are proposal scratch."""
    if type(end) is not int or not 1 <= end <= 2048:
        raise ValueError("DFlux position outside the private KV buffer")
    return 128 if end <= 128 else 1 << (end - 1).bit_length()


class DFlux(Parallel):
    compact_kv = False
    # These are attention inputs after the learned mHC mixing and
    # normalization at the named layers, not hidden outputs at their ends.
    taps = (4, 12, 20, 28, 36)
    head_dim = 256
    kv_heads = 4
    mask_id = 248319

    def __init__(self, runner, draft):
        if runner.capacity != 2048 or not draft.adaptive or draft.depth != 7:
            raise ValueError("Use adaptive DFlux with 2,048 target positions")
        self.shared_graph = draft.network.shared_graph
        self.compact_kv = getattr(draft.network, "compact_kv", False)
        self.fused = draft.network.fused
        self.cost = draft.network.cost
        self.search_eos = (
            draft.head.local_eos(runner.eos)
            if isinstance(draft.head, _CompactDraft)
            else runner.eos
        )
        super().__init__(runner, draft)

    def capture(self):
        # Private capture only. The warmup uses the same checked interface.
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Nested DFlux graph capture")
        mark = checks._CAPTURING.set(True)
        try:
            if self.shared_graph:
                self.cursor = torch.zeros_like(self.position)
                self._capture(_LIMITS if self.compact_kv else (1,))
            else:
                super().capture()
        finally:
            checks._CAPTURING.reset(mark)

    def prime(self, hidden, ids):
        super().prime(hidden, ids)
        if self.shared_graph:
            # One final prompt row will be added by the first replay.
            self._prefix = ids.size(1) - 1
            self.cursor.fill_(self._prefix)

    def predict(self, n):
        if type(n) is not int or not 1 <= n <= self.width:
            raise ValueError("Invalid number of committed DFlux rows")
        # The target device position advances by the same n in block.commit.
        if self.compact_kv:
            end = self._prefix + n
            result = super().predict(_kv_limit(end))
            self._prefix = end
            return result
        return super().predict(1 if self.shared_graph else n)

    def _block_inputs(self, n):
        if not self.shared_graph:
            return super()._block_inputs(n)
        noise, history, query, keep = _window(self.position, self.cursor, self.tokens)
        # Pad only the shape. Each extra row goes to a distinct temporary
        # slot outside the live prefix. These slots are either excluded
        # from the view or overwritten before attention reads them.
        self.context(self.h, history)
        if self.compact_kv and n < self.capacity:
            # n is the graph's upper bound on the live prefix, not the
            # number of newly committed positions. No live row is moved.
            keep = keep[..., : n + self.width]
            keep[..., n:].fill_(True)
        return (
            noise[:, :1],
            self.runner.text.embed_tokens(noise),
            self.angles(query),
            keep,
        )

    def select(self, z, token):
        approx = self.head.project(z)
        approx.index_fill_(1, self.search_eos, -torch.inf)
        subset = approx.topk(128, dim=-1, sorted=False).indices
        if isinstance(self.head, _CompactDraft):
            # All later codebook lookups use global IDs, including the predecessor.
            subset = self.head.remap(subset)
        candidates = shortlist.rescore(
            z.contiguous(), self.runner.model.lm_head.packed, subset
        )
        # Keep the original candidate order at exact BF16 ties. The same
        # first 16 slots participate in both embedding lookups.
        values, order = candidates.sort(dim=-1, descending=True, stable=True)
        ids = subset.gather(1, order)
        top = ids[:, :16]
        pred = torch.cat((token.view(1, 1).expand(1, 16), top[:-1]))
        key = "proposal.residual_corrector."
        code = self.weights
        a = F.embedding(pred, code[key + "predecessor_codebook"])
        b = F.embedding(top, code[key + "successor_codebook"])
        g = F.linear(z, code[key + "hidden_projection.weight"])
        delta = torch.bmm(a * g[:, None, :], b.transpose(1, 2))
        fn = _path if self.fused else reference
        guesses, scores = fn(values, ids, delta)
        return guesses, (scores / 1.5).softmax(-1).amax(-1)
