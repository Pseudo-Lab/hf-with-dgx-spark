"""One-file Qwen4 checkpoint with a private W3/P4 partition per projection.

Only selected payloads and a compact two-bit mask are serialized. No
absolute addresses, device schedules, host lookups or code are persisted.
"""

import hashlib
import json

import torch

from . import checks, microscale, mixed, refine, trellis, w3
from .expert_mix import widths

FORMAT = "gb10-qwen4-lowbit-expert-widths-v1"


def plan(mask):
    rows = widths(mask)
    if not any(3 in row and 4 in row for row in rows):
        raise ValueError("Use the ordinary layer plan for homogeneous projections")
    return [(min(a), min(b)) for a, b in zip(rows[::2], rows[1::2], strict=True)]


def metadata(mask):
    plan(mask)
    raw = bytes(
        sum(j << (2 * z) for z, j in enumerate(mask[i : i + 4]))
        for i in range(0, len(mask), 4)
    )
    return {
        "format": FORMAT,
        "layout": json.dumps(
            {"packed_le": raw.hex(), "sha256": hashlib.sha256(raw).hexdigest()},
            separators=(",", ":"),
        ),
    }


def layout(meta):
    """A canonical 2,560 byte map. Tensor names and extents are derived from it."""
    if (
        set(meta) != {"format", "layout"}
        or meta["format"] != FORMAT
        or type(meta["layout"]) is not str
        or len(meta["layout"]) > 5400
    ):
        raise ValueError("Unknown expert cache metadata")
    try:
        spec = json.loads(meta["layout"])
        raw = bytes.fromhex(spec["packed_le"])
    except (KeyError, ValueError, TypeError) as err:
        raise ValueError("Expected a two-bit expert map") from err
    mask = tuple((word >> shift) & 3 for word in raw for shift in (0, 2, 4, 6))
    if len(raw) != 2560 or metadata(mask) != meta:
        raise ValueError("Changed expert map or metadata")
    return mask


class Split(torch.nn.Module):
    """Portable W3+P4 data. Turn into a mixed.Expert before inference."""

    bits = (3, 4)
    group = (128, 32)
    portable_split = True

    def __init__(self, three, four, indices):
        super().__init__()
        self.shape = (256, *three.shape[1:])
        self.three, self.four = three, four
        self.indices = tuple(indices)
        self.eval()

    @property
    def low(self):
        return self.three.low

    def signature(self):
        return (
            self.indices,
            id(self.three),
            id(self.four),
            self.three.shape,
            self.four.shape,
            tuple(id(t) for t in self.buffers()),
        )

    @property
    def nbytes(self):
        return sum(t.nbytes for t in self.buffers())


def join(three, four, indices):
    if three is None:
        return four
    if four is None:
        return three
    return Split(three, four, indices)


def empty(shape, row):
    lo, hi, lookup = mixed.selection(row)
    _, m, k = shape
    three = trellis.Expert((len(lo), m, k), 3, 128, "meta", cyclic=True) if lo else None
    four = microscale.Expert((len(hi), m, k), "meta") if hi else None
    return join(three, four, lookup)


def _three(raw, prior, indices):
    """Preserve the full eight-expert reduction geometry of the source encoder."""
    count = len(indices)
    if count == 256:
        values, weights = raw, prior
    else:
        pad = (-count) % 8
        order = torch.tensor([*indices, *([indices[-1]] * pad)], device=raw.device)
        values = raw.index_select(0, order)
        weights = prior.index_select(0, order)
    w = trellis.pack(
        values, 3, 128, weights, signed_scales=True, cyclic=True, closed_search=True
    )
    if count == w.shape[0]:
        return w
    # Detach the padding. A view would keep its storage alive after packing.
    for key in ("low", "high", "column", "scale"):
        setattr(w, key, getattr(w, key)[:count].clone())
    w.shape = (count, *raw.shape[1:])
    return w


def pack(raw, prior, row, *, lookup):
    lo, hi, indices = mixed.selection(row)
    three = _three(raw, prior, lo) if lo else None
    four = None
    if hi:
        data = (
            raw if not lo else raw.index_select(0, torch.tensor(hi, device=raw.device))
        )
        four = microscale.pack(data, lookup=lookup)
    return join(three, four, indices)


def validate(model, mask):
    """Validate all projections, including the signed permutation, before changing one."""
    from .model import PackedExperts

    layers = model.model.language_model.layers
    if (
        len(layers) != 40
        or model.training
        or getattr(model, "_gb10_dense", None) != "hybrid"
        or type(layers[1].ple.ple_embedding.ngram_embedding) is not trellis.Table
        or layers[1].ple.ple_embedding.ngram_embedding.bits != 3
    ):
        raise ValueError("Use a complete W3 PLE and hybrid model")
    plan(mask)
    choices = widths(mask)
    seen = set()
    devices = set()
    for i, layer in enumerate(layers):
        pair = layer.mlp.experts
        if (
            type(pair) is not PackedExperts
            or pair.training
            or pair._storage != pair._signature()
        ):
            raise ValueError("Changed portable expert buffers")
        for side, (x, shape) in enumerate(
            zip((pair.up, pair.down), checks.PROJECTIONS, strict=True)
        ):
            lo, hi, indices = mixed.selection(choices[2 * i + side])
            if lo and hi:
                if (
                    type(x) is not Split
                    or x.indices != tuple(indices)
                    or x.bits != (3, 4)
                    or x.group != (128, 32)
                ):
                    raise ValueError("Changed expert map")
                a, b = x.three, x.four
            else:
                a, b = (x, None) if lo else (None, x)
            if x.shape != shape or x.training:
                raise ValueError("Changed projection")
            for y, n in ((a, len(lo)), (b, len(hi))):
                if not n:
                    continue
                if (
                    not isinstance(y, torch.nn.Module)
                    or y.training
                    or id(y) in seen
                    or getattr(y, "fragment_words", False) is not False
                ):
                    raise ValueError("Changed or shared expert bank")
                if y is a:
                    size = refine._check_base(y)
                    if y.bits != 3 or y.group != 128:
                        raise ValueError("Use cyclic W3")
                else:
                    if type(y) is not microscale.Expert:
                        raise ValueError("Use P4")
                    size = y.check()
                if size != (n, *shape[1:]):
                    raise ValueError("Different expert count")
                devices.add(y.low.device)
                seen.add(id(y))
    if len(devices) != 1:
        raise ValueError("Use one device")
    return devices.pop()


def prepare(model, mask):
    """Reorder each W3 code once. Derive trusted route indices from the serialized mask."""
    dev = validate(model, mask)
    if not checks.supported(dev):
        raise ValueError("Expected the pinned GB10")
    microscale.qualify(dev)
    checks.qualify(
        dev, 3, 128, True, trellis=True, cyclic=True, fragments=True, rust_w3=True
    )
    for layer in model.model.language_model.layers:
        pair = layer.mlp.experts
        for key in ("up", "down"):
            x = getattr(pair, key)
            if type(x) is Split:
                w3.transform(x.three)
                x.four.fragment_words = True
                setattr(pair, key, mixed.Expert(x.three, x.four, x.indices))
            elif type(x) is trellis.Expert:
                w3.transform(x)
            else:
                x.fragment_words = True
        pair._storage = pair._signature()
    del model._gb10_expert_mask
    return model


def load_expert_widths(root, mask, *, lookup=True, rust_table=True):
    """Convert one pinned BF16 snapshot. Save before calling prepare_."""
    from .loader import _load

    if type(lookup) is not bool:
        raise ValueError("Use a boolean for P4 table lookup")
    pairs = plan(mask)
    return _load(
        root,
        bits=pairs,
        ple_bits=3,
        dense="hybrid",
        compact=True,
        group=128,
        weighted=True,
        trellis=True,
        signed_scales=True,
        cyclic=True,
        closed_search=True,
        micro=True,
        micro_lookup=lookup,
        rust_table=rust_table,
        expert_mask=tuple(mask),
    )
