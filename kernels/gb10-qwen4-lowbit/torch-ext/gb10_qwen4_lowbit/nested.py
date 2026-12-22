"""Select one nested width for a private Qwen4 model before creating the decoder.

Use one decoder per context. The graph borrows the addresses of each
projection. It must never outlive this context. This path handles individual
prompts and serial generation, including opt-in prefill and verification panels. The
separate queue kernels do not consume these tables.
"""

from contextlib import contextmanager

import torch

from . import checks, lane_tables, progressive
from .model import PackedExperts, _mix


class Expert(torch.nn.Module):
    group = 32
    fragment_words = True
    progressive_prefix = True

    def __init__(self, projection, *, grouped=False, stream=False, panel=False):
        super().__init__()
        if type(projection) not in (progressive.Projection, lane_tables.Projection):
            raise ValueError("Expected a prepared prefix or adaptive table")
        self.adaptive = type(projection) is lane_tables.Projection
        self.pairs = projection.pairs if self.adaptive else False
        self.walsh = projection.walsh if self.adaptive else False
        self.sign128 = projection.sign128 if self.adaptive else False
        self.exceptions = projection.exceptions if self.adaptive else 0
        self.radix84 = projection.radix84 if self.adaptive else False
        self.striped = projection.striped if self.adaptive else False
        self.dual = projection.dual if self.adaptive else False
        self.quint = projection.quint if self.adaptive else False
        if self.radix84 and (stream or panel):
            raise ValueError("Five-digit packets require standard table dispatch")
        if self.exceptions and (stream or panel):
            raise ValueError("BF16 exceptions require standard table dispatch")
        if type(grouped) is not bool or (grouped and not self.adaptive):
            raise ValueError("Grouping requires adaptive-table projections")
        if type(stream) is not bool or (
            stream and (not self.adaptive or projection.padded or self.pairs)
        ):
            raise ValueError("Streaming requires compact adaptive weights")
        if type(panel) is not bool or (
            panel and (not self.adaptive or projection.padded or self.pairs or stream)
        ):
            raise ValueError("Verification panels require compact scalar tables")
        self.panel = panel
        self.grouped = grouped
        self.stream = stream
        self.padded = projection.padded if self.adaptive else None
        self.shape = projection.validate()
        self.bits = projection.bits
        self.register_buffer("low", projection.low)
        self.register_buffer("table", projection.table)
        self.eval()

    def view(self):
        if self.training or not self.fragment_words or self.group != 32:
            raise ValueError("Expected an unmodified prepared projection")
        if self.adaptive is True:
            return lane_tables.Projection(
                self.shape,
                self.bits,
                self.low,
                self.table,
                self.padded,
                self.pairs,
                self.walsh,
                self.sign128,
                self.exceptions,
                self.radix84,
                self.striped,
                self.dual,
                self.quint,
            )
        if (
            self.adaptive is not False
            or self.padded is not None
            or self.pairs is not False
            or self.walsh is not False
            or self.sign128 is not False
            or self.exceptions != 0
            or self.radix84 is not False
            or self.striped is not False
            or self.dual is not False
            or self.quint is not False
        ):
            raise ValueError("Invalid adaptive table flags")
        return progressive.Projection(self.shape, self.bits, self.low, self.table)


def carrier(full, levels):
    """Read only low magnitude bits through a four-bit physical carrier.

    Keep the refinement planes intact. Their table entries repeat exactly,
    so this computes the lower-precision function through a second kernel.
    """
    if type(full) is not progressive.Projection or full.bits != 4:
        raise ValueError("Expected a four-bit projection")
    shape = full.validate()
    if (
        not isinstance(levels, torch.Tensor)
        or levels.shape not in ((16, 2), (16, 4))
        or levels.dtype != torch.bfloat16
        or levels.device != full.low.device
        or not levels.is_contiguous()
        or levels.is_neg()
        or not bool(((levels > 0) & (levels <= 8)).all())
    ):
        raise ValueError("Expected a two- or three-bit magnitude table")
    table = progressive._table(levels.repeat(1, 8 // levels.size(1)), 4)
    return progressive.Projection(shape, 4, full.low, table)


def routed(x, ids, gates, up, down, act):
    if type(up) is not Expert or type(down) is not Expert:
        raise ValueError("Expected a pair of nested expert projections")
    a, b = up.view(), down.view()

    if (
        up.pairs is not down.pairs
        or up.walsh is not down.walsh
        or up.sign128 is not down.sign128
        or up.exceptions != down.exceptions
        or up.radix84 is not down.radix84
        or up.striped is not down.striped
        or up.dual is not down.dual
        or up.quint is not down.quint
    ):
        raise ValueError("Mismatched pair tables")
    if type(up.grouped) is not bool or up.grouped is not down.grouped:
        raise ValueError("Mismatched expert grouping")
    if type(up.stream) is not bool or up.stream is not down.stream:
        raise ValueError("Mismatched expert streaming")
    limit = 2048 if up.grouped else 128

    def apply(rows, routes, scores):
        if up.grouped and len(rows) >= 2:
            return _mix(lane_tables.grouped(rows, routes, a, b, act), scores)
        if up.stream:
            gate, val = a.project(rows, routes, stream=True).chunk(2, -1)
            return _mix(b.project(act(gate) * val, routes, stream=True), scores)
        gate, val = a.project(rows, routes).chunk(2, -1)
        return _mix(b.project(act(gate) * val, routes), scores)

    if x.size(0) <= limit:
        return apply(x, ids, gates)
    return torch.cat(
        [
            apply(*part)
            for part in zip(
                x.split(limit), ids.split(limit), gates.split(limit), strict=True
            )
        ],
        0,
    )


@contextmanager
def activate(model, pairs, *, grouped=False, stream=False, panel=False):
    """Replace all 80 expert projections together on a private prepared model."""
    layers = model.model.language_model.layers
    if model.training or len(layers) != 40 or len(pairs) != 40:
        raise ValueError("Expected all 40 decoder blocks in eval mode")
    device = model.model.language_model.embed_tokens.weight.device
    if not checks.supported(device) or torch.cuda.is_current_stream_capturing():
        raise ValueError("Select GB10 experts before creating the decoder")
    old = []
    new = []
    pointers = set()
    for layer, (up, down) in zip(layers, pairs, strict=True):
        src = layer.mlp.experts
        if (
            type(src) is not PackedExperts
            or src.training
            or src._storage != src._signature()
            or src._forward_hooks
            or src._forward_pre_hooks
            or "forward" in vars(src)
            or not all(
                getattr(w, "fragment_words", False)
                and w.low.device == device
                and type(w) is not Expert
                for w in (src.up, src.down)
            )
        ):
            raise ValueError("Expected a private prepared model")
        pair = (
            Expert(up, grouped=grouped, stream=stream, panel=panel),
            Expert(down, grouped=grouped, stream=stream, panel=panel),
        )
        if (
            pair[0].pairs is not pair[1].pairs
            or pair[0].walsh is not pair[1].walsh
            or pair[0].sign128 is not pair[1].sign128
            or pair[0].exceptions != pair[1].exceptions
            or pair[0].radix84 is not pair[1].radix84
            or pair[0].striped is not pair[1].striped
            or pair[0].dual is not pair[1].dual
            or pair[0].quint is not pair[1].quint
        ):
            raise ValueError("Mismatched pair tables")
        if panel and pair[0].bits != pair[1].bits:
            raise ValueError("Verification panels require matched widths")
        for w, shape in zip(pair, checks.PROJECTIONS, strict=True):
            ptr = w.low.untyped_storage().data_ptr()
            if w.shape != shape or w.low.device != device or ptr in pointers:
                raise ValueError("Expected 80 distinct GB10 expert projections")
            pointers.add(ptr)
        old.append(src)
        new.append(PackedExperts(src, *pair))
    try:
        for layer, replacement in zip(layers, new, strict=True):
            layer.mlp.experts = replacement
        yield model
    finally:
        for layer, original in zip(layers, old, strict=True):
            layer.mlp.experts = original
