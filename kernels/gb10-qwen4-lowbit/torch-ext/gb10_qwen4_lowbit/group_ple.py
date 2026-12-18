"""Share the PLE launches across 32..128 requests with private histories."""

import torch

from . import lexical, ple

IDS = "ple_independent_ids"
FILTER = "ple_independent_filter"
WIDTHS = (32, 64, 96, 128)
CH = 8192


def _histories(slots):
    for slot in slots:
        layer = slot.private.layers[1]
        if layer.record_past:
            raise ValueError("Grouped PLE is for committed decode only")
        yield layer.conv_states[2], layer.conv_states[1]


def _valid_pair(a, b, device):
    return ple._tensor(a, device, (1, 2), torch.int64) and ple._tensor(
        b, device, (1, CH, 9), torch.bfloat16
    )


def _indices(binding, embedding, tokens, ids):
    _, functions, launch = binding
    width = tokens.size(0)
    out = tokens.new_empty((width, 1, 16))
    launch(
        functions[IDS],
        width,
        16,
        tokens,
        ids,
        embedding.layer_multipliers,
        embedding.ngram_heads_vocab_sizes,
        embedding.ngram_heads_offsets,
        out,
    )
    return out


def _filter(binding, state, normalized, weight, table, z, x):
    _, functions, launch = binding
    out = torch.empty_like(x)
    launch(
        functions[FILTER],
        x.size(0) * 32,
        256,
        state,
        normalized,
        weight,
        table,
        z,
        x,
        out,
    )
    return out


class Rows:
    """The existing slot loader restores each view at admission or refill."""

    def __init__(self, runner, slots):
        self.device = runner.device
        self.layer = runner.text.layers[1].ple
        ple.qualify(self.layer, runner.front, attention=runner.attention)
        if not (
            ple._tensor(
                self.layer.key_proj.weight, self.device, (8192, 2048), torch.bfloat16
            )
            and ple._tensor(
                self.layer.value_proj.weight, self.device, (2048, 2048), torch.bfloat16
            )
        ):
            raise ValueError("Expected the two BF16 PLE projections")
        self.width = len(slots)
        if (
            self.width not in WIDTHS
            or len({id(s.private.layers[1]) for s in slots}) != self.width
        ):
            raise ValueError("Expected 32, 64, 96 or 128 distinct PLE histories")
        fields = list(_histories(slots))
        if not all(_valid_pair(a, b, self.device) for a, b in fields):
            raise ValueError("Unexpected GB10 PLE cache shape")
        self.ids, self.state = (torch.cat(t) for t in zip(*fields, strict=True))
        self._owned = (self.ids, self.state)
        self._ptrs = (self.ids.data_ptr(), self.state.data_ptr())
        self._views = tuple(zip(self.ids.split(1), self.state.split(1), strict=True))
        for slot, (a, b) in zip(slots, self._views, strict=True):
            store = slot.private.layers[1].conv_states
            store[2], store[1] = a, b

    def check(self, slots):
        if not (
            len(slots) == self.width
            and self.ids is self._owned[0]
            and self.state is self._owned[1]
            and ple._tensor(self.ids, self.device, (self.width, 2), torch.int64)
            and ple._tensor(
                self.state, self.device, (self.width, CH, 9), torch.bfloat16
            )
            and self._ptrs == (self.ids.data_ptr(), self.state.data_ptr())
        ):
            raise RuntimeError("Grouped PLE storage changed")
        for i, ((a, b), (x, y)) in enumerate(
            zip(_histories(slots), self._views, strict=True)
        ):
            if not (
                a is x
                and b is y
                and _valid_pair(a, b, self.device)
                and a.data_ptr() == self._ptrs[0] + i * 16
                and b.data_ptr() == self._ptrs[1] + i * CH * 9 * 2
            ):
                raise RuntimeError("A PLE slot was detached from its own history")

    def start(self, group):
        if not (
            group.part_sizes == (8,) * (self.width // 8)
            and ple._tensor(group.tokens, self.device, (self.width, 1), torch.int64)
            and ple._tensor(group.positions, self.device, (self.width,), torch.int64)
        ):
            raise ValueError("Unexpected grouped token or position layout")
        # One broadcast across the batch. Recompose the three RoPE grids
        # with the model's own implementation and split at attention boundaries.
        x = group.runner.text.embed_tokens(group.tokens)
        angles = group.runner.text.rotary_emb(x, group.positions.view(1, self.width, 1))
        spans = group.part_sizes
        return x.repeat(1, 1, 4).split(spans), tuple(
            zip(*(a.split(spans) for a in angles), strict=True)
        )

    def forward(self, group, layer, values):
        runner = group.runner
        device = self.device
        if not (
            layer is self.layer
            and group.part_sizes == (8,) * (self.width // 8)
            and torch.cuda.current_device() == device.index
            and ple._tensor(group.tokens, device, (self.width, 1), torch.int64)
            and len(values) == self.width // 8
            and all(ple._tensor(t, device, (8, 1, CH), torch.bfloat16) for t in values)
            and ple._tensor(runner.tables[0], device, (65536,), torch.bfloat16)
        ):
            raise ValueError("Expected independent private GB10 PLE decode rows")
        self.check(group.slots)
        binding = runner.front
        emb = layer.ple_embedding
        keys = _indices(binding, emb, group.tokens, self.ids)
        rows = emb.ngram_embedding(keys).view(self.width, 1, 2048)
        # Within each 16-row panel we only share weights.
        y = torch.cat(
            [
                lexical.projections(r, layer.key_proj.weight, layer.value_proj.weight)
                for r in rows.split(16)
            ]
        )
        x = torch.cat(values)
        z, normalized = ple._gate(runner.attention, layer, x, y)
        out = _filter(
            binding, self.state, normalized, layer.conv1d.weight, runner.tables[0], z, x
        )
        return out.split(group.part_sizes)
