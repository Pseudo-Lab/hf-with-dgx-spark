"""Batch 32 single-token QSA updates while retaining each slot's causal cutoff."""

import torch

from . import int8_panel, moe
from .row_norm import coalesce


def _prefixes(slots, index):
    return tuple(slot.prefixes[index] for slot in slots)


class Heads:
    """Bind disjoint views once. No cache staging during graph replay."""

    def __init__(self, runner, slots, *, rust=False):
        if (
            runner.capacity != 2048
            or runner.gate_kv is None
            or len(slots) != 32
            or len(runner.prefixes) != 10
        ):
            raise ValueError("Expected 32 short slots and ten packed QSA layers")
        self.device = runner.device
        self.panels = {}
        for i in runner.prefixes:
            self.panels[i] = runner.attention.independent.Group(
                _prefixes(slots, i), panel=True, rust=rust
            )
        self._rust = rust
        self._owned = tuple(self.panels.items())
        self._buffers = tuple(
            (v, v.data_ptr())
            for _, panel in self._owned
            for v in (panel.keys, panel.values, panel.groups, panel.tail)
        )
        self.check(slots)

    def part(self, span):
        return {i: panel.section(span) for i, panel in self.panels.items()}

    def check(self, slots):
        if len(self.panels) != len(self._owned) or any(
            self.panels.get(i) is not panel or panel.rust is not self._rust
            for i, panel in self._owned
        ):
            raise RuntimeError("The captured QSA panel changed")
        tensors = (
            (v, shape)
            for _, panel in self._owned
            for v, shape in (
                (panel.keys, (32, 2, 2048, 256)),
                (panel.values, (32, 2, 2048, 256)),
                (panel.groups, (32, 512, 128)),
                (panel.tail, (32, 4, 256)),
            )
        )
        for (v, shape), (original, ptr) in zip(tensors, self._buffers, strict=True):
            if not (
                v is original
                and v.data_ptr() == ptr
                and v.device == self.device
                and v.shape == shape
                and v.is_contiguous()
                and v.dtype == torch.bfloat16
                and not v.is_neg()
            ):
                raise RuntimeError("The captured QSA buffer changed")
        for i, panel in self._owned:
            panel.check(_prefixes(slots, i))

    def attend(self, group, i, op, activations, angles, projected):
        q = coalesce(tuple(x for (x,) in projected), 8192, self.device)
        theta = tuple(
            coalesce(chunk, 64, self.device) for chunk in zip(*angles, strict=True)
        )
        x = coalesce(activations, 2048, self.device)
        # Gate/KV uses the checked 16-row kernel with the same partials.
        parts = [
            moe.projections(op, a, False, group.runner.gate_kv) for a in x.split(16)
        ]
        kv, index = (torch.cat(rows) for rows in zip(*parts, strict=True))
        rows = self.panels[i].append(op, q, kv, index, theta, group.positions)
        (output,) = int8_panel.project(group.runner.front, rows, op.o_proj)
        return output.split(8)
