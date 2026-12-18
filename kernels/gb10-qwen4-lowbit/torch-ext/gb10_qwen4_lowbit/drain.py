"""Drain a FIFO batch with smaller graph views of the original slot storage."""

from copy import copy

import torch

from .stream import _check


def _widths(width):
    """Keep whole projection stripes, then one attention group and two rows."""
    from .batch import _layout

    parts, stripes = _layout(width)
    if not 17 <= width <= 64:
        raise ValueError("Use 17..64 slots to compact the tail")
    sizes = [2, parts[0].stop, parts[stripes[0].stop - 1].stop]
    if len(stripes) > 2:
        sizes.append(parts[stripes[1].stop - 1].stop)
    return tuple(sizes)


def _part(part, n):
    # Never rebind any slot. Its original group must remain valid when a
    # subsequent generate_queue() call replays the full-width graph.
    p = copy(part)
    p.slots = part.slots[:n]
    p.tokens = part.tokens[:n]
    p.positions = part.positions[:n]
    p.states = {
        i: tuple(value[:n] for value in states) for i, states in part.states.items()
    }
    p.indexed = {i: group.leading(n) for i, group in part.indexed.items()}
    return p


def _payload(slot):
    yield "position", slot.position
    # _views returns the valid part of each live buffer and a reference
    # field. Only the live buffers participate in this device-to-device copy.
    for name, live, _ in slot._views(slot.private):
        yield name, live


def _copy_cache(a, b, *, verify=False):
    b.length = a.length
    for (name, x), (key, y) in zip(_payload(a), _payload(b), strict=True):
        if key != name or x.size() != y.size() or x.dtype != y.dtype:
            raise RuntimeError("Incompatible GB10 cache views")
        y.copy_(x)
        if verify:
            _check(y, x, "moved " + name)


def _transfer(batch, src, dst, *, verify=False):
    batch.tokens[dst].copy_(batch.tokens[src])
    _copy_cache(batch.slots[src], batch.slots[dst], verify=verify)
    if verify:
        _check(batch.tokens[dst], batch.tokens[src], "moved next token")


def prepare(group):
    """Build once, validating each graph on distinct synthetic inputs."""
    from .batch import _layout

    tiers = []
    runner = group.runner
    sizes = _widths(group.width)
    for width in reversed(sizes):
        spans, stripes = _layout(width)
        child = copy(group)
        # Smaller graphs still see the individual history views.
        child._group_ple = child._captured_ple = None
        child.row_norm = False
        child.width = width
        if width <= 16:
            child.expert_tile = 8
            child.attn_tile = 16
            child.int8_tile = False
            child.rust_mixer = False
        child.slots = group.slots[:width]
        child.positions = group.positions[:width]
        child.tokens = group.tokens[:width]
        child.stripes = stripes
        child.part_sizes = tuple(s.stop - s.start for s in spans)
        child.parts = (
            (_part(group.parts[0], 2),) if width == 2 else group.parts[: len(spans)]
        )
        if getattr(group, "_state_plan", None) is not None:
            # A narrower tail needs only a prefix of the parent buffers.
            # Keep its normal one-step writer and its own part metadata.
            child._state_plan = None
            child.parts = tuple(copy(p) for p in child.parts)
            for p in child.parts:
                p._pending_state = None
        if tuple(len(p.slots) for p in child.parts) != child.part_sizes:
            raise RuntimeError("Inconsistent compact batch layout")
        child._live = (
            torch.full_like(group._live, -1)
            if group._live is not None and width > 16
            else None
        )
        child._mask_value = None
        child._mask_trace = None
        seeds = [
            (torch.arange(11 + j, device=runner.device) * 71 + 39 + j).view(1, -1)
            for j in range(width)
        ]
        child.tokens[:, 0].copy_(torch.arange(width, device=runner.device) * 113 + 705)
        for slot, seed in zip(child.slots, seeds, strict=True):
            slot._load(runner._prefill(seed).cache, seed.size(1))
        child._capture(spans, seeds)
        tiers.append(child)

    # The preceding synthetic two-row comparison has valid updated slots.
    _transfer(group, 1, 0, verify=True)
    return tuple(reversed(tiers))


def compact(group, owners, tiers, transitions, step, *, verify=False):
    """Only active rows outside the new prefix move, into disjoint holes."""
    active = len(owners) - owners.count(None)
    target = next((t for t in tiers if t.width >= active), group)
    if target.width >= group.width:
        return group, owners
    if (plan := getattr(group, "_state_plan", None)) is not None:
        plan.finish()
    width = target.width
    kept = owners[:width]
    moves = []
    holes = iter(i for i, key in enumerate(kept) if key is None)
    for src in range(width, len(owners)):
        index = owners[src]
        if index is not None:
            dst = next(holes)
            _transfer(group, src, dst, verify=verify)
            kept[dst] = index
            moves.append([index, src, dst])
    transitions.append([step, group.width, width, moves])
    return target, kept
