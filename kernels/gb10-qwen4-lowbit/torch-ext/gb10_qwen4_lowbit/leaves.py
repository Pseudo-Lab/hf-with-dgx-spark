"""A common chain followed by two mutually exclusive last tokens.

The flattened target packs the sibling in its last row. It is not a
successor of the previous row. Only an accepted branch may update live
K/V, compressed keys, PLE or DeltaNet state. No logits are recomputed
during acceptance or rollback.
"""

from contextlib import contextmanager

import torch

from . import lexical, target
from .draft import Adaptive


def lexical_pair(runner, layer, x, ids, undo, stem, *, early=None):
    # Layer 0 already holds the last sibling's GDN convolution. Rewind
    # only the token history and the dilated-convolution state added by PLE.
    changes = undo[stem - 1]
    begin = len(changes)
    first = lexical.forward(runner, layer, x[:-1], ids[:-1], undo, early=early)
    if len(changes) != begin + 2:
        raise RuntimeError("Expected exactly two PLE histories")
    for dst, snapshot in changes[begin:]:
        dst.copy_(snapshot)
    other = lexical.forward(runner, layer, x[-1:], ids[-1:], [], early=early)
    return torch.cat((first, other))


def indexed(runner, prefix, op, q, kv, index, positions, undo, stem):
    if prefix.striped:
        raise ValueError("Sibling verification needs ordinary key storage")
    angles, offsets, groups = positions

    def append(sl):
        return runner.attention.causal.append(
            prefix,
            op,
            q[sl],
            kv[sl],
            index[sl],
            tuple(t[sl] for t in angles),
            offsets[sl],
        )

    first, tails, key = append(slice(None, -1))
    for j, changes in enumerate(undo):
        changes.extend(
            (
                (prefix.groups, key[j : j + 1], groups[j : j + 1]),
                (prefix.tail, tails[j : j + 1]),
            )
        )
    # Exactly one future position is overwritten by the second leaf.
    # The two writes are ordered. Avoid colliding scatter indices.
    pos = offsets[stem : stem + 1]
    for live in (prefix.keys[0], prefix.values[0], prefix.unsafe.view(1, -1)):
        undo[stem].append((live, live.index_select(1, pos), pos))
    prefix.tail.copy_(tails[stem - 1 : stem])
    other, _, _ = append(slice(-1, None))
    return torch.cat((first, other))


def preflight(runner, block):
    from .stream import _check

    # Distinguish rejection inside the shared path and either leaf.
    d = block.stem
    ids = (torch.arange(19, device=runner.device) * 13 + 135).view(1, -1)
    cache = runner._prefill(ids).cache
    tokens = (torch.arange(d + 2, device=runner.device) * 23 + 112).view(-1, 1)
    for end in range(1, d + 3):
        runner._load(cache, ids.size(1))
        path = tokens[:end] if end <= d + 1 else torch.cat((tokens[:d], tokens[-1:]))
        scores = torch.cat([runner._step(t).clone() for t in path.split(1)])
        expected = [(name, x.clone()) for name, x, _ in runner._views(cache)]
        runner._load(cache, ids.size(1))
        actual = block.verify(tokens[:1], tokens[1:])
        block.commit(runner, end)
        if block.buffered:
            block.buffer.finish()
        got = actual[:end] if end <= d + 1 else torch.cat((actual[:d], actual[-1:]))
        _check(got, scores, "leaf logits")
        if runner.position.item() != runner.length or runner.length != ids.size(
            1
        ) + len(path):
            raise RuntimeError("Sibling changed the logical position")
        for (name, x), (key, y, _) in zip(expected, runner._views(cache), strict=True):
            if name != key:
                raise RuntimeError("Unexpected leaf cache order")
            _check(x, y, "leaf " + name)


def validate(stems):
    if (
        type(stems) is not tuple
        or not stems
        or any(type(x) is not int or not 1 <= x <= 6 for x in stems)
        or len(set(stems)) != len(stems)
    ):
        raise ValueError("Choose distinct MTP final steps in 1..6")


@contextmanager
def prepare(runner, stems, *, deferred=False, joint_ple=False):
    """Prebuild before inference, and restore the original draft graph on exit."""
    validate(stems)
    p = runner.predictor
    if type(joint_ple) is not bool:
        raise ValueError("Expected a boolean for sibling PLE")
    if type(deferred) is not bool or (
        deferred and getattr(runner, "_flex", None) is None
    ):
        raise ValueError("Deferred leaves require one flexible bank")
    if not (
        type(p) is Adaptive
        and p.tiers is None
        and p.depth == 7
        and runner.head is None
        and runner.front is not None
        and runner.rust_ple
        and getattr(runner, "_window_buffer", None) is None
        and not any(v.striped for v in runner.prefixes.values())
        and getattr(p, "alternate", None) is None
        and getattr(runner, "_branches", None) is None
        and not torch.cuda.is_current_stream_capturing()
    ):
        raise ValueError("Expected ordinary MTP7, PLE and a full target vocabulary")
    graphs, predictions, probability = p.graphs, p.predictions, p.probability
    try:
        blocks = {}
        for stem in stems:
            blocks[stem] = target.Block(
                runner,
                stem + 2,
                p.taps,
                _stem=stem,
                _defer_leaf=deferred,
                _joint_leaf=joint_ple,
            )
            preflight(runner, blocks[stem])
        p.secondary = None
        p.alternate = torch.empty_like(p.last)
        p._capture(tuple(graphs))
        yield blocks
    finally:
        p.graphs, p.predictions = graphs, predictions
        p.probability = probability
        p.alternate = p.secondary = None


@contextmanager
def activate(runner, blocks, stems, *, minimum=0.0):
    """Use the conditional probability from the final 128-way draft shortlist."""
    validate(stems)
    if type(minimum) is not float or not 0.0 <= minimum <= 1.0:
        raise ValueError("Use a finite sibling probability in [0, 1]")
    if (
        getattr(runner, "_branches", None) is not None
        or runner.predictor.alternate is None
    ):
        raise RuntimeError("Expected a fresh, prepared leaf trial")
    chosen = {k: blocks[k] for k in stems}
    if any(b.stem != k or b.runner is not runner for k, b in chosen.items()):
        raise ValueError("Unexpected leaf graph")
    runner._branches = chosen
    runner._leaf_minimum = minimum
    try:
        yield
    finally:
        runner._branches = runner._leaf_minimum = None


def decide(candidates, choices, fixed):
    """Return logical count, one-based physical rollback and use of the sibling."""
    from .stream import _EOS, accepted

    stem = len(candidates) - 1
    if not (1 <= stem <= 6 and len(choices) == stem + 2):
        raise ValueError("Incomplete pair of leaves")
    n = accepted(candidates[:-1], choices[:-1], fixed)
    value = choices[stem - 1]
    if n == stem and candidates[-1] == value and (fixed or value not in _EOS):
        return stem + 1, stem + 2, True
    return n, n, False
