"""One bounded chain of synthetic serial steps per 16 independent graph slots."""

from copy import deepcopy

from .stream import _check


def slots(width):
    """Scramble each walk to break the ordinary time order of a stripe."""
    for offset in range(0, width, 16):
        rows = range(offset, min(offset + 16, width))
        # For 16 rows the order is 15,13,...,1,14,12,...,0.
        yield from rows[::-2]
        yield from rows[-2::-2]


def _memory(slot):
    """Include entire key/value capacities, even positions not yet live."""
    from .drain import _payload

    indexed = ("keys", "values", "groups", "tail")
    prefixes = getattr(slot, "prefixes", {})
    for prefix in prefixes.values():
        for name in indexed:
            yield getattr(prefix, name)
    for name, tensor in _payload(slot):
        if not prefixes or name not in indexed:
            yield tensor


def _disjoint(group):
    # A shared base can hide a storage error if all valid values of a
    # shorter prefix happen to equal the beginning of a longer one.
    # Adjacent slices of a joint allocation are allowed, overlap is not.
    ranges = []
    for slot in (group.runner, *group.slots):
        for tensor in _memory(slot):
            size = 1 + sum(
                (n - 1) * s for n, s in zip(tensor.shape, tensor.stride(), strict=True)
            )
            if not tensor.numel() or size != tensor.numel():
                raise RuntimeError("Unexpected synthetic cache strides")
            address = tensor.data_ptr()
            ranges.append((address, address + size * tensor.element_size()))
    end = 0
    for a, b in sorted(ranges):
        if a < end:
            raise RuntimeError("Block verification failed synthetic cache overlap")
        end = b


class Chains:
    """Reuse synthetic base prefills only during graph construction.

    The two walks start from the same saved prefill but advance separately.
    At step j the prefix of length 11+j is the base followed by earlier
    tokens in this walk. Interleave rows in reverse order so a kernel
    treating consecutive requests as time steps will fail this check.
    Real requests always reload their own cache.
    """

    def __init__(self, runner, seeds):
        self.bases = {
            j: (runner._prefill(seeds[j]).cache, seeds[j].size(1))
            for j in range(0, len(seeds), 16)
        }

    def warm(self, j):
        # The initial two eager launches write to their own stores. Never
        # mutate the reference bases or bind a graph to the same slot twice.
        cache, n = self.bases[j - j % 16]
        return deepcopy(cache), n

    def walk(self, group, *, compare):
        from .drain import _copy_cache, _payload

        runner = group.runner
        for j, index in enumerate(slots(group.width)):
            slot = group.slots[index]
            if j in self.bases:
                cache, n = self.bases[j]
                runner._load(cache, n)
            if runner.length != 11 + j:
                raise RuntimeError("Unexpected prefix length in the synthetic walk")
            if compare is None:
                _copy_cache(runner, slot)
            score = runner._step(group.tokens[index : index + 1])
            if compare is None:
                continue
            _check(compare[index : index + 1], score, "independent logits")
            slot.length += 1
            if slot.length != runner.length:
                raise RuntimeError("Synthetic batch length changed")
            for (name, a), (key, b) in zip(
                _payload(slot), _payload(runner), strict=True
            ):
                if name != key:
                    raise RuntimeError("Synthetic cache order changed")
                _check(a, b, name)

    def check(self, group):
        tokens = group.tokens.clone()
        self.walk(group, compare=None)
        _disjoint(group)
        group.graph.replay()
        _disjoint(group)
        _check(group.tokens, tokens, "immutable test inputs")
        self.walk(group, compare=group._score(True))
