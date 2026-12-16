"""Bounded proposal search for 15 consecutive tokens within one response."""

from collections import deque

from .suffix import Suffix


class WideSuffix:
    """Reuse a repeated span or extend one changing field of a regular series.

    Token ids need not reflect arithmetic. Extrapolated ids, like all others,
    must match the full target. Never infer values outside the vocabulary.
    """

    def __init__(self):
        self.short = Suffix()
        self.next_end = 8
        self.buckets = {}

    def _wide(self, ids):
        n = len(ids)
        for end in range(self.next_end, n - 15 + 1):
            for key in Suffix._keys(ids, end):
                q = self.buckets.get(key)
                if q is None:
                    q = self.buckets[key] = deque(maxlen=8)
                q.append(end)
            self.next_end = end + 1
        if n < 24:
            return ()
        hits = set()
        for key in Suffix._keys(ids, n):
            hits.update(self.buckets.get(key, ()))
        matches = [i for i in sorted(hits, reverse=True) if Suffix._similar(ids, n, i)]
        if len(matches) < 2:
            return ()
        a, b = matches[:2]
        v, u = ids[a : a + 15], ids[b : b + 15]
        if v == u:
            return tuple(v)
        if len(matches) < 3:
            return ()
        c = matches[2]
        if n - a != a - b or a - b != b - c:
            return ()
        earlier = ids[c : c + 15]
        changed = [i for i in range(15) if u[i] != v[i]]
        if changed[-1] - changed[0] > 1:
            return ()
        result = []
        for x, y, z in zip(earlier, u, v, strict=True):
            value = z + (z - y)
            if z - y != y - x or not 0 <= value < 248320 or value in (248044, 248046):
                return ()
            result.append(value)
        return tuple(result)

    def continuation(self, ids, budget):
        if budget >= 15:
            wide = self._wide(ids)
            if wide:
                return wide
        return self.short.continuation(ids, budget)
