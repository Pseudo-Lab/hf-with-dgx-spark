"""Search verified output history for a repeated continuation on the CPU.

No text, prompt identity, token frequency table or previous request is used.
Every returned token is still speculative, including an agreed first token.
"""

from collections import deque


class Suffix:
    """Use agreement of two earlier continuations, allowing a short variable field."""

    def __init__(self):
        self.buckets = {}
        self.next_end = 8

    @staticmethod
    def _keys(ids, end):
        return ((0, *ids[end - 8 : end - 5]), (1, *ids[end - 3 : end]))

    @staticmethod
    def _similar(ids, n, j):
        # Exact, or only one or two adjacent tokens changed. A field in
        # the middle cannot touch both three-token anchors.
        first = -1
        for k in range(1, 9):
            if ids[n - k] != ids[j - k]:
                if first < 0:
                    first = k
                elif k - first >= 2:
                    return False
        return True

    def continuation(self, ids, budget):
        """The caller appends only target-confirmed IDs to the same list."""
        n = len(ids)
        if budget < 4:
            return ()
        # Only complete prior examples enter the index. A bounded bucket
        # limits CPU work even when the same token is repeated for pages.
        for end in range(self.next_end, n - 7 + 1):
            for key in self._keys(ids, end):
                q = self.buckets.get(key)
                if q is None:
                    q = self.buckets[key] = deque(maxlen=8)
                q.append(end)
            self.next_end = end + 1
        if n < 16:
            return ()
        hits = set()
        for key in self._keys(ids, n):
            hits.update(self.buckets.get(key, ()))
        prev = None
        for j in sorted(hits, reverse=True):
            if not self._similar(ids, n, j):
                continue
            if prev is None:
                prev = j
                continue
            k = 0
            while k < min(7, budget) and ids[prev + k] == ids[j + k]:
                k += 1
            return tuple(ids[prev : prev + k]) if k >= 4 else ()
        return ()
