"""Conservative, single-request prompt lookup for exact greedy verification.

Only the proposal comes from the prompt. A target mismatch rejects its
remaining tokens, just as for the answer-only suffix heuristic.
"""

from collections import deque


class PromptLookup:
    """Match the verified answer against a bounded set of input-token spans."""

    anchor = 6
    history = 48
    widths = (127, 63, 31, 15, 7)
    # This checkpoint reserves a separate ID range for chat/control tokens.
    special = 248044

    def __init__(self, tokens):
        self.tokens = tuple(tokens)
        self.buckets = {}
        for end in range(self.anchor, len(self.tokens) - 7 + 1):
            key = self.tokens[end - self.anchor : end]
            if max(key) >= self.special:
                continue
            group = self.buckets.get(key)
            if group is None:
                group = self.buckets[key] = deque(maxlen=8)
            group.append(end)

    def _width(self, best):
        return 127 if best >= 32 else 31 if best >= 12 else 15

    def find(self, verified, budget):
        if budget < 7 or len(verified) < self.anchor:
            return None
        hits = self.buckets.get(tuple(verified[-self.anchor :]))
        if not hits:
            return None
        # Prefer a longer match to a more recent short one. Tied matches
        # may suggest only their common continuation.
        best = 0
        matches = []
        for end in reversed(hits):
            n = self.anchor
            while (
                n < min(end, len(verified), self.history)
                and self.tokens[end - n - 1] == verified[-n - 1]
                and self.tokens[end - n - 1] < self.special
            ):
                n += 1
            if n > best:
                matches = []
                best = n
            if n == best:
                matches.append(end)
        limit = min(budget, self._width(best))
        start = matches[0]
        for i in range(min(limit, len(self.tokens) - max(matches))):
            value = self.tokens[start + i]
            if value >= self.special or any(
                self.tokens[j + i] != value for j in matches[1:]
            ):
                limit = i
                break
        limit = min(limit, len(self.tokens) - max(matches))
        for width in self.widths:
            if width <= limit:
                return start, self.tokens[start : start + width]
        return None


class WidePromptLookup(PromptLookup):
    """Opt in for near-copy edits. A short match can waste a full block."""

    anchor = 4

    def _width(self, best):
        return 127
