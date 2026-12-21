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


class CodePromptLookup(PromptLookup):
    """Scale the proposed span with the length of the confirmed prompt match.

    These are only hints for full target verification. Short, ambiguous anchors
    in code are frequent. A large block is useful mainly after an uninterrupted
    copy. Never take a row count outside this runner's captured widths.
    """

    anchor = 4
    history = 512

    def __init__(self, tokens, blocks):
        if not all(width in blocks for width in (8, 16, 32, 64, 128)):
            raise ValueError("Code lookup needs target blocks through 128 rows")
        self.widths = tuple(
            w - 1 for w in (512, 256, 128, 64, 32, 16, 8) if w in blocks
        )
        super().__init__(tokens)

    def _width(self, best):
        for required, width in ((384, 511), (160, 255), (56, 127), (28, 63), (12, 31)):
            if best >= required:
                return min(width, self.widths[0])
        return 15


class WidePromptLookup(PromptLookup):
    """Opt in for near-copy edits. A short match can waste a full block."""

    anchor = 4

    def _width(self, best):
        return 127


class EditPromptLookup(WidePromptLookup):
    """Predict repeated short replacements within a single request.

    Recover at most one substitution from the verified answer immediately
    before the current matching run. Never train on proposed tokens, touch
    a different request, infer insertions at a boundary, or cross a control
    token. Any proposed change is subject to ordinary target verification.
    """

    guard = False

    def _edit(self, start, verified):
        source = self.tokens
        i, j = start - self.anchor, len(verified) - self.anchor
        # Find the most recent change. Looking back one block is enough for
        # densely repeated substitutions and bounds work on a long answer.
        stop = max(0, start - 128)
        while i > stop and j > 0 and source[i - 1] == verified[j - 1]:
            if source[i - 1] >= self.special:
                return None
            i -= 1
            j -= 1
        if i <= stop or min(i, j) <= self.anchor:
            return None
        # Minimize total replaced tokens. Refuse ties rather than infer a
        # rule from an ambiguous alignment. Require four raw tokens on both
        # sides, including at the beginning of the generated answer.
        for size in range(2, 9):
            match = None
            for take in range(max(1, size - 4), min(4, size - 1) + 1):
                left, right = i - take, j - (size - take)
                if min(left, right) < self.anchor:
                    continue
                if source[left] == verified[right] or source[
                    left - self.anchor : left
                ] != tuple(verified[right - self.anchor : right]):
                    continue
                if (
                    max(source[left - self.anchor : i]) >= self.special
                    or max(verified[right:j]) >= self.special
                ):
                    continue
                if match is not None:
                    return None
                match = source[left:i], tuple(verified[right:j])
            if match is not None:
                # The answer can explicitly retain an old value after a
                # change. Only consider complete occurrences within this
                # verified, exactly aligned run, never the next proposal.
                if self.guard:
                    old, _ = match
                    if any(
                        source[t : t + len(old)] == old
                        for t in range(i, start - len(old) + 1)
                    ):
                        return None
                return match
        return None

    def find(self, verified, budget):
        result = super().find(verified, budget)
        if result is None:
            return None
        start, span = result
        rule = self._edit(start, verified)
        if rule is None:
            return result
        old, new = rule
        if old[0] not in span:
            return result
        # Substitute in the original continuation only. A replacement may
        # itself contain the old token and must never be rewritten again.
        words = []
        offset = 0
        while offset < len(span):
            if span[offset : offset + len(old)] == old:
                words.extend(new)
                offset += len(old)
            else:
                words.append(span[offset])
                offset += 1
        for width in self.widths:
            if width <= min(len(words), len(span)):
                return start, tuple(words[:width])
        return result


class GuardedPromptLookup(EditPromptLookup):
    """Stop applying a substitution after a confirmed exception."""

    guard = True
