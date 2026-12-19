"""Bounded proposal search for up to 1023 consecutive tokens within one response."""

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


# Qwen4-35B-A3B c93e56b tokenizes each ASCII decimal digit separately
# (15..24). A wrong proposal can only cost a verification, never an ID.
_DIGIT = 15


def _fields(ids, limit=192):
    """Collapse decimal strings into (value, minimum_width) pairs.

    Leave a partial last field out of the pattern search. Its observed
    digits must agree with the start of the proposal before we use it.
    """
    seq = []
    digits = []
    start = max(0, len(ids) - limit)
    cropped = start and _DIGIT <= ids[start - 1] < _DIGIT + 10
    for token in ids[start:]:
        if _DIGIT <= token < _DIGIT + 10:
            if not cropped:
                digits.append(token)
                if len(digits) > 9:
                    return [], []
            continue
        if digits:
            value = 0
            for digit in digits:
                value = 10 * value + digit - _DIGIT
            seq.append((value, len(digits) if digits[0] == _DIGIT else 1))
            digits = []
        cropped = False
        seq.append(token)
    return seq, digits


def _step(seq, p):
    """Compare two preceding rows. Keep matched numbers, step changed ones."""
    inc = {}
    fixed = 0
    for i in range(p):
        a, b = seq[i - p * 2], seq[i - p]
        if type(a) is int:
            if a != b:
                return None
            fixed += 1
        else:
            if type(b) is int:
                return None
            d = b[0] - a[0]
            if abs(d) > 64:
                return None
            inc[i] = d, max(a[1], b[1])
    if fixed >= 5 and any(d for d, _ in inc.values()):
        return inc
    return None


def counters(ids, width=15):
    if type(width) is not int or width not in (15, 31, 63, 127):
        raise ValueError("Expected 15, 31, 63 or 127 decimal proposals")
    if len(ids) < 24:
        return ()
    seq, digits = _fields(ids)
    if not any(type(item) is tuple for item in seq):
        return ()
    for p in range(6, min(64, len(seq) // 2) + 1):
        inc = _step(seq, p)
        if not inc:
            continue
        span = []
        for j in range(width + len(digits)):
            i = j % p
            item = seq[i - p]
            if type(item) is int:
                span.append(item)
            else:
                d, w = inc[i]
                number = item[0] + (j // p + 1) * d
                if not 0 <= number < 10**9:
                    break
                span.extend(_DIGIT + int(c) for c in str(number).zfill(w))
            if len(span) >= width + len(digits):
                if span[: len(digits)] == digits:
                    return tuple(span[len(digits) : len(digits) + width])
                break
    return ()


def periodic(ids, budget, *, cycle_width=128):
    """Propose recurring records from this answer's accepted tokens only.

    Compare two whole cycles in field space. A cycle may contain several
    records with different categorical fields or token lengths. Advance
    each decimal independently at its own phase. Never extrapolate token
    IDs, use unseen text or accept without the ordinary target verifier.
    """
    if (
        budget < 15
        or len(ids) < 24
        or not any(_DIGIT <= t < _DIGIT + 10 for t in ids[-128:])
    ):
        return ()
    if type(cycle_width) is not int or cycle_width not in (128, 256, 512, 1024):
        raise ValueError("Use 128, 256, 512 or 1024 periodic positions")
    width = next(
        w
        for w in (1023, 511, 255, 127, 63, 31, 15)
        if min(budget, cycle_width - 1) >= w
    )
    seq, digits = _fields(ids, limit=1536)
    if not seq:
        return ()
    # A quick literal / decimal mask keeps the full comparisons sparse.
    mask = [t if type(t) is int else -1 for t in seq]
    key = mask[-8:]
    for p in range(8, min(512, len(seq) // 2) + 1):
        if mask[-p - 8 : -p] != key or mask[-2 * p : -p] != mask[-p:]:
            continue
        if mask[-p:].count(-1) > p - 6:
            continue
        rules = {}
        for i, item in enumerate(seq[-p:]):
            if type(item) is tuple:
                prior, pad = seq[i - 2 * p]
                delta = item[0] - prior
                if abs(delta) > 65535:
                    break
                rules[i] = delta, max(pad, item[1])
        else:
            if not any(d for d, _ in rules.values()):
                continue
            want = width + len(digits)
            span = []
            for j in range(want):
                lap, i = divmod(j, p)
                token = seq[i - p]
                if type(token) is int:
                    span.append(token)
                else:
                    d, pad = rules[i]
                    number = token[0] + (lap + 1) * d
                    if not 0 <= number < 10**9:
                        break
                    span.extend(_DIGIT + int(c) for c in str(number).zfill(pad))
                # Do not skip an inconsistent partial number at a carry.
                if len(span) >= want:
                    if span[: len(digits)] == digits:
                        return tuple(span[len(digits) : want])
                    break
    return ()


def _numbers(ids):
    """Yield only complete decimal fields. Saturate long numbers in bounded time."""
    start = None
    for j, t in enumerate(ids):
        if _DIGIT <= t < _DIGIT + 10:
            if start is None:
                start = j
                value = 0
            value = min(10**9, value * 10 + t - _DIGIT)
        elif start is not None:
            yield start, value
            start = None


def _count_hint(prompt):
    return next((n for _, n in _numbers(prompt) if 16 <= n <= 32768), None)


def _limit_cycle(ids, proposal, count):
    """A possible list length may reduce work, never end a response.

    Only reduce the width of a fully formed periodic proposal. Four
    consecutive fields at nearly equal intervals must frame a unique
    estimated boundary. Every retained ID still goes to the same target.
    """
    if count is None or len(proposal) < 63:
        return proposal
    first = next(_numbers(ids[:192]), None)
    if first is None or first[1] >= 10**6:
        return proposal
    stop = first[1] + count
    points = [set() for _ in range(4)]
    lead = ids[-128:]
    clipped = len(ids) > 128 and _DIGIT <= ids[-129] < _DIGIT + 10
    for j, n in _numbers([*lead, *proposal]):
        if clipped and j == 0:
            continue
        idx = n - stop + 2
        if 0 <= idx <= 3:
            points[idx].add(j - len(lead))
    if not all(points):
        return proposal
    end = None
    for j in points[2]:
        if j < 1:
            continue
        for prev in points[1]:
            gap = j - prev
            if not 3 <= gap <= 128:
                continue
            if any(prev - gap + i in points[0] for i in range(-2, 3)) and any(
                j + gap + i in points[3] for i in range(-2, 3)
            ):
                if end is not None and end != j:
                    return proposal
                end = j
                break
    if end is None:
        return proposal
    # First position is the preceding token. Round up to a captured graph.
    width = 1 << max(4, end.bit_length())
    return proposal[: width - 1]


class SeriesSuffix(WideSuffix):
    """Try decimal fields before the original bounded proposal search."""

    series = False
    extend = False
    extend_again = False
    octet = False
    periodic = False
    cycle_width = 128
    from_cycle = False
    count = None

    def hint(self, prompt, cuts):
        self.count = _count_hint(prompt)
        self.cuts = cuts

    def continuation(self, ids, budget):
        self.from_cycle = False
        if self.periodic and self.octet:
            cycle = periodic(ids, budget, cycle_width=self.cycle_width)
            if cycle:
                self.series = self.from_cycle = True
                if self.count is None:
                    return cycle
                reduced = _limit_cycle(ids, cycle, self.count)
                if len(reduced) < len(cycle):
                    self.cuts.append((len(ids), len(cycle) + 1, len(reduced) + 1))
                return reduced
        hint = ()
        for width, enabled in (
            (127, self.octet and self.extend and self.extend_again),
            (63, self.extend and self.extend_again),
            (31, self.extend),
            (15, True),
        ):
            if enabled and budget >= width:
                hint = counters(ids, width)
                if hint:
                    break
        self.series = bool(hint)
        return hint or super().continuation(ids, budget)
