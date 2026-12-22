"""Check sparse suffix counts against explicit non-overlapping subsets."""

import itertools
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import suffix_limit as sl


def exhaustive(events):
    best = [0, 0]
    for mask in itertools.product((False, True), repeat=len(events)):
        first = 1
        accepted = proposed = 0
        for take, (n, width, hits) in zip(mask, events, strict=True):
            if not take:
                continue
            if n < first:
                break
            first = n + hits + 1
            accepted += max(0, hits - 1)
            proposed += width - 1
        else:
            best = [max(best[0], accepted), max(best[1], proposed)]
    return tuple(best)


def test_limits_exhaustive_and_overlap():
    rng = random.Random(612)
    for _ in range(80):
        events = []
        for start in sorted(rng.sample(range(16, 34), rng.randrange(9))):
            width = rng.randint(4, 7)
            events.append([start, width, rng.randint(0, width)])
        assert sl.bounds(events, 45, 50) == exhaustive(events)
    assert sl.bounds([[16, 4, 4], [17, 7, 7], [21, 4, 4]], 30, 32) == (6, 6)
    assert sl.bounds([[16, 4, 2], [18, 4, 4], [19, 7, 0]], 25, 30) == (3, 9)


@pytest.mark.parametrize(
    "events",
    [
        [[15, 4, 1]],
        [[16, 4, 2], [16, 4, 2]],
        [[18, 7, 0], [17, 6, 1]],
        [[16, 3, 2]],
        [[16, 8, 3]],
        [[16, 4, -1]],
        [[16, 4, 5]],
        [[16, 4, False]],
        [[16.0, 4, 4]],
        [[21, 4, 0]],
        [[19, 4, 4]],
    ],
)
def test_invalid_event(events):
    with pytest.raises(ValueError):
        sl.bounds(events, 23, 25)


def test_stop_digest_and_proposals():
    def row(ids):
        return {
            "task": "ko",
            "length": len(ids),
            "eos": True,
            "output_sha256": sl.ev.fingerprint(ids),
        }

    values = [1] * 25 + [sl.ev.EOS[0]]
    receipt = row(values)
    hits = sl.scan(values, receipt, sl.matcher())
    assert hits[0] == [16, 7, 7] and hits[-1] == [25, 7, 0]
    assert sl.bounds(hits, 26, 384) == exhaustive(hits)
    for bad in (
        [2, *values[1:]],
        values[:-1] + [3],
        values[:-2] + [sl.ev.EOS[0], sl.ev.EOS[1]],
        values[:-1],
    ):
        with pytest.raises(ValueError):
            sl.scan(bad, receipt, sl.matcher())


def test_sparse_records_match_by_index():
    rows = [{"task": "kmmlu", "length": 22}, {"task": "ko", "length": 32}]
    result = sl.summarize_hits("reference", rows, [[1, [[17, 5, 3]]]])[0]
    assert result["tokens"] == 54
    assert result["candidate_answers"] == result["matching_answers"] == 1
    assert result["max_matched"] == 2 and result["max_proposed"] == 4
    for bad in (
        [[1, []]],
        [[-1, [[17, 5, 3]]]],
        [[2, [[17, 5, 3]]]],
        [[0, [[17, 5, 3]]]] * 2,
    ):
        with pytest.raises(ValueError):
            sl.summarize_hits("reference", rows, bad)
