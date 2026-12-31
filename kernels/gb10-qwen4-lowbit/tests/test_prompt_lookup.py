"""Request-scoped lookups and replayed first-mismatch checks, without weights."""

import importlib
import random
from types import SimpleNamespace

import pytest

import lookup_check as audit


@pytest.fixture
def lookup(kernel):
    return importlib.import_module(kernel.__name__ + ".prompt_lookup").PromptLookup


@pytest.mark.parametrize(
    "prefix,budget,width",
    [
        (5, 127, 0),
        (6, 127, 15),
        (6, 6, 0),
        (11, 7, 7),
        (12, 30, 15),
        (12, 127, 31),
        (31, 127, 31),
        (32, 126, 63),
        (32, 127, 127),
        (48, 100, 63),
        (64, 200, 127),
    ],
)
def test_width(lookup, prefix, budget, width):
    ids = list(range(256))
    hit = lookup(ids).find(ids[:prefix], budget)
    if not width:
        assert hit is None
        return
    assert hit == (prefix, tuple(ids[prefix : prefix + width]))
    start, guess = hit
    assert list(guess) == audit.span_check(ids, ids[:prefix], width, start, budget)


def test_end_and_control(lookup):
    ids = list(range(128))
    for k in (248044, 248045, 248046, 248319):
        assert lookup(ids[:16] + [k] + ids[16:]).find(ids[:10], 127) is None
        seq = ids[:18] + [k] + ids[18:]
        assert lookup(seq).find(ids[:10], 127) == (10, tuple(ids[10:17]))
        assert lookup(seq).find(seq[:19], 127) is None
    assert lookup(ids).find(ids[:-6], 127) is None
    assert lookup(ids).find(ids[:-7], 127) == (121, tuple(ids[-7:]))


def test_disagreement_and_longest(lookup):
    seq = list(range(41))
    prompt = seq + [7000] + seq[6:24] + [5000, 6000, 7000, 8000, 9000, 10000, 11000]
    index = lookup(prompt)
    assert index.find(seq[10:19], 31) is None
    assert index.find(seq[:19], 31) == (19, tuple(prompt[19:50]))
    assert index.find(seq[10:16], 127) == (52, tuple(seq[16:23]))
    assert lookup(list(range(400, 700))).find(seq[:20], 127) is None


def test_bucket_cap(lookup):
    index = lookup([3] * 1500)
    assert max(len(q) for q in index.buckets.values()) == 8
    assert index.find([3] * 50, 127) == (1493, (3,) * 7)


@pytest.mark.parametrize("wide", [False, True])
def test_random_prefix_replay(lookup, wide, kernel):
    if wide:
        lookup = importlib.import_module(
            kernel.__name__ + ".prompt_lookup"
        ).WidePromptLookup
    rng = random.Random(232)
    checked = 0
    for _ in range(50):
        seq = [rng.randrange(50) for _ in range(192)]
        extra = seq[64:103] + [248045] + seq[:96]
        prompt = seq + extra
        index = lookup(prompt)
        for t in range(6, len(seq), 4):
            prefix = seq[:t]
            limit = rng.randint(1, 177)
            span = index.find(prefix, limit)
            if span:
                start, offer = span
                checked += 1
                assert list(offer) == audit.span_check(
                    prompt, prefix, len(offer), start, limit, wide=wide
                )
    assert checked > 1800


def test_first_mismatch_is_correction():
    original = list(range(100))
    answer = original[:18] + [8080]
    row = {
        "events": [[4, 4, 4, 0], [15, 15, 12, 14]],
        "spans": [[1, 6]],
        "wide_projected": 16,
        "series_blocks": 0,
    }
    audit.events(row, "lookup", original, answer, 100)
    with pytest.raises(ValueError, match="first mismatch"):
        audit.events(row, "lookup", original, original[:19], 100)
    for change in (
        {"spans": [[1, 6], [1, 6]]},
        {"spans": [[1, 25]]},
        {"wide_projected": 0},
        {"events": [[4, 4, 4, 0], [15, 15, 13, 14]]},
        {"series_blocks": 1},
    ):
        with pytest.raises(ValueError):
            audit.events({**row, **change}, "lookup", original, answer, 100)
    with pytest.raises(ValueError):
        audit.events(row, "answer", original, answer, 100)


def test_requires_wide_and_resets(kernel):
    stream = importlib.import_module(kernel.__name__ + ".stream")
    model = SimpleNamespace(
        predictor=object.__new__(stream.Adaptive),
        blocks={n: None for n in (16, 32, 64, 128)},
    )
    model.predictor.depth = 7
    for flag in (True, 1, None):
        with pytest.raises(ValueError):
            stream.Stream.enable_suffix(model, prompt_lookup=flag)
    stream.Stream.enable_suffix(
        model,
        wide=True,
        series=True,
        double=True,
        quad=True,
        octet=True,
        prompt_lookup=True,
        prompt_lookup_127=True,
    )
    assert model._prompt_lookup_127 is True
    assert model._prompt_lookup is True
    stream.Stream.enable_suffix(model, False)
    assert model._prompt_lookup is False
    assert model._prompt_lookup_127 is False
    for flag in (True, 1, None):
        with pytest.raises(ValueError, match="Wide prompt"):
            stream.Stream.enable_suffix(model, False, prompt_lookup_127=flag)


@pytest.mark.parametrize(
    "budget,expected",
    [(6, 0), (7, 7), (14, 7), (30, 15), (62, 31), (126, 63), (127, 127), (160, 127)],
)
def test_four_token_start(kernel, budget, expected):
    cls = importlib.import_module(kernel.__name__ + ".prompt_lookup").WidePromptLookup
    ids = list(range(200))
    assert cls(ids).find(ids[:3], budget) is None
    hit = cls(ids).find(ids[:4], budget)
    if not expected:
        assert hit is None
        return
    assert hit == (4, tuple(ids[4 : 4 + expected]))
    start, guess = hit
    assert list(guess) == audit.span_check(
        ids, ids[:4], expected, start, budget, wide=True
    )
    with pytest.raises(ValueError):
        audit.span_check(ids, ids[:4], expected, start, budget)


def test_wide_disagreement_and_special(kernel):
    cls = importlib.import_module(kernel.__name__ + ".prompt_lookup").WidePromptLookup
    seq = list(range(24))
    ids = seq + [248044] + seq[:12] + list(range(40, 170))
    assert cls(ids).find(seq[:4], 127) == (29, tuple(seq[4:11]))
    assert cls(ids).find(seq[:8], 127) is None
    assert cls(seq + [248044] + list(range(175))).find(seq[:4], 127) == (
        29,
        tuple(seq[4:19]),
    )
    assert cls(seq + [248044] + list(range(100, 275))).find(seq[:4], 127) == (
        4,
        tuple(seq[4:19]),
    )
    assert cls(ids).find(ids[22:26], 30) is None
