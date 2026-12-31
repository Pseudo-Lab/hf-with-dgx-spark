"""Admission, ordering and timing invariants for independent, equal-work decode."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import batch_check as check


def module(kernel):
    import importlib

    return importlib.import_module(kernel.__name__ + ".batch")


@pytest.mark.parametrize("width", range(2, 17))
def test_split_request_order(kernel, width):
    modules = module(kernel)
    spans = modules._parts(width)
    indices = torch.arange(width)
    slabs = indices.chunk(len(spans))
    assert len(slabs) == len(spans) == (1 if width <= 8 else 2)
    for slab, span in zip(slabs, spans, strict=True):
        assert 2 <= len(slab) <= 8
        assert torch.equal(slab, indices[span])
    assert torch.equal(torch.cat(slabs), indices)


def test_width_and_input_contract(kernel):
    batch = module(kernel)
    for n in (1, True, 2.0, 0, -1, 129, 199):
        with pytest.raises(ValueError):
            batch.Batch(None, n)
    x = torch.tensor([[0, 248319]])
    y = torch.tensor([[4, 3, 5]])
    dev = x.device
    batch._check_prompts([x, y], 2, 2, dev, 4)
    for bad in (
        x.int(),
        x.bool(),
        x[0],
        x[None],
        x[:, :0],
        x.repeat(2, 1),
        torch.tensor([[-1]]),
        torch.tensor([[248320]]),
        torch.arange(4).view(1, 4)[:, ::2],
        torch._neg_view(x),
        [2],
    ):
        with pytest.raises(ValueError):
            batch._check_prompts([bad, y], 2, 2, dev, 4)
    for count in (0, 3, True, -1, 2.0):
        with pytest.raises(ValueError):
            batch._check_prompts([x, y], 2, count, dev, 4)
    with pytest.raises(ValueError):
        batch._check_prompts([x], 2, 1, dev, 4)
    with pytest.raises(ValueError):
        batch._check_prompts([x, y], 2, 1, torch.device("cuda:0"), 4)


def test_state_views_are_pairwise_disjoint(kernel):
    batch = module(kernel)

    def slot(k):
        layer = SimpleNamespace(
            conv_states=[torch.full((1, 4, 5), k), torch.tensor([k])],
            recurrent_states=[torch.full((1, 3, 3), 3 * k)],
            cumulative_length_linear=torch.tensor([k + 3]),
        )
        return SimpleNamespace(private=SimpleNamespace(layers=[layer]))

    slots = [slot(k) for k in range(8)]
    hist, state, length = batch._states(slots, 0)
    for j, s in enumerate(slots):
        layer = s.private.layers[0]
        layer.conv_states[0].add_(11)
        layer.recurrent_states[0].add_(13)
        layer.cumulative_length_linear.add_(9)
        assert layer.cumulative_length_linear.shape == (1,)
        assert layer.conv_states[1].item() == j
    for k in range(8):
        assert (hist[k] == k + 11).all()
        assert (state[k] == 3 * k + 13).all()
        assert length[k] == 12 + k


def times(w):
    fixed = [{"output_sha256": f"{i:064x}"} for i in range(check.N)]
    series = []
    for i in range(check.REPS):
        rows = []
        for indices in check.groups(i, w):
            rows.append(
                {
                    "requests": indices,
                    "count": check.COUNT,
                    "output_sha256": [fixed[j]["output_sha256"] for j in indices],
                    "ttft_ms": 100,
                    "decode_ms": (check.COUNT - 1) * 10,
                    "total_ms": 1000,
                }
            )
        series.append(rows)
    return series, fixed


@pytest.mark.parametrize("w", check.WIDTHS)
def test_same_requests_and_denominators(w):
    observations, traces = times(w)
    for rep in observations:
        assert sorted(j for r in rep for j in r["requests"]) == list(range(check.N))
    metrics = check.validate_trials(observations, traces, w)
    assert metrics["wall_tok_s"] == w * check.COUNT
    assert metrics["decode_tok_s"] == w * 100
    assert metrics["slot_tok_s"] == 100
    assert metrics["wall_seconds"] == check.N / w
    assert metrics["prefill_to_first_ms"] == 100
    assert metrics["last_ms"] == 1000


@pytest.mark.parametrize(
    "edit",
    (
        {"requests": [1, 0]},
        {"requests": [False, True]},
        {"output_sha256": ["a", "b"]},
        {"count": 63},
        {"count": 64.0},
        {"ttft_ms": float("nan")},
        {"total_ms": 729},
        {"decode_ms": 0},
        {"total_ms": float("inf")},
        {"ttft_ms": True},
    ),
)
def test_bad_measurements_are_rejected(edit):
    observations, traces = times(2)
    observations[0][0].update(edit)
    with pytest.raises(ValueError):
        check.validate_trials(observations, traces, 2)


def test_incomplete_observations():
    observations, traces = times(3)
    with pytest.raises(ValueError):
        check.validate_trials(observations[1:], traces, 3)
    observations[1].pop()
    with pytest.raises(ValueError):
        check.validate_trials(observations, traces, 3)
    for i in (-1, 3):
        with pytest.raises(ValueError):
            check.order(i)
    for width in (9, 5, 0, 2.0, True):
        with pytest.raises(ValueError):
            check.groups(1, width)


@pytest.mark.parametrize("width", range(2, 129))
def test_preserve_all_slots_across_stripes(kernel, width):
    batch = module(kernel)
    parts, stripes = batch._layout(width)
    expected = torch.arange(width)
    values = [expected[span] for span in parts]
    assert torch.equal(torch.cat(values), expected)
    assert len(stripes) == (width + 15) // 16
    assert all(2 <= len(x) <= 8 for x in values)
    sizes = []
    rebuilt = []
    for stripe in stripes:
        group = values[stripe]
        slab = torch.cat(group)
        assert 2 <= len(slab) <= 16
        sizes.append(len(slab))
        for x, y in zip(group, slab.chunk(len(group)), strict=True):
            assert torch.equal(x, y)
            rebuilt.append(y)
    assert max(sizes) - min(sizes) <= 1
    assert torch.equal(torch.cat(rebuilt), expected)
    if width <= 16:
        assert parts == batch._parts(width)


def test_wide_requires_rust_and_short_cache(kernel):
    batch = module(kernel)
    for cache, front in [(4096, object()), (2048, None)]:
        with pytest.raises(ValueError, match="lossless Rust"):
            batch._wide_ready(SimpleNamespace(capacity=cache, front=front))
    exps = SimpleNamespace(up=None, down=None)
    block = SimpleNamespace(mlp=SimpleNamespace(experts=exps))
    with pytest.raises(ValueError, match="lossless Rust"):
        batch._wide_ready(
            SimpleNamespace(
                capacity=2048, front=object(), text=SimpleNamespace(layers=[block])
            )
        )


def test_packed_lookup_uses_attention_parts(kernel):
    import packed_lookup_check as lookup

    parts, stripes = module(kernel)._layout(lookup.WIDTH)
    sizes = [v.stop - v.start for v in parts]
    assert tuple(sizes) == lookup.PARTS
    assert [sum(sizes[s]) for s in stripes] == [9, 8]
    runs = lookup.orders()
    control = {"prefix": {k: {"case": k} for k in runs[0]}}
    proof = [
        [lookup.ev.fingerprint(control["prefix"][key]) for key in order]
        for order in runs
    ]
    data = {
        "width": lookup.WIDTH,
        "positions": lookup.PREFIX,
        "parts": sizes,
        "proof": proof,
    }
    lookup.check_slots(data, control)
    with pytest.raises(ValueError, match="attention parts"):
        lookup.check_slots({**data, "parts": [9, 8]}, control)
    proof[1][0] = proof[0][0]
    with pytest.raises(ValueError, match="slot state"):
        lookup.check_slots(data, control)
