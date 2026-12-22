from pathlib import Path

import pytest
import torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextRMSNormGated


@pytest.fixture
def evaluation(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import evaluate

    return evaluate


def test_strict_json(evaluation):
    check = evaluation.q.exact_array
    assert check(" [1, 2] ", [1, 2])
    for invalid in ("[true, 2]", "[1.0, 2]", "[2, 1]", "answer: [1, 2]", "null"):
        assert not check(invalid, [1, 2])


def test_invalid_token_and_balanced_changes(evaluation):
    q = evaluation.q
    valid = q.grade_choices([1, 3, 2, 0], 11, [10, 11, 12, 13], "B")
    invalid = q.grade_choices([1, 3, 2, 0], 99, [10, 11, 12, 13], "B")
    assert invalid["choice_correct"] and not invalid["correct"]
    rows = [
        {"baseline": valid, "triton": invalid},
        {"baseline": invalid, "triton": valid},
    ]
    assert evaluation.paired(rows) == {
        "n": 2,
        "baseline": 1,
        "triton": 1,
        "lost": 1,
        "gained": 1,
    }


def test_trace_counts_expert_sets(evaluation):
    import diagnose

    router = diagnose.RouterTrace()
    logits = torch.zeros(2, 5)
    weights = torch.ones(2, 2)
    base = (logits, weights, torch.tensor([[1, 2], [3, 4]]))
    alt = (logits, weights, torch.tensor([[2, 1], [3, 2]]))
    for mode, data in [("baseline", base), ("triton", alt), ("fixed_routers", alt)]:
        router.steps = diagnose.Counter()
        result = router.compare(mode, 0, None, (), data)
    assert router.changed["prefill"] == 1
    assert torch.equal(result[2], base[2])


@torch.inference_mode()
def test_decomposition_on_both_tile_sizes(evaluation):
    import diagnose

    torch.manual_seed(42)
    norm = Qwen4MoeTextRMSNormGated(128, activation="sigmoid").cuda().bfloat16()
    stats = diagnose.LocalErrors()
    for rows in (32, 257):
        x = torch.randn(rows, 128, device="cuda", dtype=torch.bfloat16)
        gate = torch.randn_like(x)
        stats.observe(0, norm, (x, gate), norm(x, gate))
    assert stats.counts["rows"] == 289
    assert stats.counts["calls"] == 2


def test_exact_paired_test(evaluation):
    assert evaluation.exact_mcnemar({"lost": 0, "gained": 0}) == 1
    assert evaluation.exact_mcnemar({"lost": 5, "gained": 3}) == 0.7265625
