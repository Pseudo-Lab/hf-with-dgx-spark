from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def bench(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    import benchmark_model

    return benchmark_model


def test_stream_timing(bench, monkeypatch):
    # Start, prompt, three generated tokens, return from generate.
    times_ms = iter([0, 4, 10, 30, 50, 51])
    monkeypatch.setattr(bench, "perf_counter_ns", lambda: next(times_ms) * 1_000_000)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def stream(input_ids, generation_config, streamer):
        assert generation_config.min_new_tokens == generation_config.max_new_tokens == 3
        assert not generation_config.do_sample
        streamer.put(input_ids)
        for i in (1, 2, 3):
            streamer.put(torch.tensor([i]))
        streamer.end()
        return torch.tensor([[7, 8, 1, 2, 3]])

    model = SimpleNamespace(generate=stream, generation_config=bench.GenerationConfig())
    ids, sample = bench.generate(model, {"input_ids": torch.tensor([[7, 8]])}, 3)
    assert ids == [1, 2, 3]
    assert sample == {"ttft_ms": 10, "decode_tok_s": 50, "total_ms": 51}


def test_pairing_and_output_mismatch(bench):
    def sample(ms, output):
        return {"ttft_ms": 10, "decode_tok_s": 50, "total_ms": ms, "output": output}

    report = bench.summarize(
        [
            {"baseline": sample(100, 0), "triton": sample(80, 0)},
            {"triton": sample(220, 1), "baseline": sample(200, 0)},
        ]
    )
    assert report["baseline"]["total_ms"] == report["triton"]["total_ms"] == 150
    assert report["paired_total_reduction_pct"] == pytest.approx(5.0)
    assert report["paired_total_q1_q3_pct"] == pytest.approx([-2.5, 12.5])
    assert report["triton_faster_pairs"] == report["identical_pairs"] == 1


def test_replay_preserves_unforced_predictions(bench):
    predictions = []
    force = bench.ReplayTokens(2, [2, 1], predictions)
    first = force(torch.tensor([[8, 9]]), torch.tensor([[4.0, 3.0, 2.0]]))
    second = force(torch.tensor([[8, 9, 2]]), torch.tensor([[1.0, 2.0, 5.0]]))
    assert predictions == [0, 2]
    assert first.argmax().item() == 2
    assert second.argmax().item() == 1
