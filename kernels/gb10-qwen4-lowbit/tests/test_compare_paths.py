"""Guard the serial comparison against invalid times and invalid percentile ordering."""

import pytest

import compare_paths as c


def rows():
    return [
        {
            "path": "reference",
            "task": task,
            "questions": n,
            "tokens": n * 3,
            "correct": n,
            "matching_sequences": n,
            "wall_seconds": n,
            "wall_tok_s": 3,
            "correct_per_minute": 60,
            "ms_p50": 500,
            "ms_p95": 2000,
            "wrong_seconds": 0,
        }
        for task, n in c.TASKS.items()
    ]


def test_observed_time_order():
    data = c.records(rows(), ["reference"])
    assert data["all"]["reference"]["ms_p50"] == 500


@pytest.mark.parametrize(
    "bad",
    [
        {"ms_p50": 0},
        {"ms_p50": 2001},
        {"ms_p95": float("nan")},
        {"ms_p95": 450001},
        {"wrong_seconds": -1},
        {"wrong_seconds": 451},
        {"wrong_seconds": float("inf")},
    ],
)
def test_invalid_completion_time(bad):
    d = rows()
    d[0].update(bad)
    with pytest.raises(ValueError, match="rate"):
        c.records(d, ["reference"])


def test_paired_completion():
    labels = [
        {"ids_sha256": "a", "output_sha256": "x", "eos": True, "length": 2},
        {"ids_sha256": "b", "output_sha256": "y", "eos": False, "length": 2},
    ]

    def sample(a, b):
        return {
            "arm": "test",
            "timed": [
                {**r, "output_tokens": 2, "first_ns": 5, "last_ns": 8, "total_ns": ns}
                for r, ns in zip(labels, (a, b), strict=True)
            ],
        }

    data = {"runs": [sample(1_000_000, 9_000_000), sample(3_000_000, 5_000_000)]}
    result = c.paired_times(data, ["test"], labels, tag="c4-")
    assert result == {"c4-test": (labels, [2.0, 7.0])}
    data["runs"][1]["timed"].reverse()
    with pytest.raises(ValueError):
        c.paired_times(data, ["test"], labels, tag="c4-")
    data["runs"].pop()
    with pytest.raises(ValueError):
        c.paired_times(data, ["test"], labels, tag="c4-")


def test_average_across_both_sweeps():
    source = {
        "large-rust": (None, [50.0, 220.0, 230.0]),
        "c4-rust": (None, [100.0, 100.0, 200.0]),
    }
    group = {"rust": {"pooled": {"all": {"wall_seconds": 1.0}}}}
    c.check_averages(source, group, "large-")
    with pytest.raises(ValueError, match="paired clock"):
        c.check_averages(source, group, "c4-")


def test_confidence_pairing(monkeypatch):
    monkeypatch.setattr(c.answer_time.response, "match", lambda sample, labels: None)
    proof = {
        "runs": [
            {
                "arm": "rust",
                "preflight": {"condition": k},
                "timed": [{"total_ns": n * 1_000_000}],
            }
            for k, n in zip("ACCA", [10, 3, 5, 14], strict=True)
        ]
    }
    assert c.threshold_times(proof, [0], "ACCA") == {
        "cuts-A": ([0], [12.0]),
        "cuts-C": ([0], [4.0]),
    }
    with pytest.raises(ValueError, match="confidence"):
        c.threshold_times(proof, [0], "AACC")


def test_expert_board_keeps_a_new_control():
    labels = ["control"]
    values = {
        "channel4": (labels, [150, 250]),
        "expert4": (["other"], [140, 210]),
        "expert35": (["third"], [165, 235]),
    }
    fields = {
        k: {"pooled": {"all": {"wall_seconds": sum(t) / 500}}}
        for k, (_, t) in values.items()
    }
    assert (
        c.serial_experts(fields, values, labels)["serial-channel4"]
        == values["channel4"]
    )
    with pytest.raises(ValueError, match="Channel4"):
        c.serial_experts(fields, values, ["unrelated"])
    with pytest.raises(ValueError, match="Missing expert"):
        c.serial_experts(fields, dict(list(values.items())[:2]), labels)
    fields["expert35"]["pooled"]["all"]["wall_seconds"] += 0.01
    with pytest.raises(ValueError, match="paired clock"):
        c.serial_experts(fields, values, labels)


def test_weight_only_allocations_keep_the_original_control(monkeypatch, tmp_path):
    import spectral_eval_check as source

    labels = ["Channel4"]
    artifacts = {}
    aliases = {k: k for k in c.SPECTRAL}
    monkeypatch.setattr(source, "control", lambda a: (None, None, None, aliases))
    monkeypatch.setattr(c.answer_time.response, "match", lambda t, r: None)

    def read(a, refs, weights, k):
        log = {
            "results": [k] if k != "channel4" else labels,
            "timed": [{"total_ns": 7_300_000}],
        }
        artifacts[k] = log
        return None, None, log, None, None

    monkeypatch.setattr(source, "source", read)
    ref = labels, [7.3]
    result = c.spectral_series(tmp_path, False, ref)
    assert set(result) == {"spectral4", "variance4"}
    assert result["variance4"] == (["variance4"], [7.3])
    assert set(artifacts) == set(result) | {"channel4"}
    with pytest.raises(ValueError, match="Channel4"):
        c.spectral_series(tmp_path, False, (labels, [7.4]))
    aliases["spectral4"] = "variance4"
    with pytest.raises(ValueError, match="distinct"):
        c.spectral_series(tmp_path, False, ref)
