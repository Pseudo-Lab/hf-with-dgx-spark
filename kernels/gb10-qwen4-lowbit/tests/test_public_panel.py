"""Cross-run pooling, public input identity and text-only evidence."""

import copy

import pytest

import public_panel as panel


def workload(amount, milliseconds):
    return [
        {
            "tag": f"c1r{r}n{i}",
            "output_tokens": amount,
            "total_ms": milliseconds,
        }
        for r in (1, 2)
        for i in range(12)
    ]


def test_pairs_are_per_question_and_weighted_by_elapsed_time():
    # Two equal-output repeats differ by 3x in elapsed time.
    baseline = workload(500, 10000)
    a = workload(250, 2500) + workload(250, 7500)
    same = panel.contrasts(a, baseline)
    assert same["primary_faster_prompts"] == 0
    assert same["primary_over_row"] == same["median_prompt_ratio"] == 1.0
    # The full effect is concentrated in one of the 12 questions.
    a[0]["total_ms"] = 1000
    changes = panel.contrasts(a, baseline)
    assert changes["primary_faster_prompts"] == 1
    assert changes["median_prompt_ratio"] == changes["omit_one_min"] == 1.0
    assert changes["omit_one_max"] > changes["primary_over_row"] > 1.0


def test_missing_or_mislabelled_queries():
    sample = workload(512, 10_000)
    for part in ([], sample[:-1], list(reversed(sample)), sample[:12] * 2):
        with pytest.raises(ValueError):
            panel.prompts(part)


@pytest.fixture
def original():
    return panel.ev.read(panel.ROOT / "public-isolated.json")["public"]


def test_repeated_outputs(original):
    a = copy.deepcopy(original)
    a["samples"][2]["output_sha256"] = "0" * 64
    _, measures = panel.scores(original, [a, original])
    assert measures["matching_ids"] == 47
    assert measures["requests"] == 48
    assert measures["output_tokens"] == 48 * 512
    assert measures["end_to_end"] == pytest.approx(panel.rate(original["samples"]))


def test_text_only_is_never_token_evidence(original):
    a = copy.deepcopy(original)
    for row in a["samples"]:
        row["pieces_sha256"] = row.pop("output_sha256")
    assert panel.scores(original, [a], pieces=True)[1]["matching_ids"] is None
    a["samples"][0]["output_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="Partial ID"):
        panel.scores(original, [a], pieces=True)


@pytest.mark.parametrize("key", ("ids_sha256", "input_sha256", "kind", "prompt_tokens"))
def test_changed_inputs(original, key):
    a = copy.deepcopy(original)
    a["samples"][3][key] = None
    with pytest.raises(ValueError, match="inputs changed"):
        panel.scores(original, [a])


def test_source_digest():
    a = {"public": [1, 2, 3]}
    a["verified"] = panel.ev.fingerprint(a)
    panel.fingerprint(a)
    a["public"][0] = 4
    with pytest.raises(ValueError, match="Measurement changed"):
        panel.fingerprint(a)


def test_decode_and_total_time_can_disagree(monkeypatch):
    import csv
    import io

    monkeypatch.setattr(panel, "STUDIES", ("search",))
    a = [dict(x, decode_tok_s=25.0) for x in workload(201, 10_000)]
    b = [dict(x, decode_tok_s=50.0) for x in workload(201, 12_500)]
    results = list(
        csv.DictReader(io.StringIO(panel.paired_table({"search/A": a, "search/B": b})))
    )
    assert [z["metric"] for z in results] == ["decode", "end_to_end"]
    assert [float(z["variant_over_control"]) for z in results] == [2.0, 0.8]
    assert [int(z["faster_prompts"]) for z in results] == [12, 0]


def test_primary_effect_chart():
    from xml.etree import ElementTree as et

    chart = panel.public_control_chart
    data = {"search/A": {"decode": 1.0}, "search/B": {"decode": 0.97}}
    effects = (
        "control,variant,metric,variant_over_control,faster_prompts,omit_one_min,omit_one_max\n"
        "search/A,search/B,decode,0.97,2,0.955,1.002\n"
    )
    raw = chart.render(data, effects, {"search"})
    assert len(et.fromstring(raw).findall(".//{*}circle")) == 1
    assert "-3.00%" in raw and "2/12" in raw
    with pytest.raises(ValueError):
        chart.render(data, effects, {"search", "experts"})


def test_remove_development_prompts_including_both_tags_and_all_repeats():
    assert panel.DRAFT_DEVELOPMENT == {0, 5, 8, 10}
    baseline = workload(100, 1_000)
    changed = workload(100, 1_000) + workload(100, 1_000)
    for i, row in enumerate(changed):
        if i % 12 in (0, 5, 8, 10):
            row["total_ms"] = 200
    assert panel.rate(changed) > panel.rate(baseline)
    assert panel.other_eight(baseline, changed, panel.rate) == (100, 100, 1, 0)
    for i, row in enumerate(changed):
        if i % 12 == 7:
            row["total_ms"] = 3_000
    # The eight-prompt rate must use the sum of elapsed times.
    assert panel.other_eight(changed, baseline, panel.rate) == (80, 100, 1.25, 1)


@pytest.mark.parametrize("field", ["output_sha256", "matched", "tag", "ids_sha256"])
def test_nominal_repeats_include_all_non_clock_data(field):
    run = panel.ev.read(panel.ROOT / "wide/experts.json")["runs"][1]
    check = panel.repeat_inputs(run)
    row = run["public"]["samples"][1]
    row["total_ms"] *= 1.08
    row["ttft_ms"] *= 1.02
    row["decode_tok_s"] *= 0.9
    assert panel.repeat_inputs(run) == check
    row[field] = None
    assert panel.repeat_inputs(run) != check


def test_nominal_repeats_check_prefill_and_projection():
    run = panel.ev.read(panel.ROOT / "wide/experts.json")["runs"][1]
    check = panel.repeat_inputs(run)
    for opt in [{"prefill_bytes": 0}, {"screen_bits": 4}, {"qkv": {"bits": 11}}]:
        assert panel.repeat_inputs({**run, **opt}) != check
    with pytest.raises(ValueError, match="Malformed gate"):
        panel.repeat_inputs(dict(run, gate_kv={"tables": 50}))


def test_gate_and_attention_repeats_use_the_original_switches():
    run = panel.ev.read(panel.ROOT / "gate-kv/experts.json")["runs"][2]
    check = panel.repeat_inputs(run)
    # Copies differ despite sharing the same base model and index.
    assert (
        panel.repeat_inputs(dict(run, gate_kv={"tables": 0, "bytes": 0, "side": 0}))
        != check
    )
    a = dict(run["gate_kv"])
    a["bytes"] += 64
    a["side"] += 64
    assert panel.repeat_inputs(dict(run, gate_kv=a)) != check
    native = {
        k: {"bits": 12, "matrices": n, "side": 0, "bytes": n * m * d * 49 // 32}
        for k, (n, m, d) in panel.expert_check.EXTRA_SHAPES.items()
    }
    assert panel.repeat_inputs(dict(run, extra=native)) == check
    with pytest.raises(ValueError, match="Incomplete attention"):
        panel.repeat_inputs(dict(run, extra={}))
    native["in_proj_z"]["bits"] = 11
    with pytest.raises(ValueError, match="Wrong in_proj_z"):
        panel.repeat_inputs(dict(run, extra=native))


def test_attention_primary_includes_gate_kv_copies():
    effects = (
        "control,variant,metric,variant_over_control,faster_prompts,omit_one_min,omit_one_max\n"
        "attn-proj/A,attn-proj/D,decode,0.97,2,0.955,1.002\n"
        "attn-proj/B,attn-proj/C,decode,1.01,9,1.003,1.014\n"
    )
    chart = panel.public_control_chart
    (row,) = chart.records(effects, {"attn-proj"})
    assert row[0] == ("attn-proj/B", "attn-proj/C")
    assert row[3][0] == pytest.approx(1.0)
    assert len(panel.REPEATS) >= 5
    assert ("gate-kv/C", "attn-proj/B") in panel.REPEATS
