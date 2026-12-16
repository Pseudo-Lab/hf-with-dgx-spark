"""Synthetic crossover built from a published trace, including negative controls."""

import copy
import csv
import io

import pytest

import evidence as ev
import h16_check as h


def fixture():
    control = ev.read(ev.OUT / "hybrid.json")
    control["storage"] = h.budgets.parity_storage(3, 0, 120)
    control["model_bytes"] = control["storage"]["model_bytes"] + 280
    natural = ev.read(ev.OUT / "hybrid-answers.json")
    rows = []
    for first, answer in zip(
        control["quality"]["kmmlu"], natural["answers"], strict=True
    ):
        rows.append(
            {
                **{
                    k: first[k]
                    for k in ("subject", "row", "ids_sha256", "logits_sha256")
                },
                "tokens": len(answer["output"]),
                "output_sha256": ev.fingerprint(answer["output"]),
            }
        )
    runs = []
    for i, key in enumerate(h.ORDER):
        row = {
            "method": key,
            "index": i,
            "traces_sha256": ev.fingerprint(control["traces"]),
            "calls": [] if key == "A" else ["ph_up", "ph_down"] * 40,
            "draft_bytes": 4096 if key == "D" else 0,
            "storage": h.layout(control, key != "A"),
            "load_s": 0.2,
            "prepare_s": 0.1,
            "capture_s": 0.5,
            "timing": copy.deepcopy(control["timing"]),
        }
        if key == "D":
            row["draft_s"] = 0.12
        if i == h.ORDER.index(key):
            row.update(
                answers=copy.deepcopy(rows),
                quality_sha256=ev.fingerprint(control["quality"]),
            )
            if key == "B":
                row.update(before=["a" * 64] * 80, after=["a" * 64] * 80)
        for name, case in row["timing"]["cases"].items():
            for sample in case["samples"]:
                n = sample["output_tokens"]
                ref = control["traces"][name]
                cache = copy.deepcopy(ref["cache"])
                size = case["prompt_tokens"] + n - 1
                for kind in ("keys", "values"):
                    cache[kind]["elements"] = 5120 * size
                cache["groups"]["elements"] = 1280 * ((size + 3) // 4)
                sample.update(output=ev.fingerprint(ref["output"][:n]), state=cache)
                if key == "D":
                    sample.update(
                        checked=[[1, 0, n - 1]],
                        drafted=[[1, 1, n - 1]],
                        matched=[n - 1] + [0] * 7,
                        single_steps=0,
                    )
        runs.append(row)
    return runs, control, natural


def test_partial_expert_capture():
    runs, control, natural = fixture()
    mask = [0, 1, 2, 3] * 8 + [1] * 4 + [0] * 4
    control["profile"] = h.JOINT
    control["options"]["h16_mask"] = mask
    control["storage"] = h.budgets.parity_storage(3, 0, sum(mask))
    control["model_bytes"] = control["storage"]["model_bytes"] + 280
    seq = h.dispatch(control)
    assert seq[:8] == [
        "tc_up",
        "tc_down",
        "tc_up",
        "ph_down",
        "ph_up",
        "tc_down",
        "ph_up",
        "ph_down",
    ]
    for row in runs:
        coded = row["method"] != "A"
        row["storage"] = h.layout(control, coded)
        row["calls"] = seq * (8 if row["method"] == "D" else 1) if coded else []
    h.partial(runs, control, natural)
    incomplete = copy.deepcopy(runs)
    incomplete[3]["calls"] = incomplete[3]["calls"][:-80]
    with pytest.raises(ValueError, match="capture count"):
        h.partial(incomplete, control, natural)
    for field in ("up", "down"):
        bad = copy.deepcopy(runs)
        j = 2 if field == "up" else 1
        bad[1]["calls"][j] = "ph_" + field
        with pytest.raises(ValueError, match="capture"):
            h.partial(bad, control, natural)
    control["options"]["h16_mask"][0] = True
    with pytest.raises(ValueError):
        h.partial(runs, control, natural)


def test_crossover():
    runs, control, natural = fixture()
    h.partial(runs, control, natural)
    output = list(csv.DictReader(io.StringIO(h.summary(runs))))
    assert (
        len(output) == 16 and [r["method"] for r in output] == ["A", "B", "C", "D"] * 4
    )
    assert all(
        int(r["samples"]) == 6
        and float(r["versus_previous"]) == float(r["versus_a"]) == 1
        for r in output
    )
    assert all(
        float(r["first_order_median"]) == float(r["reverse_order_median"])
        for r in output
    )
    assert runs[0]["storage"]["experts"] == 15_655_567_360
    for path, value in (
        ((1, "calls", 7), "ph_up"),
        ((1, "after", 79), "b" * 64),
        ((2, "storage", "fragments"), 79),
        ((3, "draft_bytes"), 4097),
        ((2, "answers", 3, "logits_sha256"), "e" * 64),
        ((3, "quality_sha256"), "a" * 64),
        ((6, "method"), "A"),
        ((4, "timing", "cases", "short", "samples", 0, "drafted", 0, 2), 2),
        (
            (7, "timing", "cases", "code", "samples", 5, "state", "tail", "sha256"),
            "f" * 64,
        ),
        ((7, "timing", "cases", "short", "samples", 0, "output"), "f" * 64),
    ):
        bad = copy.deepcopy(runs)
        dst = bad
        for entry in path[:-1]:
            dst = dst[entry]
        dst[path[-1]] = value
        with pytest.raises(ValueError):
            h.partial(bad, control, natural)


def test_precomputed_table_crossover():
    import h16_table_check as t

    prior, control, natural = fixture()
    h.partial(prior, control, natural)
    study = {"runs": prior}
    runs = []
    # Build the two arms without reading t.methods for either switch.
    for i, key in enumerate(h.ORDER):
        table = key in "BC"
        drafting = key in "CD"
        row = copy.deepcopy(prior[3 if drafting else 2])
        row.update(
            method=key,
            index=i,
            calls=(["pw_up", "pw_down"] if table else ["ph_up", "ph_down"]) * 40,
            table_bytes=65536 if table else 0,
            packed_layers=4 if drafting else 0,
            draft_bytes=t.expert_check.draft_bytes([8, 4]) if drafting else 0,
        )
        if i < 2:
            row["weights"] = prior[1]["before"].copy()
        if i != 2:
            del row["answers"], row["quality_sha256"]
        runs.append(row)
    for n in range(1, 9):
        t.partial(runs[:n], control, study)
    for path, value in (
        ((0, "calls", 6), "pw_up"),
        ((5, "calls", 7), "ph_down"),
        ((0, "table_bytes"), 65536),
        ((2, "table_bytes"), 65535),
        ((1, "draft_bytes"), 4096),
        ((6, "packed_layers"), 4),
        ((2, "draft_bytes"), 4096),
        ((2, "packed_layers"), 0),
        ((1, "weights", 79), "c" * 64),
        ((0, "weights"), []),
        ((0, "storage", "fragments"), 0),
        ((2, "answers", 3, "logits_sha256"), "d" * 64),
        ((2, "quality_sha256"), "f" * 64),
        ((1, "timing", "cases", "short", "samples", 0, "output"), "e" * 64),
        (
            (4, "timing", "cases", "code", "samples", 0, "state", "tail", "sha256"),
            "c" * 64,
        ),
        ((5, "timing", "cases", "short", "samples", 3, "drafted", 0, 2), 6),
        ((3, "capture_s"), 0.0),
    ):
        bad = copy.deepcopy(runs)
        dest = bad
        for k in path[:-1]:
            dest = dest[k]
        dest[path[-1]] = value
        with pytest.raises(ValueError):
            t.partial(bad, control, study)
    with pytest.raises(ValueError):
        t.methods("E")


def test_shared_crossover_dispatch():
    import h16_answers_check as a
    import h16_table_check as t

    for method in "ABCD":
        shared = method in "BC"
        draft = method in "CD"
        calls = (["ps_up", "ps_down"] if shared else ["ph_up", "ph_down"]) * (
            320 if draft else 40
        )
        row = {
            "method": method,
            "calls": calls,
            "table_bytes": 0,
            "packed_layers": 4 if draft else 0,
            "draft_bytes": t.expert_check.draft_bytes(t.expert_check.PACK)
            if draft
            else 0,
            "load_s": 1.1,
            "prepare_s": 1.2,
            "capture_s": 1.3,
            "draft_s": 1.4,
        }
        t.setup(row, shared=True)
        for bad in (
            {"calls": calls[:-2]},
            {"calls": calls + calls[:80]},
            {"calls": ["pw_up", "pw_down"] * (len(calls) // 2)},
            {"table_bytes": 65536},
        ):
            with pytest.raises(ValueError):
                t.setup({**row, **bad}, shared=True)
        if method == "C":
            scores = {
                **row,
                "profile": "parity-h16",
                "method": "S",
                "shared_matrices": 80,
            }
            a.projections(scores, shared=True)
            for bad in (
                {"calls": calls[:-80]},
                {"method": "D"},
                {"profile": "ring-mid"},
                {"shared_matrices": 79},
            ):
                with pytest.raises(ValueError):
                    a.projections({**scores, **bad}, shared=True)
