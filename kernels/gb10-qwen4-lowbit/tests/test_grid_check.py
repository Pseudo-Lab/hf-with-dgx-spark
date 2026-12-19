"""No GPU, checkpoints or generated source execution needed."""

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evidence as ev
import grid_check as check
import grid_fixture
import input_grid


def lines():
    return [
        json.dumps(
            {
                "id": f"RUN-{i:04d}",
                "model": "synthetic-model-" + ("a" if i % 2 else "b"),
                "prompt_tokens": 50 + 3 * i,
                "completion_tokens": 2 * i,
                "decode_tok_s": i / 100,
                "mtp_acceptance": i / 1000,
                "status": "warn" if i % 5 == 0 else "ok",
                "tags": ["synthetic", "fixture"],
            }
        )
        for i in range(1, 161)
    ]


def test_progression():
    values = lines()
    d = grid_fixture.fixture("\n".join(values) + "\n")
    assert d["complete"] and d["prefix"] == 160
    assert d["status_blocks"] == 32
    assert grid_fixture.valid(d)
    for key, val in [
        ("id", "RUN-0160"),
        ("model", "synthetic-model-a"),
        ("decode_tok_s", 5.5),
        ("status", "warn"),
        ("tags", ["fixture"]),
        ("prompt_tokens", False),
        ("mtp_acceptance", float("inf")),
    ]:
        x = json.loads(values[1])
        x[key] = val
        changed = grid_fixture.fixture(
            "\n".join([values[0], json.dumps(x), *values[2:]])
        )
        assert not changed["complete"]
        assert grid_fixture.valid(changed)


def test_partial_and_malformed():
    values = lines()
    for line in (
        "# note",
        values[77][:50],
        '{"a":1,"a":1}',
        "NaN",
        "[]",
        "1e1000000000",
    ):
        s = grid_fixture.fixture("\n".join([*values[:77], line]))
        assert s["lines"] == 78 and s["prefix"] == 77 and not s["complete"]
        assert grid_fixture.valid(s)
        assert not grid_fixture.valid(dict(s, complete=True))
        assert not grid_fixture.valid(dict(s, prefix=78))
    assert grid_fixture.valid(grid_fixture.fixture(""))


def fake(monkeypatch):
    control = {
        k: 0
        for k in (
            "model",
            "seed",
            "sm",
            "driver",
            "cuda",
            "torch",
            "torch_git",
            "transformers",
            "nvidia-cublas",
            "kernels",
            "triton",
            "python",
            "pyarrow",
        )
    }
    control.update(
        profile="reference", revision=ev.REVISION, gpu="NVIDIA GB10", traces={}
    )
    prompts = [
        {
            "name": str(i),
            "category": "SATURATION" if i == 16 else "CODE",
            "max_tokens": 8,
        }
        for i in range(17)
    ]
    monkeypatch.setattr(input_grid, "EXPECTED", ev.fingerprint(prompts))
    cohort = [
        {
            "name": str(i),
            "capacity": 4096,
            "repeat": 0,
            "output_tokens": 8,
            "output_sha256": "d" * 64,
            "stop": "length",
            "first_ns": 2,
            "decode_ns": 7,
            "total_ns": 11,
            "matched": [0],
            "single_steps": 7,
        }
        for i in range(17)
    ]
    cohort[-1].update(fixture=grid_fixture.fixture(""), capacity=16384)
    d = dict(
        control,
        method="reference",
        thinking=False,
        sources=dict.fromkeys(check.SOURCES, "e" * 64),
        traces_sha256=ev.fingerprint({}),
        prompts=prompts,
        input_sha256=input_grid.EXPECTED,
        draft=None,
        measured_at="1" * 40,
        peak_bytes=512,
        runs=[cohort],
    )
    d["verified"] = check.fingerprint(d)
    return control, d


def test_independent_checks(monkeypatch):
    control, d = fake(monkeypatch)
    check.inspect_grid(d, d, control)
    stats = list(check.summary(d))
    assert [x["per_run"] for x in stats] == [14, 2, 1]
    assert all(r["weighted_tok_s"] == 1e9 for r in stats)
    for key, value in [
        ("repeat", 2),
        ("capacity", 8192),
        ("output_tokens", 7),
        ("stop", "no"),
        ("total_ns", 8),
        ("single_steps", 5),
        ("fixture", {}),
    ]:
        copied = copy.deepcopy(d)
        copied["runs"][0][-1][key] = value
        copied["verified"] = check.fingerprint(copied)
        with pytest.raises(ValueError):
            check.inspect_grid(copied, copied, control)


def test_binary_record(monkeypatch):
    control, original = fake(monkeypatch)
    kernel = {"dirty": False, "commit": "1" * 40}
    build = {
        key: {"kernel": kernel, "kernel-builder": kernel}
        for key in (ev.HERE.name, check.summarize.ATTN.name, check.summarize.RMS.name)
    }
    trial = copy.deepcopy(original)
    trial.update(
        method="resident-rust-mtauto",
        profile="lossless-plus",
        reference_sha256=original["verified"],
        build=build,
        binary_build={"kernel": kernel, "kernel-builder": kernel},
        binary={
            "bytes": 1788765696,
            "index": check.greedy.INDEX_BYTES,
            "retained": check.greedy.RESIDENT,
        },
        runs=[
            [
                dict(
                    x,
                    repeat=i,
                    matched=[0, 2, 1, 0, 0, 0],
                    checked=[[1, 1, 2], [2, 2, 1]],
                    drafted=[[1, 2, 2], [2, 2, 1]],
                    single_steps=0,
                )
                for x in trial["runs"][0]
            ]
            for i in range(3)
        ],
    )
    previous = dict(control, profile="lossless-plus")
    trial["verified"] = check.fingerprint(trial)
    check.inspect_grid(trial, original, previous)
    for change in ("confidence", "index", "bytes", "retained", "build", "scope"):
        bad = copy.deepcopy(trial)
        if change == "confidence":
            bad["runs"][0][0]["drafted"][0][1] = 4
        elif change == "build":
            bad["binary_build"]["kernel"] = {"dirty": True, "commit": "b" * 40}
        elif change == "scope":
            bad["method"] = "screen-rust-mtauto"
        else:
            bad["binary"][change] -= 1
        bad["verified"] = check.fingerprint(bad)
        with pytest.raises(ValueError):
            check.inspect_grid(bad, original, previous)


def test_paired_peer():
    import peer_check

    method = "resident-rust-mtauto"
    assert peer_check.control("channel-4", "rust-mtauto") == "channel-4-plain"
    assert peer_check.control("lossless-plus", method) == "reference"
    with pytest.raises(ValueError):
        peer_check.key("channel-4", method)


def test_weight_and_output_guards(monkeypatch):
    control, d = fake(monkeypatch)
    kernel = {"dirty": False, "commit": "1" * 40}
    build = {
        key: {"kernel": kernel, "kernel-builder": kernel}
        for key in (ev.HERE.name, check.summarize.ATTN.name, check.summarize.RMS.name)
    }
    three = copy.deepcopy(d)
    three.update(
        method="screen-plain",
        profile="lossless-plus",
        reference_sha256=d["verified"],
        build=build,
        runs=[[dict(x, repeat=i) for x in d["runs"][0]] for i in range(3)],
    )
    previous = dict(control, profile="lossless-plus")
    three["verified"] = check.fingerprint(three)
    check.inspect_grid(three, d, previous)
    three["runs"][2][0]["output_sha256"] = "c" * 64
    three["verified"] = check.fingerprint(three)
    with pytest.raises(ValueError, match="Different tokens"):
        check.inspect_grid(three, d, previous)


def test_lowbit_is_bound_to_its_own_weights(monkeypatch):
    control, original = fake(monkeypatch)
    version = {"dirty": False, "commit": "1" * 40}
    build = {
        p.name: {"kernel": version, "kernel-builder": version}
        for p in (ev.HERE, check.summarize.ATTN, check.summarize.RMS)
    }
    plain = copy.deepcopy(original)
    plain.update(
        method="plain",
        profile="compact-fast",
        build=build,
        reference_sha256=original["verified"],
        runs=[
            [dict(x, repeat=i, output_sha256="f" * 64) for x in original["runs"][0]]
            for i in range(3)
        ],
    )
    previous = dict(control, profile="compact-fast")
    plain["verified"] = check.fingerprint(plain)
    check.inspect_grid(plain, original, previous, plain=plain)
    assert all(
        row["same_as_bf16_per_run"] == 0 for row in check.summary(plain, original)
    )
    with pytest.raises(ValueError, match="Weight set"):
        check.inspect_grid(plain, original, previous)
    alt = copy.deepcopy(plain)
    alt["runs"][-1][0]["output_sha256"] = "a" * 64
    alt["verified"] = check.fingerprint(alt)
    with pytest.raises(ValueError, match="Different tokens"):
        check.inspect_grid(alt, original, previous, plain=alt)
    alt.update(method="mtp2", plain_sha256="b" * 64)
    alt["verified"] = check.fingerprint(alt)
    with pytest.raises(ValueError, match="Mismatched compressed"):
        check.inspect_grid(alt, original, previous, plain=plain)
    alt["plain_sha256"] = plain["verified"]
    alt["profile"] = "channel-3"
    alt["verified"] = check.fingerprint(alt)
    with pytest.raises(ValueError, match="Mismatched compressed"):
        check.inspect_grid(alt, original, previous, plain=plain)
