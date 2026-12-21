"""The code option is opt-in and compatible with a full verifier only."""

import importlib
import sys

import generate
import pytest


class Parsed(Exception):
    pass


def parse(monkeypatch, *flags):
    def stop(args):
        raise Parsed(vars(args))

    monkeypatch.setattr(generate, "grouped_conditions", stop)
    monkeypatch.setattr(sys, "argv", ["generate.py", "local", *flags, "Example"])
    with pytest.raises(Parsed) as exc:
        generate.main()
    return exc.value.args[0]


@pytest.mark.parametrize(
    "flags",
    [
        ("--spark-1024", "bf16"),
        ("--spark-1024", "w3"),
        (
            "--profile",
            "channel4",
            "--rust-int8-mtp7",
            "--capacity",
            "32768",
            "--suffix-127",
        ),
    ],
)
def test_prepared_prompt_policies(monkeypatch, flags):
    plain = parse(monkeypatch, *flags)
    conventional = parse(monkeypatch, *flags, "--prompt-lookup")
    code = parse(monkeypatch, *flags, "--code-lookup")
    assert not plain["code_lookup"] and not plain["prompt_lookup"]
    assert conventional == {**plain, "prompt_lookup": True}
    assert code == {**conventional, "code_lookup": True}
    assert code["suffix_127"] and code["reuse_suffix"] and not code["screen_head"]


@pytest.mark.parametrize(
    "more", [("--prompt-lookup-127",), ("--repeat-edits",), ("--guard-edits",)]
)
def test_policy_conflict(monkeypatch, more, capsys):
    with pytest.raises(SystemExit) as exc:
        parse(
            monkeypatch,
            "--profile",
            "channel4",
            "--capacity",
            "32768",
            "--rust-int8-mtp7",
            "--code-lookup",
            *more,
        )
    assert exc.value.code == 2
    assert "cannot combine" in capsys.readouterr().err


def test_reject_screened_head(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        parse(
            monkeypatch,
            "--profile",
            "lossless-plus",
            "--rust-mtp7",
            "--capacity",
            "32768",
            "--code-lookup",
        )
    assert exc.value.code == 2
    assert "full target vocabulary" in capsys.readouterr().err


def test_code_policy_reset(kernel):
    stream = importlib.import_module(kernel.__name__ + ".stream")
    runner = stream.Stream.__new__(stream.Stream)
    runner.predictor = kernel.draft.Adaptive.__new__(kernel.draft.Adaptive)
    runner.predictor.depth = 7
    runner.blocks = {width: None for width in (8, 16, 32, 64, 128)}
    runner.head = None
    opts = {"wide": True, "series": True, "double": True, "quad": True, "octet": True}
    with pytest.raises(ValueError):
        runner.enable_suffix(**opts, code_lookup=True)
    with pytest.raises(ValueError):
        runner.enable_suffix(**opts, prompt_lookup=True, code_lookup=1)
    with pytest.raises(ValueError):
        runner.enable_suffix(
            **opts, prompt_lookup=True, code_lookup=True, prompt_lookup_127=True
        )
    runner.enable_suffix(**opts, prompt_lookup=True, code_lookup=True)
    assert runner._code_lookup
    runner.enable_suffix(**opts)
    assert not runner._code_lookup and not runner._prompt_lookup
    runner.head = object()
    with pytest.raises(ValueError, match="full target"):
        runner.enable_suffix(**opts, prompt_lookup=True, code_lookup=True)
