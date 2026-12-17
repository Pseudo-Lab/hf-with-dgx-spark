"""Guard the explicit packed preset before any weights are loaded."""

import sys

import pytest

import generate


class Parsed(Exception):
    pass


def parse(monkeypatch, *flags):
    def capture(args):
        raise Parsed(vars(args))

    monkeypatch.setattr(generate, "grouped_conditions", capture)
    monkeypatch.setattr(sys, "argv", ["generate.py", "local", *flags, "Example"])
    with pytest.raises(Parsed) as info:
        generate.main()
    return info.value.args[0]


@pytest.mark.parametrize(
    "flags",
    [
        ("--profile", "channel4"),
        ("--profile", "microscale", "--wide-suffix"),
        ("--profile", "spread4", "--draft-ko-prefix", "32768"),
        ("--profile", "blend4", "--mtp-bits", "8", "4"),
        ("--profile", "ring-mid", "--rust-w3"),
        ("--profile", "ring-fit3", "--rust-cyclic"),
        ("--cached", "private.safetensors", "--engine", "stream"),
    ],
)
def test_expansion(monkeypatch, flags):
    actual = parse(monkeypatch, *flags, "--rust-int8-mtp7")
    explicit = parse(
        monkeypatch,
        *flags,
        "--mtp-wide",
        "--rust-draft",
        "--mtp-bits",
        "8",
        "4",
        "--retain-prefill",
        "--rust-int8",
        "--rust-delta",
        "--rust-ple",
    )
    assert actual == explicit
    assert not (actual["screen_head"] or actual["rust_gate_kv"])


@pytest.mark.parametrize(
    "flags",
    [
        (),
        ("--profile", "lossless-plus"),
        ("--profile", "lossless-plus", "--rust-w3"),
        ("--profile", "ring-mid"),
        ("--profile", "channel4", "--engine", "classic"),
        ("--profile", "channel4", "--batch-size", "2"),
        ("--profile", "channel4", "--screen-bits", "4"),
        ("--profile", "channel4", "--screen-head"),
        ("--profile", "channel4", "--mtp-bits", "4", "4"),
        ("--profile", "channel4", "--rust-mtp7"),
        ("--profile", "channel4", "--dflash", "directory"),
        ("--profile", "channel4", "--cached", "cache"),
    ],
)
def test_no_implicit_quantization_or_conflicting_flags(monkeypatch, flags):
    with pytest.raises(SystemExit) as info:
        parse(monkeypatch, *flags, "--rust-int8-mtp7")
    assert info.value.code == 2
