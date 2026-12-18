"""Exercise the real CLI before touching model weights, the GPU or the Hub."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import generate


class Parsed(Exception):
    pass


def parse(monkeypatch, *options):
    # Stop after grouping and profile validation, before tokenization.
    def stop(args, packed):
        raise Parsed(args)

    monkeypatch.setattr(generate.prefix_session, "validate", stop)
    monkeypatch.setattr(sys, "argv", ["generate.py", "/unused", *options, "test"])
    with pytest.raises(Parsed) as hit:
        generate.main()
    return hit.value.args[0]


def test_plain_does_not_quantize(monkeypatch):
    args = parse(monkeypatch)
    assert args.profile == "lossless-plus" and args.w3_queue32 is None
    assert (args.batch_size, args.prefill_group) == (1, 1)
    assert not args.rust_w3 and not args.refill and not args.batch_state


@pytest.mark.parametrize("name", generate.W3_QUEUE32)
def test_queue_capture(monkeypatch, name):
    args = parse(
        monkeypatch,
        "--profile",
        "ring-mid",
        "--w3-queue32",
        name,
        "--batch-state",
        "p3w8",
    )
    assert (args.batch_size, args.expert_tile, args.attn_tile) == (32, 32, 32)
    assert args.prefill_group == 8 and args.capacity == 2048 and args.refill
    assert (
        args.rust_gate_kv and args.rust_w3 and args.rust_delta and args.retain_prefill
    )
    assert args.rust_mixer and args.skip_idle_experts
    runner = Mock()
    for key in (None, *generate.STATE_POLICIES):
        result = generate.prepare_queue32(runner, name, key)
        runner.w3_queue32.assert_called_with(
            planar=name in ("planar", "both"),
            paired=name in ("paired", "both"),
            state=None if key is None else tuple(map(int, key[1:].split("w"))),
        )
        assert result is runner.w3_queue32.return_value


def test_reject_incompatible_queue(monkeypatch, capsys):
    base = ("--w3-queue32", "both")
    ready = (*base, "--profile", "ring-mid")
    for options in [
        base,
        (*base, "--profile", "lossless-plus"),
        (*base, "--profile", "channel4"),
        ("--batch-state", "p1w4"),
        ("--rust-vocab32",),
        (*ready, "--batch-state", "p8w8"),
        (*ready, "--batch-state", "p17w16"),
        *[
            (*ready, *x)
            for x in (
                ("--engine", "classic"),
                ("--batch-size", "1"),
                ("--batch-size", "64"),
                ("--capacity", "4096"),
                ("--attn-tile", "16"),
                ("--expert-tile", "8"),
                ("--prefill-group", "1"),
                ("--compact-tail",),
                ("--screen-head",),
                ("--rust-screen",),
                ("--compact-jobs",),
                ("--prefill-ahead", "1"),
                ("--rust-attn-proj",),
                ("--batch-state", "p5w4"),
            )
        ],
    ]:
        with pytest.raises(SystemExit) as exc:
            parse(monkeypatch, *options)
        assert exc.value.code == 2
        assert "--w3-queue32" in capsys.readouterr().err
    with pytest.raises(ValueError):
        generate.prepare_queue32(SimpleNamespace(), "unknown", None)
    with pytest.raises(ValueError):
        generate.prepare_queue32(SimpleNamespace(), "base", "unknown")


def test_vocab32(monkeypatch):
    args = parse(
        monkeypatch,
        "--profile",
        "ring-mid",
        "--w3-queue32",
        "both",
        "--rust-vocab32",
        "--batch-state",
        "p8w16",
    )
    assert args.rust_vocab32
    runner = Mock()
    generate.prepare_queue32(
        runner, args.w3_queue32, args.batch_state, rust_vocab32=True
    )
    runner.w3_queue32.assert_called_once_with(
        planar=True, paired=True, state=(8, 16), rust_vocab32=True
    )
    with pytest.raises(ValueError):
        generate.prepare_queue32(runner, "both", "p4w16", rust_vocab32=1)


def test_vector_policy():
    runner = Mock()
    generate.prepare_queue32(runner, "both", "p8w16", vector_state=True)
    runner.w3_queue32.assert_called_once_with(
        planar=True, paired=True, state=(8, 16), vector_state=True
    )
    for state, flag in ((None, True), ("p4w16", True), ("p8w16", 1)):
        with pytest.raises(ValueError):
            generate.prepare_queue32(runner, "both", state, vector_state=flag)


def test_vector_presets(monkeypatch):
    args = parse(
        monkeypatch,
        "--profile",
        "ring-mid",
        "--w3-queue32",
        "both",
        "--batch-state",
        "p8w16",
        "--vector-state",
        "--vector-tiles",
        "--mixed-panel",
        "--rust-vocab32",
    )
    assert (
        args.mixed_panel
        and args.vector_state
        and args.vector_tiles
        and args.rust_vocab32
    )
    runner = Mock()
    generate.prepare_queue32(
        runner,
        "both",
        "p8w16",
        rust_vocab32=True,
        vector_tiles=True,
        vector_state=True,
        mixed_panel=True,
    )
    runner.w3_queue32.assert_called_once_with(
        planar=True,
        paired=True,
        state=(8, 16),
        rust_vocab32=True,
        vector_state=True,
        vector_tiles=True,
        mixed_panel=True,
    )
    for name, value in (("planar", True), ("base", True), ("both", 1)):
        with pytest.raises(ValueError):
            generate.prepare_queue32(runner, name, None, mixed_panel=value)
    with pytest.raises(ValueError):
        generate.prepare_queue32(runner, "both", "p8w16", vector_tiles=1)
    for flags in [
        ("--vector-tiles",),
        ("--mixed-panel",),
        ("--profile", "ring-mid", "--w3-queue32", "planar", "--mixed-panel"),
        ("--vector-state",),
        ("--profile", "ring-mid", "--w3-queue32", "both", "--vector-state"),
        (
            "--profile",
            "ring-mid",
            "--w3-queue32",
            "both",
            "--batch-state",
            "p4w16",
            "--vector-state",
        ),
    ]:
        with pytest.raises(SystemExit):
            parse(monkeypatch, *flags)
