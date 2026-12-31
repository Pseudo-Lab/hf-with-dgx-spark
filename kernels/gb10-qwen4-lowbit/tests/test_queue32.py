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
        "--column-fma",
        "--mixed-panel",
        "--rust-vocab32",
    )
    assert (
        args.mixed_panel
        and args.vector_state
        and args.vector_tiles
        and args.column_fma
        and args.rust_vocab32
    )
    runner = Mock()
    generate.prepare_queue32(
        runner,
        "both",
        "p8w16",
        rust_vocab32=True,
        vector_tiles=True,
        column_fma=True,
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
        column_fma=True,
        mixed_panel=True,
    )
    for name, value in (("planar", True), ("base", True), ("both", 1)):
        with pytest.raises(ValueError):
            generate.prepare_queue32(runner, name, None, mixed_panel=value)
    with pytest.raises(ValueError):
        generate.prepare_queue32(runner, "both", "p8w16", vector_tiles=1)
    for opt in (1, True):
        with pytest.raises(ValueError):
            generate.prepare_queue32(runner, "both", "p8w16", column_fma=opt)
    for flags in [
        ("--column-fma",),
        ("--profile", "ring-mid", "--w3-queue32", "both", "--column-fma"),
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


@pytest.mark.parametrize("profile", [(), ("--profile", "lossless-plus")])
def test_bf16_profile(monkeypatch, profile):
    args = parse(monkeypatch, *profile, "--bf16-batch128")
    assert args.profile == "lossless-plus"
    assert (args.batch_size, args.expert_tile, args.attn_tile) == (128, 32, 32)
    assert args.prefill_group == 8 and args.capacity == 2048
    assert not args.rust_w3 and not args.refill and not args.screen_head
    assert args.rust_experts and args.rust_qkv and args.rust_attn_proj
    assert (
        args.rust_gate_kv and args.rust_pack and args.rust_delta and args.retain_prefill
    )
    assert not args.mapped_pack and not args.mapped_grams
    assert args.reserve_gib == 20
    staged = parse(
        monkeypatch, "--bf16-batch128", "--mapped-grams", "--reserve-gib", "26"
    )
    assert staged.mapped_grams and staged.reserve_gib == 26


def test_bf16_capture(monkeypatch):
    from contextlib import contextmanager

    args = parse(monkeypatch, "--bf16-batch128")
    active = []
    calls = []

    @contextmanager
    def policy(*, period, warps):
        active.append((period, warps))
        try:
            yield
        finally:
            active.clear()

    def batch(width, **kwargs):
        calls.append((width, list(active), kwargs))
        item = Mock()
        item.set_prefill_group.return_value = item

        def generate(xs, count):
            assert not active and len(xs) == width
            item.arrivals = [generate_module_time()]
            return [[248046] for _ in xs], None

        item.generate.side_effect = generate
        return item

    generate_module_time = generate.perf_counter_ns
    monkeypatch.setattr(generate.torch.cuda, "synchronize", lambda: None)
    r = SimpleNamespace(attention=SimpleNamespace(rust_batch_state=policy), batch=batch)
    xs = [SimpleNamespace(size=lambda dim: 42) for _ in range(261)]
    rows = list(generate._groups(r, xs, args))
    assert [q["request_index"] for q in rows] == list(range(261))
    assert (rows[255]["batch_size"], rows[256]["batch_size"]) == (128, 5)
    assert calls == [
        (
            128,
            [(8, 16)],
            {
                "expert_tile": 32,
                "attn_tile": 32,
                "rust_mixer": True,
                "rust_vocab32": True,
            },
        ),
        (5, [], {}),
    ]
    assert not active


def test_bf16_conflicts(monkeypatch, capsys):
    for opt in (
        ("--profile", "channel4"),
        ("--w3-queue32", "both"),
        ("--rust-vocab32",),
        ("--batch-state", "p4w16"),
        ("--vector-state",),
        ("--vector-tiles",),
        ("--mixed-panel",),
        ("--rust-w3",),
        ("--refill",),
        ("--skip-idle-experts",),
        ("--compact-jobs",),
        ("--batch-size", "32"),
        ("--expert-tile", "8"),
        ("--attn-tile", "16"),
        ("--screen-bits", "4"),
        ("--capacity", "4096"),
        ("--prefill-group", "4"),
    ):
        with pytest.raises(SystemExit) as info:
            parse(monkeypatch, "--bf16-batch128", *opt)
        assert info.value.code == 2 and "Use --bf16-batch128" in capsys.readouterr().err


def test_group_ple(monkeypatch):
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--profile", "ring-mid", "--group-ple")
    args = parse(
        monkeypatch, "--profile", "ring-mid", "--w3-queue32", "base", "--group-ple"
    )
    assert args.group_ple
    runner = Mock()
    generate.prepare_queue32(runner, "base", None, group_ple=True)
    runner.w3_queue32.assert_called_once_with(
        planar=False, paired=False, state=None, group_ple=True
    )
    with pytest.raises(ValueError, match="boolean"):
        generate.prepare_queue32(runner, "base", None, group_ple=1)


def test_row_norm(monkeypatch):
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--profile", "ring-mid", "--row-norm")
    args = parse(
        monkeypatch, "--profile", "ring-mid", "--w3-queue32", "base", "--row-norm"
    )
    assert args.row_norm
    runner = Mock()
    generate.prepare_queue32(runner, "base", None, row_norm=True)
    runner.w3_queue32.assert_called_once_with(
        planar=False, paired=False, state=None, row_norm=True
    )
    with pytest.raises(ValueError, match="boolean"):
        generate.prepare_queue32(runner, "base", None, row_norm=1)


@pytest.mark.parametrize(
    "mode", ["base", "fused", "grouped", "interleaved", "striped", "quad"]
)
def test_w3_wave(monkeypatch, mode):
    args = parse(monkeypatch, "--profile", "ring-mid", "--w3-batch128", mode)
    assert (
        args.rust_w3
        and args.rust_mixer
        and args.rust_gate_kv
        and args.rust_delta
        and args.retain_prefill
    )
    assert (
        args.batch_size,
        args.capacity,
        args.prefill_group,
        args.compact_jobs,
        args.attn_tile,
        args.expert_tile,
    ) == (128, 2048, 8, True, 32, 32)
    assert not args.refill

    def worker(xs, count):
        return [[248046] for x in xs], None

    def make():
        m = Mock()

        def run(xs, count):
            m.arrivals = [generate.perf_counter_ns()]
            return worker(xs, count)

        m.generate.side_effect = run
        return m

    runner = Mock()
    runner.w3_batch128.return_value = make()
    runner.batch.return_value = make()
    monkeypatch.setattr(generate.torch.cuda, "synchronize", lambda: None)
    inputs = [SimpleNamespace(size=lambda d: 41) for i in range(258)]
    rows = list(generate._groups(runner, inputs, args))
    assert [row["request_index"] for row in rows] == list(range(258))
    runner.w3_batch128.assert_called_once_with(
        fused=(mode != "base"),
        **(
            {"grouped": True}
            if mode in ("grouped", "interleaved", "striped", "quad")
            else {}
        ),
        **({"interleaved": True} if mode in ("interleaved", "striped", "quad") else {}),
        **({"striped": True} if mode == "striped" else {}),
        **({"quad": True} if mode == "quad" else {}),
    )
    runner.batch.assert_called_once_with(2)
    assert rows[-1]["batch_size"] == 2


def test_w3_wave_guards(monkeypatch, capsys):
    for wrong in ((), ("--profile", "lossless-plus"), ("--profile", "channel4")):
        with pytest.raises(SystemExit):
            parse(monkeypatch, "--w3-batch128", "base", *wrong)
        assert "--w3-batch128" in capsys.readouterr().err
    for wrong in (
        ("--refill",),
        ("--skip-idle-experts",),
        ("--bf16-batch128",),
        ("--w3-queue32", "paired"),
        ("--capacity", "4096"),
        ("--expert-tile", "8"),
        ("--batch-size", "64"),
        ("--row-norm",),
        ("--vector-state",),
        ("--mixed-panel",),
        ("--vector-tiles",),
        ("--rust-vocab32",),
        ("--column-fma",),
        ("--batch-state", "p8w16"),
        ("--screen-bits", "4"),
        ("--prefill-group", "4"),
    ):
        with pytest.raises(SystemExit):
            parse(
                monkeypatch, "--profile", "ring-mid", "--w3-batch128", "fused", *wrong
            )
        assert "Use --w3-batch128" in capsys.readouterr().err


@pytest.mark.parametrize("width", [8, 16])
def test_bf16_join(monkeypatch, width):
    args = parse(monkeypatch, "--bf16-batch128", "--bf16-join", str(width))
    assert args.prefill_group == args.bf16_join == width
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--bf16-join", str(width))
    with pytest.raises(SystemExit):
        parse(
            monkeypatch,
            "--bf16-batch128",
            "--bf16-join",
            str(width),
            "--prefill-group",
            "16" if width == 8 else "8",
        )
    with pytest.raises(SystemExit):
        parse(
            monkeypatch,
            "--profile",
            "ring-mid",
            "--w3-batch128",
            "base",
            "--bf16-join",
            str(width),
        )
    from contextlib import nullcontext

    worker = Mock()
    runner = SimpleNamespace(
        batch=lambda *a, **k: worker,
        attention=SimpleNamespace(rust_batch_state=lambda **k: nullcontext()),
    )
    generate.bf16_worker(runner, join=args.bf16_join)
    worker.set_prefill_group.assert_called_once_with(width, projections="bf16-cut")


def test_pack_state_exponents(monkeypatch):
    runner = Mock()
    option = "--pack-state-exponents"
    for settings in (
        (),
        ("--vector-state",),
        ("--batch-state", "p8w16"),
        ("--vector-state", "--batch-state", "p4w16"),
    ):
        with pytest.raises(SystemExit):
            parse(
                monkeypatch,
                "--profile",
                "ring-mid",
                "--w3-queue32",
                "both",
                option,
                *settings,
            )
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--bf16-batch128", option)
    args = parse(
        monkeypatch,
        "--profile",
        "ring-mid",
        "--w3-queue32",
        "both",
        "--vector-state",
        "--batch-state",
        "p8w16",
        option,
    )
    assert args.pack_state_exponents
    generate.prepare_queue32(
        runner, "both", "p8w16", vector_state=True, pack_state_exponents=True
    )
    runner.w3_queue32.assert_called_once_with(
        planar=True,
        paired=True,
        state=(8, 16),
        vector_state=True,
        pack_state_exponents=True,
    )
    for v, f in ((False, True), (True, 1), (True, None)):
        with pytest.raises(ValueError, match="Exponent packing"):
            generate.prepare_queue32(
                runner, "both", "p8w16", vector_state=v, pack_state_exponents=f
            )


def test_group_qsa(monkeypatch):
    for bad in (
        (),
        ("--bf16-batch128",),
        ("--profile", "ring-mid", "--w3-batch128", "base"),
    ):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *bad, "--group-qsa")
    args = parse(
        monkeypatch, "--profile", "ring-mid", "--w3-queue32", "base", "--group-qsa"
    )
    assert args.group_qsa
    runner = Mock()
    generate.prepare_queue32(runner, "base", None, group_qsa=True)
    runner.w3_queue32.assert_called_once_with(
        planar=False, paired=False, state=None, group_qsa=True
    )
    with pytest.raises(ValueError, match="boolean"):
        generate.prepare_queue32(runner, "base", None, group_qsa=1)


def test_rust_group_qsa(monkeypatch):
    for args in (
        (),
        ("--profile", "ring-mid", "--w3-queue32", "both"),
        ("--bf16-batch128",),
        ("--profile", "ring-mid", "--w3-batch128", "base"),
    ):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *args, "--rust-group-qsa")
    args = parse(
        monkeypatch,
        "--profile",
        "ring-mid",
        "--w3-queue32",
        "both",
        "--group-qsa",
        "--rust-group-qsa",
    )
    assert args.group_qsa and args.rust_group_qsa
    runner = Mock()
    generate.prepare_queue32(runner, "both", None, group_qsa=True, rust_group_qsa=True)
    runner.w3_queue32.assert_called_once_with(
        planar=True, paired=True, state=None, group_qsa=True, rust_group_qsa=True
    )
    for g, r in ((False, True), (True, 1), (True, None)):
        with pytest.raises(ValueError, match="requires grouped QSA"):
            generate.prepare_queue32(
                runner, "both", None, group_qsa=g, rust_group_qsa=r
            )


@pytest.mark.parametrize("join", [8, 16])
def test_w3_join(monkeypatch, join):
    opt = ("--w3-join", str(join))
    for bad in ((), ("--bf16-batch128",), ("--profile", "ring-mid")):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *bad, *opt)
    for name, mode, n in (
        ("--w3-queue32", "both", 32),
        ("--w3-batch128", "interleaved", 128),
    ):
        base = ("--profile", "ring-mid", name, mode, *opt)
        args = parse(monkeypatch, *base)
        assert args.batch_size == n and args.prefill_group == args.w3_join == join
        with pytest.raises(SystemExit):
            parse(monkeypatch, *base, "--prefill-group", str(24 - join))
    worker = Mock()
    assert generate.w3_prefill(worker, None) is worker
    worker.set_prefill_group.assert_not_called()
    generate.w3_prefill(worker, join)
    worker.set_prefill_group.assert_called_once_with(join, projections="cut")
    for bad in (8.0, False, 1, 32):
        with pytest.raises(ValueError):
            generate.w3_prefill(worker, bad)


@pytest.mark.parametrize("width", [8, 16])
def test_w3_chunk(monkeypatch, width):
    worker = Mock()
    for path, arg in [("--w3-queue32", "both"), ("--w3-batch128", "interleaved")]:
        flags = ("--profile", "ring-mid", path, arg, "--w3-chunk")
        with pytest.raises(SystemExit):
            parse(monkeypatch, *flags)
        a = parse(monkeypatch, *flags, "--w3-join", str(width))
        assert a.w3_chunk is True and a.prefill_group == a.w3_join == width
    for join, flag in [(None, True), (8, 1), (4, True), (False, True)]:
        with pytest.raises(ValueError):
            generate.w3_prefill(worker, join, chunks=flag)
    worker.set_prefill_group.assert_not_called()
    generate.w3_prefill(worker, width, chunks=True)
    worker.set_prefill_group.assert_called_once_with(width, projections="chunk")


def test_w3_single_down(monkeypatch):
    for preset, mode in [("--w3-queue32", "both"), ("--w3-batch128", "interleaved")]:
        flags = ("--profile", "ring-mid", preset, mode)
        with pytest.raises(SystemExit):
            parse(monkeypatch, *flags, "--w3-single-down")
        opts = (*flags, "--w3-join", "8")
        assert not parse(monkeypatch, *opts).w3_single_down
        a = parse(monkeypatch, *opts, "--w3-single-down", "--w3-chunk")
        assert a.w3_join == 8 and a.w3_single_down and a.w3_chunk


def test_qsa_long_first(monkeypatch):
    for args in (
        (),
        ("--bf16-batch128",),
        ("--w3-queue32", "both"),
        ("--w3-queue32", "paired", "--group-qsa"),
        ("--w3-batch128", "fused"),
    ):
        with pytest.raises(SystemExit):
            parse(monkeypatch, "--profile", "ring-mid", *args, "--qsa-long-first")
    for args in (
        ("--w3-queue32", "both", "--group-qsa", "--rust-group-qsa"),
        ("--w3-batch128", "interleaved"),
        ("--w3-batch128", "striped"),
        ("--w3-batch128", "quad"),
        ("--w3-batch128", "grouped"),
    ):
        assert not parse(monkeypatch, "--profile", "ring-mid", *args).qsa_long_first
        assert parse(
            monkeypatch, "--profile", "ring-mid", *args, "--qsa-long-first"
        ).qsa_long_first
