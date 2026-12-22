"""Guard the explicit packed preset before any weights are loaded."""

import sys

import generate
import pytest


@pytest.mark.parametrize(
    "flags,kind",
    [
        (("--spark-1024", "bf16", "--bf16-prefill", "staged"), "exp"),
        (("--spark-1024", "w3"), "w3"),
        (("--spark", "w3", "--cached", "p.safetensors"), "w3"),
    ],
)
def test_json_rows_after_expansion(monkeypatch, flags, kind):
    from types import SimpleNamespace

    config = SimpleNamespace(
        **parse(monkeypatch, *flags, "--prompt-rows", "128", "--jsonl")
    )
    assert config.spark is None
    record = generate._prompt_projection_record
    assert record([], 38, config) == {
        "prompt_rows_requested": 128,
        "prompt_rows_layers": 0,
    }
    hits = [f"{kind}_rows128_{side}" for side in ("up", "down")] * 40
    assert record(hits, 16676, config) == {
        "prompt_rows_requested": 128,
        "prompt_rows_layers": 40,
    }
    with pytest.raises(RuntimeError):
        record(hits[1:], 16676, config)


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


def test_long_answers(monkeypatch):
    from argparse import Namespace

    check = generate.grouped_conditions
    actual = parse(monkeypatch, "--rust-32k")
    check(Namespace(**actual))
    assert actual == parse(
        monkeypatch,
        "--profile",
        "lossless-plus",
        "--capacity",
        "32768",
        "--expert-tile",
        "32",
        "--attn-tile",
        "32",
        "--rust-mtp7",
        "--rust-pack",
        "--rust-attn-proj",
        "--rust-screen",
        "--rust-mixer",
        "--suffix-127",
        "--rust-scan",
        "--fused-delta-prepare",
        "--fused-residual",
        "--pipelined-qsa",
        "--sparse-values",
    )
    assert actual["mtp_bits"] == [8, 4] and actual["screen_bits"] == 4
    assert (
        actual["reuse_suffix"] and actual["quad_suffix"] and not actual["prompt_lookup"]
    )


def test_sparse_tail_uses_explicit_reuse(monkeypatch):
    assert not parse(monkeypatch, "--rust-32k", "--reuse-prefix")["sparse_tail"]
    actual = parse(
        monkeypatch, "--rust-32k", "--mapped-grams", "--reuse-prefix", "--sparse-tail"
    )
    assert all(
        actual[key]
        for key in (
            "mapped_grams",
            "reuse_prefix",
            "sparse_tail",
            "pipelined_qsa",
            "sparse_values",
        )
    )
    for flags in (
        ("--rust-32k",),
        ("--reuse-prefix",),
        ("--reuse-prefix", "--pipelined-qsa"),
    ):
        with pytest.raises(SystemExit) as info:
            parse(monkeypatch, *flags, "--sparse-tail")
        assert info.value.code == 2


def test_mapped_gram_read_ahead(monkeypatch):
    good = parse(monkeypatch, "--rust-32k", "--mapped-grams", "--prefetch-grams")
    assert good["prefetch_grams"] and good["mapped_grams"]
    assert not parse(monkeypatch, "--rust-32k", "--mapped-grams")["prefetch_grams"]
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--rust-32k", "--prefetch-grams")


def test_ordinary_tile_and_capacity_defaults(monkeypatch):
    args = parse(monkeypatch)
    assert (args["expert_tile"], args["attn_tile"], args["capacity"]) == (8, 16, 2048)
    assert not args["sparse_values"] and not args["rust_pack"]


@pytest.mark.parametrize(
    "flags",
    [
        ("--cached", "compressed.safetensors"),
        ("--profile", "channel4"),
        ("--capacity", "2048"),
        ("--attn-tile", "16"),
        ("--expert-tile", "8"),
        ("--batch-size", "4"),
        ("--engine", "classic"),
        ("--screen-bits", "5"),
        ("--rust-mtp7",),
        ("--mtp", "1"),
        ("--mtp-bits", "4", "4"),
    ],
)
def test_reject_conflicting_long_setup(monkeypatch, flags):
    with pytest.raises(SystemExit) as err:
        parse(monkeypatch, "--rust-32k", *flags)
    assert err.value.code == 2


def test_dispatch_excludes_prior_prompts_and_setup():
    before = {"scan": {"delta_scan": 30}, "qsa": {"attend_sparse": 10}, "join": {}}
    now = {
        "scan": {"delta_scan": 60},
        "qsa": {"attend_sparse": 10},
        "join": {"residual_norm": 79, "consumed": 79},
    }
    assert generate._prefill_dispatch(now, before) == {
        "scan": {"delta_scan": 30},
        "qsa": {},
        "join": {"residual_norm": 79, "consumed": 79},
    }


def test_paired_int8(monkeypatch):
    flags = ("--profile", "channel4", "--rust-int8-mtp7")
    assert not parse(monkeypatch, *flags)["rust_dual_attn"]
    actual = parse(monkeypatch, *flags, "--rust-dual-attn")
    assert actual["rust_int8"] and actual["rust_dual_attn"] and actual["mtp"] == "wide"


@pytest.mark.parametrize(
    "flags",
    [
        ("--profile", "channel4"),
        ("--profile", "channel4", "--rust-int8", "--rust-byte-attn"),
        ("--profile", "lossless-plus", "--rust-int8"),
        ("--profile", "ring-mid", "--rust-int8", "--batch-size", "2"),
        ("--profile", "spread4", "--rust-int8", "--engine", "classic"),
    ],
)
def test_dual_errors(monkeypatch, flags):
    with pytest.raises(SystemExit) as err:
        parse(monkeypatch, *flags, "--rust-dual-attn")
    assert err.value.code == 2


@pytest.mark.parametrize(
    "arg",
    [
        ("--cached", "local.safetensors"),
        ("--profile", "ring-mid"),
        ("--profile", "refit-w3"),
    ],
)
def test_staged_prefill(monkeypatch, arg):
    args = parse(
        monkeypatch, *arg, "--staged-prefill", "--rust-int8-mtp7", "--series-suffix"
    )
    assert args["staged_prefill"] and args["rust_w3"] and args["wide_suffix"]
    assert args["mtp"] == "wide" and args["rust_draft"] and args["rust_int8"]


@pytest.mark.parametrize(
    "flags",
    [
        ("--profile", "lossless-plus"),
        ("--profile", "channel4"),
        ("--profile", "parity-h16"),
        ("--cached", "local.safetensors", "--engine", "classic"),
        ("--cached", "local.safetensors", "--h16-table"),
        ("--profile", "ring-mid", "--batch-size", "2"),
        ("--profile", "ring-mid", "--w3-queue32", "base"),
        ("--profile", "ring-mid", "--w3-batch128", "base"),
        ("--profile", "ring-mid", "--rust-cyclic"),
    ],
)
def test_wrong_staging(monkeypatch, flags, capsys):
    with pytest.raises(SystemExit) as bad:
        parse(monkeypatch, *flags, "--staged-prefill")
    assert (
        bad.value.code == 2 and "--staged-prefill requires" in capsys.readouterr().err
    )


@pytest.mark.parametrize("limit", [8, 12, 16])
def test_buffered_verifier(monkeypatch, limit):
    flags = ("--cached", "w.safetensors", "--rust-int8-mtp7", "--series-suffix")
    old = parse(monkeypatch, *flags)
    assert not old["window_limit"] and not old["rust_window"]
    now = parse(monkeypatch, *flags, "--window-limit", str(limit))
    assert now["window_limit"] == limit and now["rust_window"]
    assert {
        k: v for k, v in now.items() if k not in ("window_limit", "rust_window")
    } == {k: v for k, v in old.items() if k not in ("window_limit", "rust_window")}


@pytest.mark.parametrize(
    "flags",
    [
        ("--rust-int8-mtp7", "--window-limit", "13"),
        ("--window-limit", "16"),
        ("--mtp", "1", "--engine", "classic", "--window-limit", "12"),
        ("--mtp", "2", "--batch-size", "2", "--window-limit", "8"),
    ],
)
def test_buffered_errors(monkeypatch, flags):
    with pytest.raises(SystemExit) as err:
        parse(monkeypatch, "--cached", "w.safetensors", *flags)
    assert err.value.code == 2


@pytest.mark.parametrize(
    "source",
    [
        ("--cached", "local.safetensors"),
        ("--profile", "ring-mid"),
        ("--profile", "refit-w3"),
    ],
)
def test_fused_gate(monkeypatch, source):
    args = parse(
        monkeypatch,
        *source,
        "--fused-gate-prefill",
        "--window-limit",
        "16",
        "--rust-int8-mtp7",
        "--series-suffix",
    )
    assert args["fused_gate_prefill"] and args["staged_prefill"] and args["rust_w3"]
    assert args["rust_window"] and args["window_limit"] == 16


@pytest.mark.parametrize(
    "flags",
    [
        ("--profile", "lossless-plus"),
        ("--profile", "channel4"),
        ("--cached", "local.safetensors", "--engine", "classic"),
        ("--profile", "ring-mid", "--prefill-graph", "514"),
        ("--profile", "ring-mid", "--reuse-prefix"),
        ("--profile", "ring-mid", "--batch-size", "2"),
    ],
)
def test_wrong_gate(monkeypatch, flags, capsys):
    with pytest.raises(SystemExit) as bad:
        parse(monkeypatch, *flags, "--fused-gate-prefill")
    assert bad.value.code == 2
    assert "prefill requires" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags",
    [
        ("--profile", "lossless-plus"),
        ("--profile", "ring-mid", "--fused-gate-prefill"),
        ("--cached", "model.safetensors", "--fused-residual", "--retain-prefill"),
    ],
)
def test_prompt_mixer(monkeypatch, flags):
    args = parse(monkeypatch, *flags, "--prompt-mixer")
    assert args["prompt_mixer"]


@pytest.mark.parametrize(
    "flags",
    [
        ("--engine", "classic"),
        ("--batch-size", "2"),
        ("--prefill-graph", "256"),
        ("--reuse-prefix",),
        ("--w3-batch128", "base"),
        ("--w3-queue32", "base"),
        ("--bf16-batch128",),
    ],
)
def test_mixer_scope(monkeypatch, flags, capsys):
    with pytest.raises(SystemExit) as err:
        parse(monkeypatch, "--profile", "ring-mid", "--prompt-mixer", *flags)
    assert err.value.code == 2 and "--prompt-mixer requires" in capsys.readouterr().err


def test_inline_decay(monkeypatch):
    base = ("--profile", "ring-mid", "--rust-w3", "--rust-int8-mtp7")
    a = parse(monkeypatch, *base, "--inline-decay")
    assert a["fused_delta_prepare"] and a["inline_decay"]
    assert a == parse(monkeypatch, *base, "--fused-delta-prepare", "--inline-decay")
    assert not parse(monkeypatch, *base, "--fused-delta-prepare")["inline_decay"]


def test_periodic_fields_explicit(monkeypatch):
    flags = (
        "--cached",
        "w.safetensors",
        "--rust-int8-mtp7",
        "--window-limit",
        "16",
        "--capacity",
        "32768",
        "--expert-tile",
        "32",
        "--rust-mixer",
    )
    args = parse(monkeypatch, *flags, "--periodic-fields")
    for key in (
        "periodic_fields",
        "suffix_127",
        "quad_suffix",
        "double_suffix",
        "series_suffix",
        "wide_suffix",
        "reuse_suffix",
    ):
        assert args[key] is True
    old = parse(monkeypatch, *flags, "--suffix-127")
    assert old["periodic_fields"] is False
    assert args["attn_tile"] == 16


def test_linked_int8_cli(monkeypatch):
    args = parse(
        monkeypatch,
        "--cached",
        "w3.safetensors",
        "--rust-int8-mtp7",
        "--window-limit",
        "16",
        "--capacity",
        "32768",
        "--attn-tile",
        "32",
        "--expert-tile",
        "32",
        "--rust-mixer",
        "--periodic-fields",
    )
    assert args["rust_int8"] and args["double_suffix"] and args["attn_tile"] == 32
    assert args["periodic_fields"]


@pytest.mark.parametrize("option", ["--linked-mixed", "--linked-vocab32"])
def test_linked_projections(monkeypatch, option):
    flags = (
        "--cached",
        "w.safetensors",
        "--rust-int8-mtp7",
        "--capacity",
        "32768",
        "--periodic-fields",
        "--attn-tile",
        "32",
    )
    args = parse(monkeypatch, *flags, option)
    assert args["linked_mixed"] is (option == "--linked-mixed")
    assert args["linked_vocab32"] is (option == "--linked-vocab32")
    assert args["mtp"] == "wide" and args["rust_int8"]
    assert not parse(monkeypatch, *flags)[option[2:].replace("-", "_")]
    with pytest.raises(SystemExit):
        parse(monkeypatch, option)
    with pytest.raises(SystemExit):
        parse(monkeypatch, *flags[:5], option)
    if option == "--linked-mixed":
        with pytest.raises(SystemExit):
            parse(monkeypatch, *flags[:-2], option)


@pytest.mark.parametrize("layout", ["interleaved", "quad"])
def test_linked_layout(monkeypatch, layout):
    flags = (
        "--cached",
        "w.safetensors",
        "--rust-int8-mtp7",
        "--capacity",
        "32768",
        "--attn-tile",
        "32",
        "--linked-layout",
        layout,
    )
    args = parse(monkeypatch, *flags, "--periodic-fields")
    assert args["linked_layout"] == layout
    assert args["linked_mixed"] and args["suffix_127"]
    with pytest.raises(SystemExit):
        parse(monkeypatch, *flags, "--double-suffix")
    with pytest.raises(SystemExit):
        parse(monkeypatch, *flags, "--suffix-127", "--attn-tile", "16")


def test_linked_state(monkeypatch):
    for flags in (("--rust-mtp7",), ("--cached", "w.safetensors", "--rust-int8-mtp7")):
        flags = (*flags, "--capacity", "32768")
        initial = parse(monkeypatch, *flags, "--double-suffix")
        assert not initial["linked_state"]
        args = parse(monkeypatch, *flags, "--double-suffix", "--linked-state")
        assert args["linked_state"] and args["rust_window"] and args["double_suffix"]
        with pytest.raises(SystemExit):
            parse(monkeypatch, *flags, "--linked-state")
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--linked-state", "--double-suffix")


def test_linked_qsa(monkeypatch):
    for flags in (("--rust-mtp7",), ("--cached", "w.safetensors", "--rust-int8-mtp7")):
        short = (*flags, "--double-suffix")
        long = (*short, "--capacity", "32768")
        assert not parse(monkeypatch, *long)["linked_qsa"]
        assert parse(monkeypatch, *long, "--linked-qsa")["linked_qsa"]
        for opts in (
            short,
            (*long, "--rust-striped-k"),
            (*flags, "--capacity", "32768"),
        ):
            with pytest.raises(SystemExit):
                parse(monkeypatch, *opts, "--linked-qsa")


def test_linked_lossless(monkeypatch):
    base = (
        "--profile",
        "lossless-plus",
        "--rust-mtp7",
        "--capacity",
        "16384",
        "--periodic-fields",
    )
    opts = ("--rust-attn-proj", "--attn-tile", "32")
    old = parse(monkeypatch, *base, *opts)
    assert old["screen_head"] and old["screen_bits"] == 4
    full = parse(monkeypatch, *base, *opts, "--linked-bf16", "--linked-vocab32")
    assert full["linked_bf16"] and full["linked_vocab32"]
    assert not full["screen_head"] and full["screen_bits"] is None
    assert full["attn_tile"] == 32 and full["mtp"] == "wide"
    for flags in (
        ("--screen-bits", "4"),
        ("--screen-head",),
        ("--native-head",),
        ("--rust-screen",),
        ("--linked-mixed",),
    ):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *base, *opts, "--linked-vocab32", *flags)
    for flags in (
        base,
        base + opts[1:],
        base + opts[:1],
        base[:-1] + opts,
        ("--cached", "a", "--rust-int8-mtp7", "--periodic-fields", *opts),
    ):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *flags, "--linked-bf16")


def test_single_grid_head(monkeypatch):
    flags = (
        "--profile",
        "lossless-plus",
        "--rust-mtp7",
        "--capacity",
        "16384",
        "--periodic-fields",
    )
    args = parse(monkeypatch, *flags, "--linked-vocab128")
    assert args["linked_vocab128"] and args["linked_vocab32"]
    assert not args["screen_head"] and args["screen_bits"] is None
    assert not parse(monkeypatch, *flags, "--linked-vocab32")["linked_vocab128"]
    for opts in (
        flags[:-1],
        flags + ("--rust-screen",),
        ("--cached", "a", "--rust-int8-mtp7", "--double-suffix"),
        ("--cached", "a", "--rust-int8-mtp7", "--suffix-127", "--screen-head"),
    ):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *opts, "--linked-vocab128")
    for name in ("--suffix-127", "--periodic-fields"):
        args = parse(
            monkeypatch,
            "--cached",
            "a",
            "--rust-int8-mtp7",
            "--capacity",
            "32768",
            name,
            "--linked-vocab128",
        )
        assert args["linked_vocab32"] and args["linked_vocab128"] and args["suffix_127"]
        assert not args["screen_head"] and args["screen_bits"] is None


def test_untemplated_ids(monkeypatch):
    assert not parse(monkeypatch, "--profile", "lossless-plus")["prompt_ids"]
    assert parse(monkeypatch, "--profile", "lossless-plus", "--prompt-ids")[
        "prompt_ids"
    ]
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--profile", "lossless-plus", "--prompt-ids", "--thinking")
    assert generate.parse_prompt_ids("0, 248319,248046\n", 3) == [0, 248319, 248046]
    for text in (
        "",
        "1,",
        "-1",
        "2.0",
        "1e3",
        "1,,2",
        "0x7",
        "3,4,5,6",
        "248320",
        " ２ ",
        "1\n2",
        "999999999999",
    ):
        with pytest.raises(ValueError):
            generate.parse_prompt_ids(text, 3)


def test_linked_expert_options(monkeypatch):
    w3 = ("--cached", "a", "--rust-int8-mtp7", "--capacity", "32768")
    flags = ("--expert-tile", "32", "--periodic-fields")
    assert parse(monkeypatch, *w3, *flags)["linked_experts"] is None
    for name in ("compact", "vector", "column", "reuse"):
        opts = ("--linked-experts", name)
        args = parse(monkeypatch, *w3, *flags, "--rust-w3", *opts)
        assert args["linked_experts"] == name
        with pytest.raises(SystemExit):
            parse(monkeypatch, *w3, "--periodic-fields", "--rust-w3", *opts)
        if name == "compact":
            with pytest.raises(SystemExit):
                parse(monkeypatch, *w3, *flags[:2], "--double-suffix", *opts)
            args = parse(
                monkeypatch,
                "--profile",
                "lossless-plus",
                "--rust-mtp7",
                "--capacity",
                "32768",
                "--rust-experts",
                *flags,
                *opts,
            )
            assert args["linked_experts"] == name
        else:
            with pytest.raises(SystemExit):
                parse(monkeypatch, *w3, *flags, *opts)
            args = parse(
                monkeypatch, *w3, "--rust-w3", *flags[:2], "--double-suffix", *opts
            )
            assert args["linked_experts"] == name


def test_linked_shared(monkeypatch):
    base = (
        "--cached",
        "example",
        "--rust-int8-mtp7",
        "--capacity",
        "32768",
        "--rust-w3",
        "--rust-gate-kv",
    )
    assert not parse(monkeypatch, *base, "--periodic-fields")["linked_shared"]
    for flag in ("--double-suffix", "--quad-suffix", "--periodic-fields"):
        assert parse(monkeypatch, *base, flag, "--linked-shared")["linked_shared"]
    assert parse(
        monkeypatch,
        "--profile",
        "lossless-plus",
        "--rust-mtp7",
        "--capacity",
        "32768",
        "--double-suffix",
        "--linked-shared",
    )["linked_shared"]
    with pytest.raises(SystemExit):
        parse(monkeypatch, *base, "--linked-shared")
    with pytest.raises(SystemExit):
        parse(monkeypatch, *base[:-1], "--periodic-fields", "--linked-shared")


def test_linked_options_unwind(monkeypatch):
    from contextlib import contextmanager
    from types import SimpleNamespace

    events = []

    @contextmanager
    def enter(k):
        events.append(k)
        try:
            yield
        finally:
            events.append("-" + k)

    opts = parse(
        monkeypatch,
        "--cached",
        "t",
        "--capacity",
        "32768",
        "--rust-w3",
        "--rust-int8-mtp7",
        "--rust-gate-kv",
        "--linked-shared",
        "--linked-qsa",
        "--periodic-fields",
    )
    mock = SimpleNamespace(
        front=SimpleNamespace(
            linked_qsa=lambda: enter("qsa"), linked_shared=lambda: enter("shared")
        )
    )
    with (
        pytest.raises(RuntimeError, match="unwind"),
        generate._linked_options(mock, SimpleNamespace(**opts)),
    ):
        raise RuntimeError("unwind")
    assert events == ["qsa", "shared", "-shared", "-qsa"]


def test_narrow_w3(monkeypatch):
    base = ("--profile", "ring-mid", "--rust-w3", "--rust-int8-mtp7")
    assert not parse(monkeypatch, *base)["w3_narrow"]
    for src in (("--profile", "ring-mid"), ("--cached", "private.safetensors")):
        args = parse(monkeypatch, *src, "--rust-w3", "--rust-int8-mtp7", "--w3-narrow")
        assert args["w3_narrow"]
    for opts in (
        base[:-1],
        base[:2] + base[-1:],
        base + ("--batch-size", "2"),
        ("--profile", "channel4", *base[2:]),
    ):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *opts, "--w3-narrow")


def test_compact_qsa(monkeypatch):
    for flags in (("--rust-mtp7",), ("--cached", "w.safetensors", "--rust-int8-mtp7")):
        for cap in ("16384", "32768"):
            base = (*flags, "--capacity", cap)
            assert not parse(monkeypatch, *base)["compact_qsa"]
            assert parse(monkeypatch, *base, "--compact-qsa")["compact_qsa"]
            assert parse(
                monkeypatch, *base, "--double-suffix", "--linked-qsa", "--compact-qsa"
            )["linked_qsa"]
            for extra in (("--rust-striped-k",), ("--batch-size", "2")):
                with pytest.raises(SystemExit):
                    parse(monkeypatch, *base, *extra, "--compact-qsa")
        with pytest.raises(SystemExit):
            parse(monkeypatch, *flags, "--capacity", "8192", "--compact-qsa")
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--capacity", "32768", "--compact-qsa")


@pytest.mark.parametrize(
    "extra",
    [
        (),
        ("--max-new-tokens", "428", "--jsonl", "--thinking"),
        ("--reserve-gib", "27", "--prompt-ids"),
    ],
)
def test_spark_bf16(monkeypatch, extra):
    actual = parse(monkeypatch, "--spark", "bf16", *extra)
    explicit = parse(
        monkeypatch,
        "--profile",
        "lossless-plus",
        "--engine",
        "stream",
        "--reserve-gib",
        "20",
        "--rust-pack",
        "--mapped-grams",
        "--rust-attn-proj",
        "--rust-ple",
        "--rust-delta",
        "--rust-mtp7",
        "--rust-shortlist",
        "--window-limit",
        "16",
        "--periodic-fields",
        "--linked-bf16",
        "--linked-state",
        "--linked-vocab128",
        "--linked-qsa",
        "--expert-tile",
        "32",
        "--attn-tile",
        "32",
        "--rust-mixer",
        "--capacity",
        "32768",
        *extra,
    )
    assert actual == explicit
    assert not actual["screen_head"] and actual["reserve_gib"] >= 20


@pytest.mark.parametrize(
    "extra",
    [(), ("--cached", "private.safetensors"), ("--save-cache", "fresh.safetensors")],
)
@pytest.mark.parametrize("shared", [False, True])
def test_spark_w3(monkeypatch, extra, shared):
    flags = ["--linked-shared"] if shared else []
    actual = parse(monkeypatch, "--spark", "w3", *extra, *flags)
    assert actual["linked_shared"] is shared
    model = [] if "--cached" in extra else ["--profile", "ring-mid"]
    explicit = parse(
        monkeypatch,
        *model,
        *extra,
        *flags,
        "--engine",
        "stream",
        "--reserve-gib",
        "20",
        "--window-limit",
        "16",
        "--prompt-mixer",
        "--retain-prefill",
        "--fused-gate-prefill",
        "--rust-int8-mtp7",
        "--rust-shortlist",
        "--periodic-fields",
        "--linked-layout",
        "quad",
        "--linked-state",
        "--linked-qsa",
        "--linked-vocab128",
        "--linked-experts",
        "column",
        "--rust-gate-kv",
        "--rust-scan",
        "--fused-delta-prepare",
        "--fused-residual",
        "--pipelined-qsa",
        "--sparse-values",
        "--expert-tile",
        "32",
        "--attn-tile",
        "32",
        "--rust-mixer",
        "--capacity",
        "32768",
    )
    assert actual == explicit
    assert not actual["screen_head"] and actual["reserve_gib"] == 20


@pytest.mark.parametrize(
    "mode,extra",
    [
        ("bf16", ("--cached", "no.safetensors")),
        ("bf16", ("--save-cache", "no.safetensors")),
        ("bf16", ("--profile", "channel4")),
        ("w3", ("--profile", "lossless-plus")),
        ("w3", ("--cached", "old.safetensors", "--save-cache", "new.safetensors")),
        ("w3", ("--batch-size", "4")),
        ("bf16", ("--capacity", "2048")),
        ("w3", ("--screen-head",)),
        ("bf16", ("--rust-screen",)),
        ("w3", ("--engine", "classic")),
        ("bf16", ("--window-limit", "12")),
    ],
)
def test_spark_conflicts(monkeypatch, mode, extra):
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--spark", mode, *extra)


def test_narrow_int8(monkeypatch):
    base = ("--profile", "channel4", "--rust-int8-mtp7")
    assert not parse(monkeypatch, *base)["narrow_int8"]
    assert parse(
        monkeypatch,
        "--profile",
        "ring-mid",
        "--rust-w3",
        "--rust-int8-mtp7",
        "--narrow-int8",
    )["narrow_int8"]
    for src in (("--profile", "channel4"), ("--cached", "private.safetensors")):
        assert parse(monkeypatch, *src, "--rust-int8-mtp7", "--narrow-int8")[
            "narrow_int8"
        ]
    for flags in (
        base[:-1],
        (*base, "--rust-dual-attn"),
        (*base, "--batch-size", "2"),
        ("--profile", "lossless-plus", "--rust-int8-mtp7"),
    ):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *flags, "--narrow-int8")


@pytest.mark.parametrize("profile", ["w3", "bf16"])
def test_preflight_snapshots(monkeypatch, profile):
    assert not parse(monkeypatch, "--spark", profile)["reuse_preflight"]
    assert parse(monkeypatch, "--spark", profile, "--reuse-preflight")[
        "reuse_preflight"
    ]
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--reuse-preflight")
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--spark", profile, "--reuse-preflight", "--screen-head")


def test_spark_shared_weights(monkeypatch):
    cold = parse(
        monkeypatch,
        "--spark",
        "bf16",
        "--linked-shared",
        "--linked-rows",
        "fused",
        "--reuse-preflight",
        "--graph-grams",
        "recent",
        "--qsa-bands",
    )
    assert (
        cold["linked_shared"] and cold["qsa_bands"] and cold["graph_grams"] == "recent"
    )
    assert (
        cold["linked_rows"] == "fused"
        and cold["reuse_preflight"]
        and not cold["screen_head"]
    )
    both = parse(monkeypatch, "--spark", "w3", "--linked-shared", "--reuse-preflight")
    assert both["linked_shared"] and both["reuse_preflight"] and not both["screen_head"]


@pytest.mark.parametrize("mode", ["rope", "fused"])
def test_linked_rows(monkeypatch, mode):
    for profile in ("bf16", "w3"):
        args = parse(monkeypatch, "--spark", profile, "--linked-rows", mode)
        assert (
            args["linked_rows"] == mode and args["double_suffix"] and args["rust_mixer"]
        )
        assert parse(monkeypatch, "--spark", profile)["linked_rows"] is None
    with pytest.raises(SystemExit):
        parse(
            monkeypatch,
            "--profile",
            "ring-mid",
            "--rust-int8-mtp7",
            "--linked-rows",
            mode,
        )
    with pytest.raises(SystemExit):
        parse(
            monkeypatch,
            "--profile",
            "ring-mid",
            "--rust-int8-mtp7",
            "--double-suffix",
            "--linked-rows",
            mode,
        )


@pytest.mark.parametrize("profile", ["bf16", "w3"])
def test_qsa_bands(monkeypatch, profile):
    args = parse(monkeypatch, "--spark", profile, "--qsa-bands")
    assert args["qsa_bands"] and args["linked_qsa"] and args["compact_qsa"]
    base = ["--profile", "ring-mid", "--rust-int8-mtp7", "--qsa-bands"]
    for tail in [
        ("--capacity", "32768", "--double-suffix"),
        ("--capacity", "8192", "--periodic-fields"),
        ("--capacity", "32768", "--periodic-fields", "--rust-striped-k"),
    ]:
        with pytest.raises(SystemExit):
            parse(monkeypatch, *base, *tail)


@pytest.mark.parametrize("mode", ["recent", "always"])
def test_graph_grams(monkeypatch, mode):
    good = parse(monkeypatch, "--spark", "bf16", "--graph-grams", mode)
    assert good["mapped_grams"] and good["graph_grams"] == mode
    assert not good["prefetch_grams"]
    assert parse(monkeypatch, "--spark", "bf16")["graph_grams"] is None
    for opts in ((), ("--spark", "w3"), ("--profile", "channel4")):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *opts, "--graph-grams", mode)


@pytest.mark.parametrize("mode", ["bf16", "w3"])
def test_extended_cycles(monkeypatch, mode):
    base = ("--spark", mode)
    required = (
        ("--linked-shared",),
        ("--linked-rows", "fused"),
        ("--qsa-bands",),
        ("--reuse-preflight",),
    )
    args = [x for group in required for x in group]
    assert parse(monkeypatch, *base, *args)["cycle_width"] == 128
    wide = (*base, "--cycle-width", "256")
    got = parse(monkeypatch, *wide, *args)
    assert (
        got["cycle_width"] == 256 and got["periodic_fields"] and not got["screen_head"]
    )
    for i in range(len(required)):
        missing = [x for j, group in enumerate(required) if j != i for x in group]
        with pytest.raises(SystemExit):
            parse(monkeypatch, *wide, *missing)
    for invalid in ("64", "255", "257"):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *base, *args, "--cycle-width", invalid)


@pytest.mark.parametrize("mode", ["bf16", "w3"])
def test_shared_synthetic(monkeypatch, mode):
    assert not parse(monkeypatch, "--spark", mode)["share_preflight"]
    out = parse(
        monkeypatch,
        "--spark",
        mode,
        "--share-preflight",
        "--cycle-width",
        "256",
        "--linked-shared",
        "--linked-rows",
        "fused",
        "--qsa-bands",
    )
    assert (
        out["share_preflight"] and out["reuse_preflight"] and out["cycle_width"] == 256
    )
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--profile", "channel4", "--share-preflight")


@pytest.mark.parametrize("mode", ["bf16", "w3"])
@pytest.mark.parametrize("group", [4, 8])
def test_bound_wide_graphs(monkeypatch, mode, group):
    base = (
        "--spark",
        mode,
        "--linked-shared",
        "--linked-rows",
        "fused",
        "--device-preflight",
    )
    opt = ("--qsa-fixed", str(group))
    for n in (128, 256, 512):
        value = parse(monkeypatch, *base, *opt, "--cycle-width", str(n))
        assert value["cycle_width"] == n and value["qsa_fixed"] == group
        assert all(
            value[k]
            for k in (
                "device_preflight",
                "reuse_preflight",
                "share_preflight",
                "compact_qsa",
                "linked_qsa",
            )
        )
        assert not value["qsa_bands"]
    for invalid in ((), ("--qsa-bands",), (*opt, "--qsa-bands"), ("--qsa-fixed", "2")):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *base, *invalid, "--cycle-width", "512")


def test_ahead_grams(monkeypatch):
    for flags in ((), ("--graph-grams", "recent"), ("--graph-grams", "always")):
        params = parse(monkeypatch, "--spark", "bf16", "--ahead-grams", *flags)
        assert params["ahead_grams"] and params["mapped_grams"] and params["rust_ple"]
    assert not parse(monkeypatch, "--spark", "bf16")["ahead_grams"]
    for opts in (
        (),
        ("--spark", "w3"),
        ("--profile", "channel4"),
        ("--mapped-grams",),
        ("--rust-mtp7", "--rust-ple"),
    ):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *opts, "--ahead-grams")


def test_linked_ple(monkeypatch):
    for mode in ("bf16", "w3"):
        assert not parse(monkeypatch, "--spark", mode)["linked_ple"]
        args = parse(monkeypatch, "--spark", mode, "--linked-ple")
        assert args["linked_ple"] and args["rust_ple"]
    assert parse(monkeypatch, "--spark", "bf16", "--linked-ple", "--ahead-grams")[
        "ahead_grams"
    ]
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--linked-ple")


def test_compact_draft_graphs(monkeypatch):
    for mode in ("w3", "bf16"):
        assert not parse(monkeypatch, "--spark", mode)["compact_draft_graphs"]
        args = parse(monkeypatch, "--spark", mode, "--compact-draft-graphs")
        assert (
            args["compact_draft_graphs"]
            and args["rust_shortlist"]
            and args["periodic_fields"]
            and not args["screen_head"]
        )
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--rust-mtp7", "--compact-draft-graphs")


@pytest.mark.parametrize("mode", ["bf16", "w3"])
def test_largest_graphs(monkeypatch, mode):
    base = (
        "--spark",
        mode,
        "--linked-shared",
        "--linked-rows",
        "fused",
        "--cycle-width",
        "1024",
    )
    flags = ("--device-preflight", "--compact-draft-graphs", "--qsa-fixed", "8")
    opts = parse(monkeypatch, *base, *flags)
    assert (
        opts["cycle_width"] == 1024
        and opts["qsa_fixed"] == 8
        and opts["compact_draft_graphs"]
    )
    for invalid in (
        flags[1:],
        flags[:1] + flags[2:],
        flags[:-2],
        flags[:-2] + ("--qsa-bands",),
    ):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *base, *invalid)


@pytest.mark.parametrize("mode", ["bf16", "w3"])
def test_count_hint(monkeypatch, mode):
    value = parse(monkeypatch, "--spark", mode, "--count-hint")
    assert value["count_hint"] and value["periodic_fields"]
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--profile", "channel4", "--count-hint")


@pytest.mark.parametrize("cache", [(), ("--cached", "ring-mid.safetensors")])
@pytest.mark.parametrize("projection", [False, True])
@pytest.mark.parametrize("experts", [False, True])
def test_spark_short_blocks(monkeypatch, cache, projection, experts):
    cfg = (
        "--spark",
        "w3",
        *cache,
        "--linked-shared",
        "--linked-rows",
        "fused",
        "--linked-ple",
        "--compact-draft-graphs",
        "--device-preflight",
        "--qsa-fixed",
        "8",
        "--cycle-width",
        "1024",
        "--count-hint",
    )
    extra = []
    if projection:
        extra.append("--narrow-int8")
    if experts:
        extra.append("--w3-narrow")
    base = parse(monkeypatch, *cfg)
    assert not base["narrow_int8"] and not base["w3_narrow"]
    active = parse(monkeypatch, *cfg, *extra)
    assert active == base | {"narrow_int8": projection, "w3_narrow": experts}
    assert active["linked_experts"] == "column" and active["linked_layout"] == "quad"
    assert active["staged_prefill"] and active["rust_w3"] and active["rust_int8"]


@pytest.mark.parametrize("flag", ["--narrow-int8", "--w3-narrow"])
def test_bf16_spark_keeps_weights(monkeypatch, flag):
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--spark", "bf16", flag)


@pytest.mark.parametrize("mode", ["bf16", "w3"])
def test_linked_commit(monkeypatch, mode):
    base = ("--spark", mode)
    assert not parse(monkeypatch, *base)["linked_commit"]
    for opts in ((), base, ("--device-preflight",)):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *opts, "--linked-commit")
    args = parse(
        monkeypatch,
        *base,
        "--device-preflight",
        "--linked-commit",
        "--linked-ple",
        "--compact-draft-graphs",
    )
    assert all(
        args[key]
        for key in (
            "linked_commit",
            "linked_ple",
            "device_preflight",
            "share_preflight",
            "linked_state",
            "reuse_preflight",
        )
    )


@pytest.mark.parametrize(
    "mode,extra",
    [
        ("bf16", ()),
        ("w3", ()),
        ("w3", ("--cached", "ring-mid.safetensors")),
        ("w3", ("--save-cache", "new.safetensors")),
    ],
)
def test_spark_1024(monkeypatch, mode, extra):
    actual = parse(monkeypatch, "--spark-1024", mode, *extra, "--thinking", "--jsonl")
    variant = (
        ("--graph-grams", "recent", "--ahead-grams")
        if mode == "bf16"
        else ("--w3-narrow", "--narrow-int8")
    )
    explicit = parse(
        monkeypatch,
        "--spark",
        mode,
        *extra,
        "--thinking",
        "--jsonl",
        *variant,
        "--qsa-fixed",
        "8",
        "--linked-rows",
        "fused",
        "--linked-shared",
        "--cycle-width",
        "1024",
        "--linked-ple",
        "--device-preflight",
        "--linked-commit",
        "--compact-draft-graphs",
        "--count-hint",
    )
    assert actual == explicit
    assert actual["cycle_width"] == 1024 and not actual["screen_head"]
    assert actual["rust_int8"] == (mode == "w3")
    assert parse(monkeypatch, "--spark", mode, *extra)["cycle_width"] == 128


@pytest.mark.parametrize(
    "mode,extra",
    [
        ("bf16", ("--w3-narrow",)),
        ("bf16", ("--cached", "weights.safetensors")),
        ("bf16", ("--narrow-int8",)),
        ("w3", ("--ahead-grams",)),
        ("w3", ("--graph-grams", "recent")),
        ("w3", ("--linked-rows", "rope")),
        ("bf16", ("--qsa-fixed", "4")),
        ("bf16", ("--qsa-bands",)),
        ("bf16", ("--cycle-width", "128")),
        ("w3", ("--cycle-width", "512")),
        ("w3", ("--spark", "bf16")),
        ("w3", ("--screen-head",)),
        ("bf16", ("--batch-size", "2")),
    ],
)
def test_spark_1024_conflicts(monkeypatch, mode, extra):
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--spark-1024", mode, *extra)


@pytest.mark.parametrize("profile", ["bf16", "w3"])
@pytest.mark.parametrize("operation", ["norm", "mixer", "both"])
def test_short_residual(monkeypatch, profile, operation):
    args = parse(monkeypatch, "--spark-1024", profile, "--short-residual", operation)
    base = parse(monkeypatch, "--spark-1024", profile)
    assert base["short_residual"] is None
    assert args == {**base, "short_residual": operation}


@pytest.mark.parametrize("name", ["--spark", "--spark-1024"])
@pytest.mark.parametrize("policy", ["fused", "staged"])
def test_bf16_prefill(monkeypatch, name, policy):
    before = parse(monkeypatch, name, "bf16")
    actual = parse(monkeypatch, name, "bf16", "--bf16-prefill", policy)
    assert before["bf16_prefill"] is None
    assert actual == {
        **before,
        "bf16_prefill": policy,
        "prompt_mixer": True,
        "rust_scan": True,
        "fused_delta_prepare": True,
        "fused_residual": True,
        "pipelined_qsa": True,
        "sparse_values": True,
    }


@pytest.mark.parametrize(
    "args",
    [
        (),
        ("--spark", "w3"),
        ("--spark-1024", "w3"),
        ("--spark", "bf16", "--cached", "weights.safetensors"),
        ("--spark", "bf16", "--reuse-prefix"),
    ],
)
def test_bf16_prefill_conflicts(monkeypatch, args):
    with pytest.raises(SystemExit):
        parse(monkeypatch, *args, "--bf16-prefill", "staged")


@pytest.mark.parametrize(
    "args",
    [
        ("--spark", "w3"),
        ("--spark-1024", "w3"),
        ("--spark", "bf16", "--bf16-prefill", "fused"),
        ("--spark-1024", "bf16", "--bf16-prefill", "staged"),
        ("--rust-32k",),
    ],
)
def test_delta_panels(monkeypatch, args):
    default = parse(monkeypatch, *args)
    inline = parse(monkeypatch, *args, "--inline-decay")
    panels = parse(monkeypatch, *args, "--delta-panels")
    assert not default["delta_panels"] and not default["inline_decay"]
    assert inline == dict(default, inline_decay=True, fused_delta_prepare=True)
    assert panels == dict(inline, delta_panels=True)
    assert panels == parse(monkeypatch, *args, "--inline-decay", "--delta-panels")


@pytest.mark.parametrize("profile", ["bf16", "w3"])
def test_prefix_barrier(monkeypatch, profile):
    assert not parse(monkeypatch, "--spark-1024", profile)["fast_preflight"]
    for options in (
        ("--spark-1024", profile),
        ("--spark", profile, "--linked-commit", "--device-preflight"),
    ):
        args = parse(monkeypatch, *options, "--fast-preflight")
        assert (
            args["fast_preflight"]
            and args["linked_commit"]
            and args["device_preflight"]
        )
    for options in (
        (),
        ("--spark", profile),
        ("--spark", profile, "--device-preflight"),
    ):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *options, "--fast-preflight")


@pytest.mark.parametrize("profile", ["w3", "bf16"])
def test_ranked_schedule(monkeypatch, profile):
    args = parse(monkeypatch, "--spark-1024", profile, "--ranked-jobs")
    plain = parse(monkeypatch, "--spark-1024", profile)
    assert not plain["ranked_jobs"]
    assert args == {**plain, "ranked_jobs": True}
    for opts in ((), ("--spark", profile)):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *opts, "--ranked-jobs")


@pytest.mark.parametrize(
    "flags",
    [
        ("--spark-1024", "w3"),
        ("--spark", "w3", "--cached", "weights.safetensors"),
        ("--spark-1024", "bf16", "--bf16-prefill", "staged"),
        ("--spark", "bf16", "--bf16-prefill", "fused"),
        ("--profile", "ring-mid", "--prompt-mixer"),
    ],
)
def test_joint_prompt_heads(monkeypatch, flags):
    plain = parse(monkeypatch, *flags)
    assert not plain["prompt_heads"] and plain["prompt_mixer"]
    assert plain["prompt_head_tiles"] is None
    for mode in ("rows64", "panels64"):
        assert parse(
            monkeypatch, *flags, "--prompt-heads", "--prompt-head-tiles", mode
        ) == {**plain, "prompt_heads": True, "prompt_head_tiles": mode}
    with pytest.raises(SystemExit):
        parse(monkeypatch, *flags, "--prompt-head-tiles", "rows64")
    assert parse(monkeypatch, *flags, "--prompt-heads") == {
        **plain,
        "prompt_heads": True,
    }


@pytest.mark.parametrize(
    "flags", [(), ("--spark-1024", "bf16"), ("--profile", "ring-mid")]
)
def test_heads_require_mixer(monkeypatch, capsys, flags):
    with pytest.raises(SystemExit):
        parse(monkeypatch, *flags, "--prompt-heads")
    assert "--prompt-heads requires" in capsys.readouterr().err


@pytest.mark.parametrize("profile", ["w3", "bf16"])
def test_expert_major(monkeypatch, profile):
    opts = ("--spark-1024", profile)
    plain = parse(monkeypatch, *opts)
    assert not plain["expert_major"] and not plain["ranked_jobs"]
    assert parse(monkeypatch, *opts, "--expert-major") == {
        **plain,
        "expert_major": True,
    }
    for flags in [(), ("--spark", profile), (*opts, "--ranked-jobs")]:
        with pytest.raises(SystemExit):
            parse(monkeypatch, *flags, "--expert-major")


@pytest.mark.parametrize(
    "flags",
    [
        ("--spark-1024", "w3"),
        ("--spark", "w3", "--cached", "weights.safetensors"),
        ("--spark-1024", "bf16", "--bf16-prefill", "staged"),
        ("--spark", "bf16", "--bf16-prefill", "fused"),
        ("--rust-32k", "--reuse-prefix", "--sparse-tail"),
    ],
)
def test_grouped_prompt_heads(monkeypatch, flags):
    plain = parse(monkeypatch, *flags)
    assert not plain["grouped_query_prefill"] and plain["sparse_values"]
    assert not plain["qsa_channel_blocks"]
    assert plain["qsa_prompt_tiles"] is None
    for mode in ("bands", "pairs", "auto", "values8", "adaptive8"):
        assert parse(
            monkeypatch, *flags, "--grouped-query-prefill", "--qsa-prompt-tiles", mode
        ) == {**plain, "grouped_query_prefill": True, "qsa_prompt_tiles": mode}
    assert parse(
        monkeypatch, *flags, "--grouped-query-prefill", "--qsa-channel-blocks"
    ) == {**plain, "grouped_query_prefill": True, "qsa_channel_blocks": True}
    assert parse(monkeypatch, *flags, "--grouped-query-prefill") == {
        **plain,
        "grouped_query_prefill": True,
    }


@pytest.mark.parametrize(
    "flags", [(), ("--spark-1024", "bf16"), ("--profile", "ring-mid")]
)
def test_grouped_require_sparse(monkeypatch, capsys, flags):
    with pytest.raises(SystemExit):
        parse(monkeypatch, *flags, "--grouped-query-prefill")
    assert "--grouped-query-prefill requires" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags",
    [
        ("--spark-1024", "bf16"),
        ("--spark-1024", "w3"),
        *(
            (
                "--spark",
                family,
                "--linked-shared",
                "--linked-rows",
                "fused",
                "--device-preflight",
                "--qsa-fixed",
                "4",
                "--cycle-width",
                width,
            )
            for width in ("256", "512")
            for family in ("bf16", "w3")
        ),
    ],
)
def test_expert_width(monkeypatch, flags):
    plain = parse(monkeypatch, *flags)
    assert not plain["expert_64"]
    assert parse(monkeypatch, *flags, "--expert-64") == {
        **plain,
        "expert_major": True,
        "expert_64": True,
    }


@pytest.mark.parametrize(
    "flags",
    [
        (),
        ("--spark", "bf16"),
        ("--spark", "w3"),
        ("--spark-1024", "bf16", "--ranked-jobs"),
        ("--spark-1024", "w3", "--ranked-jobs"),
    ],
)
def test_expert_width_rejected(monkeypatch, capsys, flags):
    with pytest.raises(SystemExit):
        parse(monkeypatch, *flags, "--expert-64")
    assert "--expert-" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags",
    [
        ("--spark", "w3"),
        ("--spark-1024", "w3", "--cached", "weights.safetensors"),
        ("--spark", "bf16", "--bf16-prefill", "staged"),
        (
            "--spark-1024",
            "bf16",
            "--bf16-prefill",
            "staged",
            "--delta-panels",
            "--prompt-heads",
            "--grouped-query-prefill",
        ),
    ],
)
def test_prompt_routes(monkeypatch, flags):
    base = parse(monkeypatch, *flags)
    assert not base["prompt_routes"]
    assert parse(monkeypatch, *flags, "--prompt-routes") == {
        **base,
        "prompt_routes": True,
    }


@pytest.mark.parametrize(
    "flags",
    [(), ("--spark", "bf16"), ("--spark-1024", "bf16", "--bf16-prefill", "fused")],
)
def test_bad_prompt_routes(monkeypatch, capsys, flags):
    with pytest.raises(SystemExit):
        parse(monkeypatch, *flags, "--prompt-routes")
    assert "--prompt-routes requires" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags", [("--spark", "w3"), ("--spark-1024", "bf16", "--bf16-prefill", "staged")]
)
def test_prompt_route_graphs(monkeypatch, capsys, flags):
    args = parse(
        monkeypatch,
        *flags,
        "--prompt-routes",
        "--prefill-graph",
        "38",
        "--prefill-graph",
        "255",
        "--prefill-graph",
        "256",
        "--prefill-graph",
        "2048",
    )
    assert args["prefill_graph"] == [38, 255, 256, 2048]
    for n in (12, 2049):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *flags, "--prompt-routes", "--prefill-graph", str(n))
        assert "13..2048" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        parse(monkeypatch, *flags, "--prefill-graph", "38")


def test_blocked_qsa_requires_grouped(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--spark-1024", "w3", "--qsa-channel-blocks")
    assert "--qsa-channel-blocks requires" in capsys.readouterr().err


@pytest.mark.parametrize(
    "flags",
    [
        (),
        ("--spark-1024", "bf16"),
        ("--spark-1024", "w3"),
        ("--spark", "bf16"),
        ("--spark", "w3"),
    ],
)
def test_delta_head_order(monkeypatch, flags):
    args = parse(monkeypatch, *flags, "--delta-head-order")
    assert args["rust_scan"] and args["delta_head_order"]
    assert not parse(monkeypatch, *flags)["delta_head_order"]


@pytest.mark.parametrize(
    "more,reason",
    [((), "requires"), (("--grouped-query-prefill", "--qsa-channel-blocks"), "Choose")],
)
def test_prompt_tile_conflicts(monkeypatch, capsys, more, reason):
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--spark-1024", "w3", "--qsa-prompt-tiles", "auto", *more)
    msg = capsys.readouterr().err
    assert "--qsa-prompt-tiles" in msg and reason in msg


def test_bf16_tile_vectors(monkeypatch):
    for flags in (
        ("--spark-1024", "bf16"),
        *(
            (
                "--spark",
                "bf16",
                "--linked-shared",
                "--linked-rows",
                "fused",
                "--device-preflight",
                "--qsa-fixed",
                "4",
                "--cycle-width",
                w,
            )
            for w in ("256", "512")
        ),
    ):
        default = parse(monkeypatch, *flags)
        assert not default["bf16_tile_vectors"]
        for extra in ((), ("--ranked-jobs",)):
            assert parse(monkeypatch, *flags, "--bf16-tile-vectors", *extra) == {
                **default,
                "bf16_tile_vectors": True,
                "ranked_jobs": True,
            }
    for flags in (
        (),
        ("--spark-1024", "w3"),
        ("--spark", "bf16"),
        ("--spark-1024", "bf16", "--expert-major"),
        ("--spark-1024", "bf16", "--expert-64"),
    ):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *flags, "--bf16-tile-vectors")


def test_bf16_panel(monkeypatch):
    for label in ("--spark", "--spark-1024"):
        baseline = parse(monkeypatch, label, "bf16")
        assert baseline["bf16_panel"] == "standard"
        for layout in ("compact", "prepared"):
            assert parse(monkeypatch, label, "bf16", "--bf16-panel", layout) == {
                **baseline,
                "bf16_panel": layout,
            }
            with pytest.raises(SystemExit):
                parse(monkeypatch, label, "w3", "--bf16-panel", layout)
    for flags in (
        ("--bf16-panel", "compact"),
        ("--spark", "bf16", "--bf16-panel", "unknown"),
    ):
        with pytest.raises(SystemExit):
            parse(monkeypatch, *flags)


def test_prepared_int8(monkeypatch):
    for name in ("--spark", "--spark-1024"):
        current = parse(monkeypatch, name, "w3")
        assert not current["prepare_int8"] and current["linked_layout"] == "quad"
        assert parse(monkeypatch, name, "w3", "--prepare-int8") == {
            **current,
            "prepare_int8": True,
        }
        with pytest.raises(SystemExit):
            parse(monkeypatch, name, "bf16", "--prepare-int8")
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--prepare-int8")


def test_prepare_vocab(monkeypatch):
    for name in ("--spark", "--spark-1024"):
        for profile in ("w3", "bf16"):
            current = parse(monkeypatch, name, profile)
            assert not current["prepare_vocab"]
            assert parse(monkeypatch, name, profile, "--prepare-vocab") == {
                **current,
                "prepare_vocab": True,
            }
            extra = (
                ("--prepare-int8",) if profile == "w3" else ("--bf16-panel", "prepared")
            )
            assert parse(monkeypatch, name, profile, "--prepare-vocab", *extra)[
                "prepare_vocab"
            ]
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--prepare-vocab")


@pytest.mark.parametrize("variant", ["--spark", "--spark-1024"])
@pytest.mark.parametrize(
    "mode,extra", [("bf16", ("--bf16-prefill", "staged")), ("w3", ())]
)
@pytest.mark.parametrize("width", [64, 96, 128])
def test_prompt_rows(monkeypatch, variant, mode, extra, width):
    flags = variant, mode, *extra, "--prompt-routes", "--jsonl"
    default = parse(monkeypatch, *flags)
    assert default["prompt_rows"] is None
    actual = parse(monkeypatch, *flags, "--prompt-rows", str(width))
    assert actual == default | {"prompt_rows": width}


@pytest.mark.parametrize(
    "flags",
    [(), ("--spark", "bf16"), ("--spark-1024", "bf16", "--bf16-prefill", "fused")],
)
def test_prompt_rows_validation(monkeypatch, flags, capsys):
    with pytest.raises(SystemExit):
        parse(monkeypatch, *flags, "--prompt-rows", "128")
    assert "--prompt-rows requires" in capsys.readouterr().err


@pytest.mark.parametrize("mode,kind", [("w3", "w3"), ("bf16", "exp")])
@pytest.mark.parametrize("width", [64, 96, 128])
def test_prompt_rows_counters(mode, kind, width):
    count = generate._prompt_projection_stats
    name = "fused_long" if width == 64 else f"rows{width}"
    hits = [f"{kind}_{name}_{part}" for part in ("up", "down")] * 40
    for n in (8192, 32768):
        assert count(hits, n, mode, width) == {
            "prompt_rows_requested": width,
            "prompt_rows_layers": 40,
        }
        for wrong in ([], hits[1:], hits + hits[:1], hits + ["exp_rows96_up"]):
            with pytest.raises(RuntimeError):
                count(wrong, n, mode, width)
    for n in (1, 2048, 8154, 8191):
        assert (
            count([f"{kind}_fused_long_up"], n, mode, width)["prompt_rows_layers"] == 0
        )
        with pytest.raises(RuntimeError):
            count(["w3_rows96_down"], n, mode, width)


@pytest.mark.parametrize("width", [None, 64, 96, 128])
def test_prompt_projections_reset(width):
    from contextlib import contextmanager
    from types import SimpleNamespace

    calls = []

    @contextmanager
    def enter(up, down):
        calls.append((up, down))
        try:
            yield
        finally:
            calls.pop()

    api = SimpleNamespace(front=SimpleNamespace(_projection_rows=enter))
    for n in (1, 8191, 8192, 32768):
        with (
            pytest.raises(RuntimeError, match="abort"),
            generate._prompt_projections(api, n, width),
        ):
            assert calls == (
                [(width, width)] if width in (96, 128) and n >= 8192 else []
            )
            raise RuntimeError("abort")
        assert not calls


@pytest.mark.parametrize(
    "mode,more", [("bf16", ()), ("w3", ()), ("w3", ("--cached", "x.safetensors"))]
)
@pytest.mark.parametrize(
    "layout",
    [(), ("--prompt-head-tiles", "panels64"), ("--prompt-head-tiles", "rows64")],
)
def test_spark_long(monkeypatch, mode, more, layout):
    extra = ("--bf16-prefill", "staged") if mode == "bf16" else ()
    plain = parse(monkeypatch, "--spark-1024", mode, *more, *extra)
    assert not plain["prompt_rows"] and plain["qsa_prompt_tiles"] is None
    flags = (
        "--grouped-query-prefill",
        "--prompt-heads",
        "--delta-panels",
        "--qsa-prompt-tiles",
        "values8",
        "--delta-head-order",
        "--prompt-rows",
        "128",
    )
    actual = parse(monkeypatch, "--spark-long", mode, *more, *layout)
    assert actual == parse(
        monkeypatch, "--spark-1024", mode, *more, *extra, *flags, *layout
    )
    assert actual["cycle_width"] == 1024 and actual["prompt_rows"] == 128
    assert actual["bf16_prefill"] == ("staged" if mode == "bf16" else None)


@pytest.mark.parametrize(
    "conflict",
    [
        ("--spark", "bf16"),
        ("--spark-1024", "bf16"),
        ("--bf16-prefill", "fused"),
        ("--prompt-rows", "96"),
        ("--qsa-prompt-tiles", "auto"),
        ("--qsa-channel-blocks",),
        ("--cached", "lossy.safetensors"),
        ("--cycle-width", "64"),
        ("--reuse-prefix",),
    ],
)
def test_long_conflicts(monkeypatch, conflict):
    with pytest.raises(SystemExit):
        parse(monkeypatch, "--spark-long", "bf16", *conflict)
