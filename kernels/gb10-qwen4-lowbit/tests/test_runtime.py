"""CPU checks for streamed audits and explicit decoder mode selection."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import accuracy
import generate
import wiki_trace


@pytest.mark.parametrize("n", (103, 8191, 65536, 131072, 131073))
def test_entire_bf16_domain_across_hash_boundaries(n):
    # All 65536 raw codes including nonfinite values, subnormals and signed zero.
    raw = torch.arange(65536).short().view(torch.bfloat16).view(256, 256)
    buffer = torch.empty(n, dtype=torch.uint8)
    for x in (raw, raw.T, raw[1:, 3:].float()):
        expected = accuracy.checksum(x)
        assert wiki_trace.digest(x, buffer) == expected
    raw.view(torch.int16)[-1, -1] = 0
    assert wiki_trace.digest(raw, buffer) == accuracy.checksum(raw)


def config(mode="auto", **options):
    args = {
        "engine": mode,
        "root": Path("target"),
        "mtp": None,
        "dflash": None,
        "dflash_depth": None,
        "adaptive": False,
        "capacity": 2048,
    }
    return SimpleNamespace(**(args | options))


def kernel():
    api = Mock()
    api.dense.INT8_MODES = ("int8", "mixer", "hybrid", "recurrent")
    return api


@pytest.mark.parametrize("dense", ("extended", "mixer", "int8", "hybrid", "recurrent"))
def test_prepare_before_draft(dense):
    model = SimpleNamespace(_gb10_dense=dense)
    api = kernel()
    assert generate.options(api, model, config()) == {
        "accelerated": True,
        "draft": None,
        "capacity": 2048,
    }
    api.prepare_.assert_called_once_with(model)
    api.interleave_.assert_not_called()
    api.load_mtp.assert_not_called()
    api.load_dflash.assert_not_called()

    api = kernel()
    kw = generate.options(api, model, config(mtp=2))
    api.load_mtp.assert_called_once_with(Path("target"), depth=2)
    assert kw["draft"] is api.load_mtp.return_value

    api = kernel()
    kw = generate.options(api, model, config(mtp="auto"))
    api.load_mtp.assert_called_once_with(Path("target"), depth=5, adaptive=True)
    assert kw["draft"] is api.load_mtp.return_value

    api = kernel()
    kw = generate.options(api, model, config(dflash=Path("weights"), adaptive=True))
    api.load_dflash.assert_called_once_with(
        Path("target"), Path("weights"), depth=7, adaptive=True
    )
    assert kw["draft"] is api.load_dflash.return_value

    api = kernel()
    assert generate.options(api, model, config("classic")) == {
        "accelerated": False,
        "draft": None,
        "capacity": 2048,
    }
    api.prepare_.assert_not_called()
    api.interleave_.assert_called_once_with(model)


@pytest.mark.parametrize("dense", (None, "head", "delta", "all"))
def test_incomplete_projections_cannot_draft(dense):
    model = SimpleNamespace(_gb10_dense=dense)
    api = kernel()
    with pytest.raises(ValueError):
        generate.options(api, model, config("stream"))
    with pytest.raises(ValueError):
        generate.options(api, model, config(mtp=1))
    with pytest.raises(ValueError):
        generate.options(api, model, config(dflash=Path("weights")))
    api.prepare_.assert_not_called()
    api.interleave_.assert_not_called()
    api.load_mtp.assert_not_called()
    api.load_dflash.assert_not_called()
    assert not generate.options(api, model, config())["accelerated"]
    api.interleave_.assert_called_once_with(model)


def test_external_draft_package(monkeypatch):
    local = Mock(side_effect=AssertionError("Unexpected local loader"))
    monkeypatch.setattr(generate, "package", local)
    get = Mock()
    api = kernel()
    target = SimpleNamespace(_gb10_dense="extended")
    generate.options(api, target, config(mtp="wide", rust_draft=True), loader=get)
    get.assert_called_once_with("gb10-binary-draft")
    local.assert_not_called()
    api.load_mtp.assert_called_once_with(
        Path("target"), binary=get.return_value, depth=7, adaptive=True
    )


@pytest.mark.parametrize("mtp", [1, 2, 3, "auto", "wide"])
def test_binary_proposals(monkeypatch, mtp):
    pkg = Mock()
    monkeypatch.setattr(generate, "package", pkg)
    api = kernel()
    target = SimpleNamespace(_gb10_dense="extended")
    kw = generate.options(api, target, config(mtp=mtp, rust_draft=True))
    pkg.assert_called_once_with("gb10-binary-draft")
    if mtp in ("auto", "wide"):
        extra = {"depth": 7 if mtp == "wide" else 5, "adaptive": True}
    else:
        extra = {"depth": mtp}
    api.load_mtp.assert_called_once_with(
        Path("target"), binary=pkg.return_value, **extra
    )
    assert kw["draft"] is api.load_mtp.return_value
    api.load_dflash.assert_not_called()
    pkg.reset_mock()
    with pytest.raises(ValueError, match="require MTP"):
        generate.options(api, target, config(rust_draft=True))
    pkg.assert_not_called()


@pytest.mark.parametrize(
    "bits,binary", ((4, True), (8, True), (None, True), (4, False), (8, False))
)
def test_rust_dflash(monkeypatch, bits, binary):
    package = Mock()
    monkeypatch.setattr(generate, "package", package)
    api = kernel()
    target = SimpleNamespace(_gb10_dense="extended")
    cfg = config(
        dflash=Path("draft"), adaptive=True, dflash_bits=bits, rust_draft=binary
    )
    opts = generate.options(api, target, cfg)
    package.assert_called_once_with("gb10-binary-draft")
    api.load_dflash.assert_called_once_with(
        Path("target"),
        Path("draft"),
        depth=7,
        adaptive=True,
        rust=package.return_value,
        block_bits=bits,
        binary=binary,
    )
    api.load_mtp.assert_not_called()
    assert opts["draft"] is api.load_dflash.return_value
    for other in [
        config(dflash_bits=4),
        config(mtp=2, dflash_bits=8),
        config(dflash=Path("draft"), dflash_bits=3),
    ]:
        with pytest.raises(ValueError, match="require DFlash2"):
            generate.options(api, target, other)


def test_extended_capacity():
    model = SimpleNamespace(_gb10_dense="extended")
    assert (
        generate.options(kernel(), model, config(capacity=32768))["capacity"] == 32768
    )
    with pytest.raises(ValueError):
        generate.options(kernel(), model, config("classic", capacity=4096))


def test_synchronous_event_times():
    rows = list(
        generate.group_records(
            4,
            12,
            [torch.ones(1, 3), torch.ones(1, 2)],
            [[248044], [9, 8, 248046]],
            [1_000_000, 3_000_000, 6_000_000],
            0,
            8_000_000,
        )
    )
    assert rows[0]["batch_size"] == 2 and rows[0]["request_index"] == 12
    assert rows[1]["batch_index"] == 4 and rows[1]["slot"] == 1
    assert rows[0]["prompt_tokens"] == 3 and rows[1]["prompt_tokens"] == 2
    assert rows[0]["decode_tok_s"] is None
    assert rows[1]["decode_tok_s"] == 400
    assert [r["finished_seconds"] for r in rows] == [0.001, 0.006]
    for row in rows:
        assert row["batch_tokens"] == 4 and row["batch_tok_s"] == 500
        assert (
            row["ttft_seconds"] == 0.001
            and row["total_seconds"] == 0.008
            and row["eos"]
        )


@pytest.mark.parametrize(
    "times", ([1, 2], [1, 1, 2], [1, 3, 2], [-2, 1, 2], [2, 3, 5], [])
)
def test_incomplete_batch_timing(times):
    with pytest.raises(RuntimeError):
        list(generate.group_records(0, 0, [torch.ones(1, 1)], [[4, 5, 6]], times, 0, 4))


def test_cli_incompatible_groups():
    generate.grouped_conditions(config(batch_size=1, mtp=2))
    generate.grouped_conditions(config(batch_size=8))
    for width in (64, 65, 97, 128):
        generate.grouped_conditions(config(batch_size=width, rust_experts=True))
    for opt in [
        config(batch_size=17),
        config(batch_size=128),
        config(batch_size=32, rust_experts=True, capacity=4096),
    ]:
        with pytest.raises(ValueError, match="17..128 prompts"):
            generate.grouped_conditions(opt)
    for args in (config(mtp=2), config(dflash="path"), config("classic")):
        args.batch_size = 2
        with pytest.raises(ValueError):
            generate.grouped_conditions(args)


def test_expert_mode():
    model = SimpleNamespace(_gb10_dense="extended")
    api = kernel()
    generate.options(api, model, config(rust_experts=True, profile="lossless-plus"))
    api.prepare_.assert_called_once_with(model, rust_experts=True)
    for engine, profile in (("classic", "lossless-plus"), ("stream", "compact-fast")):
        with pytest.raises(ValueError, match="lossless-plus"):
            generate.options(
                kernel(), model, config(engine, rust_experts=True, profile=profile)
            )


@pytest.mark.parametrize("bits", [(8, 4), [4, 4], (8, 8), (4, 8)])
@pytest.mark.parametrize("choice,depth", [("auto", 5), ("wide", 7)])
def test_packed_mtp(monkeypatch, bits, choice, depth):
    api = kernel()
    target = SimpleNamespace(_gb10_dense="extended")
    mod = object()
    monkeypatch.setattr(generate, "package", lambda name: mod)
    actual = generate.options(
        api, target, config(mtp=choice, rust_draft=True, mtp_bits=bits)
    )
    api.prepare_.assert_called_once_with(target)
    api.load_mtp.assert_called_once_with(
        Path("target"),
        depth=depth,
        adaptive=True,
        binary=mod,
        projection_bits=tuple(bits),
    )
    assert actual["draft"] is api.load_mtp.return_value


@pytest.mark.parametrize(
    "params",
    [
        {"mtp": 2, "mtp_bits": [4, 8]},
        {"rust_draft": True, "mtp_bits": [4, 8], "dflash": Path("draft")},
        {"rust_draft": True, "mtp_bits": [8], "mtp": "auto"},
        {"rust_draft": True, "mtp_bits": 4, "mtp": 1},
        {"rust_draft": True, "mtp_bits": (8, True), "mtp": 1},
        {"rust_draft": True, "mtp_bits": (2, 4), "mtp": 3},
    ],
)
def test_incompatible_mtp_mode(params):
    api = kernel()
    target = SimpleNamespace(_gb10_dense="extended")
    with pytest.raises(ValueError, match="Packed MTP"):
        generate.options(api, target, config(**params))
    api.prepare_.assert_not_called()


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        ([], (False, 5)),
        (["--screen-head"], (True, 5)),
        (["--screen-bits", "4"], (True, 4)),
        (["--screen-bits", "5"], (True, 5)),
        (["--screen-bits", "4", "--profile", "channel4"], (True, 4)),
        (["--screen-bits", "4", "--cached", "private.w4"], (True, 4)),
        (["--native-head", "--cached", "w4"], (True, 4)),
        (["--native-head", "--profile", "channel4"], (True, 4)),
        (["--screen-head", "--screen-bits", "4"], (True, 4)),
    ],
)
def test_screen_cli(monkeypatch, flags, expected):
    api = Mock()

    class StopHere(Exception):
        pass

    api.decoder.side_effect = StopHere
    monkeypatch.setattr(sys, "argv", ["generate.py", "dummy", *flags, "prompt"])
    monkeypatch.setattr(generate, "AutoTokenizer", Mock())
    monkeypatch.setattr(
        generate, "encode", lambda *a: torch.ones(1, 4, dtype=torch.long)
    )
    monkeypatch.setattr(generate, "package", lambda n: api)
    monkeypatch.setattr(generate, "prepare", Mock())

    def options(*args, loader):
        assert loader is generate.package
        return {"draft": None}

    monkeypatch.setattr(generate, "options", options)
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    with pytest.raises(StopHere):
        generate.main()
    config = api.decoder.call_args.kwargs
    assert (config["screen_head"], config["screen_bits"]) == expected
    assert config.get("native_head", False) is ("--native-head" in flags)


@pytest.mark.parametrize(
    "flags",
    [
        ["--screen-bits", "0"],
        ["--screen-bits", "6"],
        ["--screen-bits", "4", "--engine", "classic"],
        ["--screen-bits", "4", "--profile", "compact-fast"],
        ["--screen-bits", "5", "--profile", "channel4"],
        ["--screen-head", "--cached", "private.w4"],
        ["--native-head"],
        ["--native-head", "--profile", "channel4", "--screen-bits", "5"],
        ["--native-head", "--cached", "path", "--rust-screen"],
        ["--native-head", "--profile", "lossless-plus"],
    ],
)
def test_invalid_screen(monkeypatch, flags):
    monkeypatch.setattr(sys, "argv", ["generate.py", "dummy", *flags, "prompt"])
    with pytest.raises(SystemExit) as error:
        generate.main()
    assert error.value.code == 2


@pytest.mark.parametrize("experts", [False, True])
def test_qkv_mode(experts):
    api = kernel()
    model = SimpleNamespace(_gb10_dense="extended")
    args = config(rust_qkv=True, profile="lossless-plus", rust_experts=experts)
    generate.options(api, model, args)
    expected = {"rust_qkv": True}
    if experts:
        expected["rust_experts"] = True
    api.prepare_.assert_called_once_with(model, **expected)
    for engine, profile in (("classic", "lossless-plus"), ("stream", "compact-fast")):
        with pytest.raises(ValueError, match="lossless-plus"):
            generate.options(
                kernel(), model, config(engine, rust_qkv=True, profile=profile)
            )


def test_rust_mtp7_matches_explicit_flags(monkeypatch):
    class StopHere(Exception):
        pass

    model = SimpleNamespace(_gb10_dense="extended")
    api = kernel()
    api.decoder.side_effect = StopHere
    monkeypatch.setattr(generate, "AutoTokenizer", Mock())
    monkeypatch.setattr(
        generate, "encode", lambda *a: torch.ones(1, 4, dtype=torch.long)
    )
    monkeypatch.setattr(generate, "package", lambda name: api)
    monkeypatch.setattr(generate, "prepare", Mock(return_value=model))
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)

    def setup(*flags):
        api.reset_mock()
        argv = ["generate.py", "dummy", "prompt", "--thinking", *flags]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(StopHere):
            generate.main()
        args = generate.prepare.call_args.args[1]
        assert args.thinking and args.prompts == ["prompt"]
        assert args.profile == "lossless-plus"
        return (
            vars(args),
            api.prepare_.call_args,
            api.load_mtp.call_args,
            api.decoder.call_args,
        )

    expected = setup(
        "--mtp-wide",
        "--rust-draft",
        "--mtp-bits",
        "8",
        "4",
        "--rust-experts",
        "--rust-qkv",
        "--rust-gate-kv",
        "--screen-bits",
        "4",
        "--retain-prefill",
    )
    assert setup("--rust-mtp7") == expected
    assert setup("--rust-mtp7", "--screen-head", "--mtp-bits", "8", "4") == expected
    projected, packed, same_draft, same_decoder = setup(
        "--rust-mtp7", "--rust-attn-proj"
    )
    assert projected["rust_attn_proj"] and projected["rust_qkv"]
    assert packed.kwargs == {
        "rust_qkv": True,
        "rust_experts": True,
        "rust_attn_proj": True,
    }
    assert (same_draft, same_decoder) == expected[2:]
    assert setup("--rust-attn-proj")[1].kwargs == {
        "rust_qkv": True,
        "rust_attn_proj": True,
    }
    joined, bindings, proposal, engine = setup("--rust-mtp7", "--rust-paired-experts")
    assert joined["rust_experts"] and joined["rust_paired_experts"]
    assert bindings.kwargs == {**expected[1].kwargs, "rust_paired_experts": True}
    assert (proposal, engine) == expected[2:]
    assert setup("--rust-paired-experts")[1].kwargs == {
        "rust_experts": True,
        "rust_paired_experts": True,
    }
    args, vector, proposal, engine = setup(
        "--rust-mtp7", "--rust-vector-attn", "--rust-vector-experts"
    )
    assert args["rust_paired_experts"] and args["rust_attn_proj"]
    assert vector.kwargs == {
        **packed.kwargs,
        "rust_vector_attn": True,
        "rust_paired_experts": True,
        "rust_vector_experts": True,
    }
    assert (proposal, engine) == expected[2:]
    assert setup("--rust-vector-attn")[1].kwargs == {
        "rust_qkv": True,
        "rust_attn_proj": True,
        "rust_vector_attn": True,
    }
    assert setup("--rust-vector-experts")[1].kwargs == {
        "rust_experts": True,
        "rust_paired_experts": True,
        "rust_vector_experts": True,
    }
    _, target, draft, decoder = expected
    assert target.kwargs == {"rust_experts": True, "rust_qkv": True}
    assert draft.kwargs["depth"] == 7 and draft.kwargs["projection_bits"] == (8, 4)
    assert decoder.kwargs["rust_gate_kv"] and decoder.kwargs["retain_prefill"]
    assert decoder.kwargs["screen_head"] and decoder.kwargs["screen_bits"] == 4


@pytest.mark.parametrize(
    "flags",
    [
        ["--profile", "compact-fast"],
        ["--cached", "lossy.safetensors"],
        ["--engine", "classic"],
        ["--mtp", "2"],
        ["--mtp-auto"],
        ["--mtp-wide"],
        ["--dflash", "weights"],
        ["--mtp-bits", "4", "4"],
        ["--screen-bits", "5"],
        ["--batch-size", "2"],
    ],
)
def test_rust_mtp7_rejects_conflicts_before_loading(monkeypatch, flags):
    monkeypatch.setattr(
        sys, "argv", ["generate.py", "dummy", "--rust-mtp7", *flags, "prompt"]
    )
    with pytest.raises(SystemExit) as error:
        generate.main()
    assert error.value.code == 2


@pytest.mark.parametrize(
    "flags",
    [
        ["--engine", "classic"],
        ["--profile", "compact-fast"],
        ["--cached", "wrong.safetensors"],
    ],
)
@pytest.mark.parametrize(
    "flag", ["--rust-paired-experts", "--rust-vector-attn", "--rust-vector-experts"]
)
def test_paired_experts_reject_non_stream_or_lossy(monkeypatch, flags, flag):
    monkeypatch.setattr(sys, "argv", ["generate.py", "local", flag, *flags, "prompt"])
    with pytest.raises(SystemExit) as error:
        generate.main()
    assert error.value.code == 2


@pytest.mark.parametrize(
    "scheme,bits,expected", [("h16", 3, True), ("h16", 2, False), ("e4", 3, False)]
)
def test_h16_engine_by_cache(scheme, bits, expected):
    model = torch.nn.ModuleList(torch.nn.Module() for _ in range(80))
    model._gb10_dense = "hybrid"
    for w in model:
        w.scheme = scheme
        w.bits = bits
    api = kernel()
    options = generate.options(api, model, config())
    assert options["accelerated"] == expected
    if expected:
        api.prepare_.assert_called_once_with(model, rust_h16=True)
        api = kernel()
        generate.options(api, model, config("classic"))
        api.interleave_.assert_called_once_with(model)
        api.interleave_h16_.assert_not_called()
        generate.options(api, model, config("classic", rust_h16=True))
        api.interleave_h16_.assert_called_once_with(model)
        opt = kernel()
        generate.options(opt, model, config(h16_table=True))
        opt.prepare_.assert_called_once_with(model, rust_h16=True, h16_table=True)
        opt = kernel()
        generate.options(opt, model, config("classic", h16_table=True))
        opt.interleave_h16_.assert_called_once_with(model, table=True)
        model[0].bits = 2
    else:
        api.prepare_.assert_not_called()
        api.interleave_.assert_called_once_with(model)
    with pytest.raises(ValueError, match="W3 H16"):
        generate.options(api, model, config(rust_h16=True))
    with pytest.raises(ValueError, match="W3 H16"):
        generate.options(api, model, config(h16_table=True))
    with pytest.raises(ValueError, match="classic"):
        generate.options(api, model, config("stream"))


@pytest.mark.parametrize("profile", ["lossless-plus", "ring-mid", "w4"])
def test_rust_h16_requires_valid_profile(monkeypatch, profile):
    monkeypatch.setattr(
        sys,
        "argv",
        ["generate.py", "dummy", "--rust-h16", "--profile", profile, "text"],
    )
    with pytest.raises(SystemExit, match="2"):
        generate.main()


def test_w3_gate_kv_preflight(monkeypatch):
    class StopHere(Exception):
        pass

    model = SimpleNamespace(_gb10_dense="extended")
    api = kernel()
    api.decoder.side_effect = StopHere
    monkeypatch.setattr(generate, "AutoTokenizer", Mock())
    monkeypatch.setattr(
        generate, "encode", lambda *a: torch.ones(1, 49, dtype=torch.long)
    )
    monkeypatch.setattr(generate, "package", lambda name: api)
    monkeypatch.setattr(generate, "prepare", Mock(return_value=model))
    monkeypatch.setattr(torch, "set_num_threads", lambda n: None)
    flags = [
        "generate.py",
        "dummy",
        "prompt",
        "--profile",
        "ring-mid",
        "--rust-w3",
        "--rust-gate-kv",
        "--rust-ple",
        "--retain-prefill",
        "--prefill-graph",
        "49",
        "--mtp-wide",
        "--rust-draft",
        "--mtp-bits",
        "8",
        "4",
    ]
    monkeypatch.setattr(sys, "argv", flags)
    with pytest.raises(StopHere):
        generate.main()
    assert api.decoder.call_args.kwargs["rust_gate_kv"]
    assert api.decoder.call_args.kwargs["rust_ple"]
    api.prepare_.assert_called_once_with(model, rust_w3=True)
    for extra in (["--rust-qkv"], ["--rust-experts"], ["--engine", "classic"]):
        monkeypatch.setattr(sys, "argv", flags + extra)
        with pytest.raises(SystemExit, match="2"):
            generate.main()


def test_rust_w3_stream_only():
    model = torch.nn.Module()
    model._gb10_dense = "hybrid"
    api = kernel()
    generate.options(api, model, config(rust_w3=True))
    api.prepare_.assert_called_once_with(model, rust_w3=True)
    with pytest.raises(ValueError, match="Rust W3 requires"):
        generate.options(kernel(), model, config("classic", rust_w3=True))

    model._gb10_h16_mask = (1,) * 40
    for i in range(40):
        layer = torch.nn.Module()
        layer.scheme = "h16"
        layer.bits = 3
        model.add_module(f"d{i}", layer)
    api = kernel()
    generate.options(api, model, config(rust_w3=True, h16_table=True))
    api.prepare_.assert_called_once_with(
        model, rust_w3=True, rust_h16=True, h16_table=True
    )


@pytest.mark.parametrize(
    "flags",
    [
        ["--profile", "lossless-plus"],
        ["--profile", "parity-h16"],
        ["--profile", "channel-4"],
        ["--profile", "ring-mid", "--engine", "classic"],
    ],
)
def test_rust_w3_profile(monkeypatch, flags):
    monkeypatch.setattr(
        sys, "argv", ["generate.py", "dummy", "--rust-w3", *flags, "text"]
    )
    with pytest.raises(SystemExit, match="2"):
        generate.main()


def test_rust_cyclic_stream_only():
    model = torch.nn.Module()
    model._gb10_dense = "hybrid"
    api = kernel()
    generate.options(api, model, config(rust_cyclic=True))
    api.prepare_.assert_called_once_with(model, rust_cyclic=True)
    with pytest.raises(ValueError, match="bare cyclic"):
        generate.options(kernel(), model, config("classic", rust_cyclic=True))
    with pytest.raises(ValueError, match="bare cyclic"):
        generate.options(kernel(), model, config(rust_cyclic=True, rust_w3=True))


@pytest.mark.parametrize(
    "flags",
    [
        ["--profile", "lossless-plus"],
        ["--profile", "parity-h16"],
        ["--profile", "signed-fit3"],
        ["--profile", "ring-fit3", "--engine", "classic"],
        ["--cached", "private", "--rust-w3"],
        ["--cached", "private", "--h16-table"],
    ],
)
def test_rust_cyclic_profile(monkeypatch, flags):
    monkeypatch.setattr(
        sys, "argv", ["generate.py", "dummy", "--rust-cyclic", *flags, "text"]
    )
    with pytest.raises(SystemExit, match="2"):
        generate.main()


@pytest.mark.parametrize(
    "bad",
    [
        ["--h16-table", "--profile", "parity-h16"],
        ["--profile", "ring-mid"],
        ["--profile", "lossless-plus"],
        ["--cached", "private", "--rust-cyclic"],
    ],
)
def test_shared_h16_arguments(monkeypatch, bad):
    monkeypatch.setattr(
        sys, "argv", ["generate.py", "dummy", "--h16-shared", *bad, "text"]
    )
    with pytest.raises(SystemExit, match="2"):
        generate.main()


@pytest.mark.parametrize("choice", ["auto", "wide"])
@pytest.mark.parametrize("n", [8192, 16384, 32768, 65536])
def test_draft_ko_prefix(monkeypatch, choice, n):
    api = kernel()
    monkeypatch.setattr(generate, "package", lambda name: object())
    generate.options(
        api,
        SimpleNamespace(_gb10_dense="extended"),
        config(mtp=choice, rust_draft=True, draft_ko_prefix=n),
    )
    assert api.load_mtp.call_args.kwargs["ko_prefix"] == n


@pytest.mark.parametrize(
    "params",
    [
        {"mtp": 3, "rust_draft": True},
        {"mtp": "wide"},
        {"mtp": "auto", "rust_draft": True, "draft_ko_prefix": 8192.0},
        {"mtp": "wide", "rust_draft": True, "draft_ko_prefix": 8191},
        {"rust_draft": True, "dflash": Path("draft")},
    ],
)
def test_bad_ko_prefix(params):
    api = kernel()
    with pytest.raises(ValueError, match="prefix"):
        generate.options(
            api,
            SimpleNamespace(_gb10_dense="extended"),
            config(**({"draft_ko_prefix": 8192} | params)),
        )
    api.prepare_.assert_not_called()


@pytest.mark.parametrize("choice", ["auto", "wide"])
@pytest.mark.parametrize("prefix", [None, 32768])
def test_shortlist(monkeypatch, choice, prefix):
    api = kernel()
    monkeypatch.setattr(generate, "package", lambda name: object())
    generate.options(
        api,
        SimpleNamespace(_gb10_dense="extended"),
        config(
            mtp=choice, rust_draft=True, rust_shortlist=True, draft_ko_prefix=prefix
        ),
    )
    assert api.load_mtp.call_args.kwargs["rust_shortlist"] is True
    assert api.load_mtp.call_args.kwargs.get("ko_prefix") == prefix


@pytest.mark.parametrize(
    "params",
    [
        {"mtp": 1, "rust_draft": True},
        {"mtp": "wide"},
        {"mtp": "auto", "rust_draft": True, "rust_shortlist": 1},
        {"rust_draft": True, "dflash": Path("draft")},
    ],
)
def test_invalid_shortlist(params):
    api = kernel()
    with pytest.raises(ValueError, match="shortlist"):
        generate.options(
            api,
            SimpleNamespace(_gb10_dense="extended"),
            config(**({"rust_shortlist": True} | params)),
        )
    api.prepare_.assert_not_called()


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"depth": 7, "adaptive": True},
        {"depth": 5, "adaptive": True, "binary": SimpleNamespace(BinaryDraft=object)},
        {"rust_shortlist": 0},
    ],
)
def test_missing_shortlist(kernel, params):
    with pytest.raises(ValueError, match="rust_shortlist"):
        kernel.load_mtp("unused", **({"rust_shortlist": True} | params))


@pytest.mark.parametrize("choice", ([0.33, 0.6], (0, 1), [0.6, 0.6]))
@pytest.mark.parametrize("rust", [True, False])
def test_thresholds(monkeypatch, choice, rust):
    api = kernel()
    monkeypatch.setattr(generate, "package", lambda name: object())
    generate.options(
        api,
        SimpleNamespace(_gb10_dense="extended"),
        config(mtp="wide", rust_draft=rust, rust_shortlist=rust, mtp_thresholds=choice),
    )
    assert api.load_mtp.call_args.kwargs["thresholds"] == tuple(choice)
    assert api.load_mtp.call_args.kwargs.get("rust_shortlist", False) is rust


@pytest.mark.parametrize(
    "choice",
    (
        (False, 1.0),
        (0.1, True),
        0.5,
        "45",
        [],
        [0.5],
        [0.2, 0.5, 0.6],
        [0.5, 1.01],
        [-0.1, 0.7],
        [0.7, 0.5],
        [float("nan"), 1],
        [0, float("nan")],
        [0, float("inf")],
    ),
)
def test_invalid_thresholds(kernel, choice):
    with pytest.raises(ValueError, match="thresholds"):
        kernel.load_mtp("unused", depth=7, adaptive=True, thresholds=choice)
    api = Mock()
    api.dense.INT8_MODES = ()
    with pytest.raises(ValueError, match="thresholds"):
        generate.options(
            api,
            SimpleNamespace(_gb10_dense="extended"),
            config(mtp="wide", mtp_thresholds=choice),
        )
    api.prepare_.assert_not_called()


@pytest.mark.parametrize(
    "params", [{"mtp": "auto"}, {"mtp": 2}, {}, {"dflash": Path("unused")}]
)
def test_thresholds_need_mtp7(params):
    api = kernel()
    with pytest.raises(ValueError, match="thresholds"):
        generate.options(
            api,
            SimpleNamespace(_gb10_dense="extended"),
            config(**params, mtp_thresholds=(0.33, 0.6)),
        )
    api.prepare_.assert_not_called()


def test_draft_tiers(monkeypatch):
    api = kernel()
    monkeypatch.setattr(generate, "package", lambda name: object())
    opts = {
        "mtp": "wide",
        "rust_draft": True,
        "rust_shortlist": True,
        "draft_ko_prefix": 65536,
        "draft_tiers": True,
    }
    generate.options(api, SimpleNamespace(_gb10_dense="extended"), config(**opts))
    assert api.load_mtp.call_args.kwargs["tiered"] is True
    for override in (
        {"mtp": "auto"},
        {"draft_ko_prefix": 32768},
        {"draft_tiers": 1},
        {"rust_shortlist": False},
    ):
        with pytest.raises(ValueError, match="tiers"):
            generate.options(
                api,
                SimpleNamespace(_gb10_dense="extended"),
                config(**(opts | override)),
            )
