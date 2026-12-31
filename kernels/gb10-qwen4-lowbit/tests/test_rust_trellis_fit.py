"""CLI coverage without GPU allocation or a local Qwen4 checkpoint."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import evidence as ev
import generate
import trellis_fit_check as audit


@pytest.mark.parametrize(
    "opts",
    [
        [],
        ["--profile", "trellis-3"],
        ["--profile", "expert35"],
        ["--profile", "channel4"],
        ["--profile", "lossless-plus"],
        ["--cached", "model.safetensors"],
        ["--profile", "trellis-fit3", "--rust-expert-fit"],
    ],
)
def test_cli_rejects_foreign_profiles(monkeypatch, capsys, opts):
    monkeypatch.setattr(
        sys, "argv", ["generate.py", "root", "--rust-trellis-fit", *opts, "x"]
    )
    with pytest.raises(SystemExit) as exc:
        generate.main()
    assert exc.value.code == 2
    message = (
        "to build" if "--rust-expert-fit" in opts else "--rust-trellis-fit to convert"
    )
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("profile", sorted(generate.TRELLIS_FIT))
@pytest.mark.parametrize("cold", [False, True])
def test_only_convert(profile, cold, tmp_path):
    config = SimpleNamespace(
        profile=profile,
        root=tmp_path,
        records=ev.OUT,
        cached=None,
        save_cache=tmp_path / "pack",
        rust_trellis_fit=True,
    )
    opts, _ = generate.layout(profile, ev.OUT)
    active = []
    writes = []

    @contextmanager
    def count(stats):
        active.append(stats)
        try:
            yield stats
        finally:
            active.pop()

    def convert(root, **kwargs):
        assert len(active) == 3 and root == tmp_path and kwargs == opts
        return "model"

    def save(model, path):
        assert not active and model == "model"
        writes.append(path)

    signed = opts.get("signed_scales", False)
    mode = "cyc" if opts.get("cyclic") else "exp"
    parts = [b for pair in opts["bits"] for b in pair]
    paths = {}
    panels = {}
    for bits in set(parts):
        batches = 32 * parts.count(bits)
        n = batches * (8 if signed else 2) + 16 * cold
        paths[f"survivor_{mode}{bits}"] = panels[f"panel_fit{bits}"] = n
        if signed:
            panels[f"panel_rank{bits}"] = 4 * batches
    ple = opts["ple_bits"]
    key = "trellis2" if ple == 2 else "trellis"
    pos = 640 + cold
    neg = 640 * int(signed) + cold
    tables = {key + "_first": pos + neg, key + "_pos": pos}
    if neg:
        tables[key + "_neg"] = neg
    paths[f"survivor_ple{ple}"] = 2 * (pos + neg) + 4 * int(ple == 3 and cold)
    api = SimpleNamespace(
        rust_viterbi=lambda: count(paths),
        rust_panel_fit=lambda: count(panels),
        rust_ple_fit=lambda: count(tables),
        load_quantized=convert,
        save_cache=save,
    )
    assert generate.prepare(api, config) == "model"
    assert config.trellis_fit_calls == {**paths, **panels, **tables}
    if profile == audit.PROFILE and cold:
        assert config.trellis_fit_calls == audit.expected(opts, "B")
    for stats in (paths, panels, tables):
        for key in stats:
            stats[key] -= 1
            with pytest.raises(RuntimeError, match="Incomplete"):
                generate.prepare(api, config)
            stats[key] += 1
    for bad in ({"cached": "model"}, {"profile": "open"}, {"rust_trellis_fit": 1}):
        with pytest.raises(ValueError, match="rust-trellis-fit"):
            generate.prepare(api, SimpleNamespace(**(vars(config) | bad)))
    with pytest.raises(ValueError, match="group-128"):
        generate._trellis_build(api, config, dict(opts, group=64))
    assert not active and writes == [config.save_cache]


def test_default_is_unmodified(tmp_path):
    args = SimpleNamespace(
        profile="trellis-fit3",
        root=tmp_path,
        records=ev.OUT,
        cached=None,
        save_cache=None,
    )
    api = SimpleNamespace(load_quantized=lambda root, **opts: opts)
    assert generate.prepare(api, args) == generate.layout(args.profile, ev.OUT)[0]
    assert not hasattr(args, "trellis_fit_calls")
