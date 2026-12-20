"""Run table and packet checks on CPU without model weights or generated answers."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def api(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(root)
    monkeypatch.syspath_prepend(root / "torch-ext")
    from gb10_qwen4_lowbit import signed_tables

    return signed_tables


@pytest.mark.parametrize("profile", ["sign31", "walsh84"])
def test_levels(api, profile):
    b = api.width(profile)
    levels = api.levels(profile, "cpu")
    assert levels.shape == (128, 1 << b) and levels.dtype == torch.bfloat16
    assert torch.equal(
        levels[::2].view(torch.int16) ^ -32768, levels[1::2].view(torch.int16)
    )
    if b == 2:
        for i in range(84, 128):
            assert torch.equal(levels[i], levels[i % 16])
    assert api.dictionary(profile, "cpu").shape == (512,)
    state = api.metadata(profile)
    assert api.parsed(state) == profile
    for bad in (
        state | {"format": "legacy"},
        state | {"layers": 40},
        {"profile": []},
        {},
    ):
        with pytest.raises(ValueError):
            api.parsed(bad)
    for j, shape in enumerate(api.checks.PROJECTIONS):
        w = api.empty(shape, profile)
        assert w.view().validate() == shape and w.low.is_meta
        assert (
            w.low.nbytes
            == ((260046848, 130023424) if b == 3 else (187904832, 93952416))[j]
        )


def test_packets(api):
    for count in range(32, 38):
        words = torch.zeros(2 * count + 4 * ((count + 4) // 5), dtype=torch.int32)
        tags = words[2 * count :].view(-1, 4)
        tags[0, -1] = 84**5 - 1 - 2**32
        shape = (1, 1, count * 32)
        assert api.valid_packets(words, shape)
        tags[0, -1] += 1
        assert not api.valid_packets(words, shape)
        tags[0, -1] = 0
        if count % 5:
            tags[-1, 0] = 84 ** (count % 5)
            assert not api.valid_packets(words, shape)
            tags[-1, 0] -= 1
            assert api.valid_packets(words, shape)


@pytest.mark.parametrize("profile", ["sign31", "walsh84"])
def test_driver(api, profile):
    import generate

    saved = []
    stub = SimpleNamespace(
        load_signed=lambda r, p: (r, p), save_cache=lambda *args: saved.append(args)
    )
    args = SimpleNamespace(
        profile=profile,
        engine="auto",
        batch_size=1,
        double_suffix=False,
        rust_cyclic=False,
        rust_w3=False,
        rust_h16=False,
        rust_mixed_decode=False,
        staged_prefill=False,
        root=Path("input"),
        save_cache=Path("private"),
        cached=None,
    )
    assert generate._packed_request(args)
    assert generate.prepare(stub, args) == (args.root, profile)
    assert saved == [((args.root, profile), args.save_cache)]
    for k, value in [
        ("batch_size", 2),
        ("engine", "classic"),
        ("double_suffix", True),
        ("rust_w3", True),
        ("staged_prefill", True),
    ]:
        with pytest.raises(ValueError):
            generate.prepare(stub, SimpleNamespace(**(vars(args) | {k: value})))


@pytest.mark.parametrize("profile", ["sign31", "walsh84"])
def test_gb10_words(gb10, profile):
    from importlib import import_module

    mod = import_module(gb10.__name__ + ".signed_tables")
    levels = mod.levels(profile, "cuda")
    packet = profile == "walsh84"
    enc = mod.lane_tables.Encoder(levels, sign128=True, walsh=packet)
    assert torch.equal(enc.table, mod.dictionary(profile, "cuda"))
    raw = enc.encode((torch.randn(1, 1024, 2048, device="cuda") * 0.02).bfloat16())
    a, b = enc.pack(raw, padded=True), enc.pack(raw, radix84=packet)
    if packet:
        assert mod.valid_packets(b.low, b.shape)
    for n in (1, 7, 16):
        x = torch.randn(n, 2048, dtype=torch.bfloat16, device="cuda")
        ids = torch.zeros(n, 8, dtype=torch.long, device="cuda")
        with mod.lane_tables.single_route_tables(packet):
            assert torch.equal(
                a.project(x, ids).view(torch.int16), b.project(x, ids).view(torch.int16)
            )


@pytest.mark.parametrize("profile", ["sign31", "walsh84"])
def test_integer_book(api, profile):
    import hashlib

    import signed_cache_check as oracle

    rows = (
        api.levels(profile, "cpu").view(torch.int16).int().bitwise_and(65535).tolist()
    )
    assert (
        oracle.book_hash(profile, rows)
        == hashlib.sha256(api.dictionary(profile, "cpu").numpy().tobytes()).hexdigest()
    )


@pytest.mark.parametrize("profile", ["sign31", "walsh84", None])
def test_cli_recipe(api, profile, monkeypatch):
    import sys

    import generate
    import signed_cache_check as oracle

    class Stop(Exception):
        pass

    def capture(package, args):
        generate._signed_request(args)
        assert args.profile == profile
        assert args.rust_int8 and args.rust_ple and args.rust_delta
        assert args.mtp == "wide" and args.wide_suffix and args.series_suffix
        assert args.rust_shortlist and args.retain_prefill and args.rust_draft
        assert generate._mtp_thresholds(args) == (0.33, 0.60)
        assert args.draft_ko_prefix == 65536
        return SimpleNamespace(_gb10_signed=profile or "sign31")

    def after(package, model, args, **kwargs):
        assert args.rust_gate_kv
        raise Stop

    flags = (
        ["--cached", "cache.safetensors"]
        if profile is None
        else ["--profile", profile, "--save-cache", "cache.safetensors"]
    )
    monkeypatch.setattr(
        sys, "argv", ["generate.py", ".", "1,2", "3,4", *oracle.command(), *flags]
    )
    monkeypatch.setattr(
        generate,
        "AutoTokenizer",
        SimpleNamespace(from_pretrained=lambda *a, **kw: None),
    )
    monkeypatch.setattr(generate, "prepare", capture)
    monkeypatch.setattr(generate, "options", after)
    tensor = torch.tensor
    monkeypatch.setattr(
        torch, "tensor", lambda x, **kw: tensor(x, **(kw | {"device": "cpu"}))
    )
    with pytest.raises(Stop):
        generate.main(loader=lambda s: api)
