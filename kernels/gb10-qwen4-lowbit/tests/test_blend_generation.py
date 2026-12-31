"""Ensure the example selects the recorded widths before allocating a device model."""

import json
import sys
from types import SimpleNamespace

import pytest

import blend_plan
import generate


@pytest.mark.parametrize("profile", ["spread4", "blend4", "channel4"])
def test_profile_selection(tmp_path, monkeypatch, profile):
    root = tmp_path / "checkpoint"
    records = tmp_path / "lowbit"
    cache = tmp_path / "new.safetensors"
    folder = tmp_path / ("channel4" if profile == "channel4" else "blend4")
    folder.mkdir()
    mask = [0, 1, 2] + [0] * 6 + [3] * 31

    def write(values):
        (folder / "weights.json").write_text(
            json.dumps({"plans": {profile: {"mask": values}}})
        )

    write(mask)
    seen = []
    api = SimpleNamespace(
        load_microscale=lambda path, *, bits: (path, bits),
        save_cache=lambda model, path: seen.append((model, path)),
    )
    a = SimpleNamespace(
        root=root, records=records, profile=profile, cached=None, save_cache=cache
    )
    model = generate.prepare(api, a)
    assert model == (root, blend_plan.widths(mask))
    assert seen == [(model, cache)]
    write([3] * 40)
    with pytest.raises(ValueError, match="budget"):
        generate.prepare(api, a)
    assert len(seen) == 1

    class Parsed(Exception):
        pass

    def stop(*args, **kwargs):
        raise Parsed

    monkeypatch.setattr(generate.AutoTokenizer, "from_pretrained", stop)
    monkeypatch.setattr(generate.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(generate.torch, "manual_seed", lambda n: None)
    for flags in (
        ["--profile", profile, "--save-cache", str(cache)],
        ["--cached", str(cache)],
    ):
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "generate.py",
                str(root),
                "hello",
                *flags,
                "--engine",
                "stream",
                "--mtp-wide",
                "--rust-draft",
                "--mtp-bits",
                "8",
                "4",
                "--retain-prefill",
            ],
        )
        with pytest.raises(Parsed):
            generate.main()
