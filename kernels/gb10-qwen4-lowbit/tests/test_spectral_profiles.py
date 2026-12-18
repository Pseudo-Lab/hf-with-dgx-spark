"""Selection integrity and the public inference options for spectral layouts."""

import json
from types import SimpleNamespace

import pytest

import blend_plan
import evidence as ev
import generate
import spectral_plan
import spectral_profiles as profiles


def record():
    masks = {"variance": [0] * 20 + [3] * 20, "tail10": [3] * 20 + [0] * 20}
    data = {
        "revision": ev.REVISION,
        "settings": spectral_plan.SETTINGS,
        "plans": {
            k: {"mask": v, "resident_bytes": blend_plan.footprint(v)["resident_bytes"]}
            for k, v in masks.items()
        },
    }
    data["verified"] = ev.fingerprint(data)
    return data


@pytest.mark.parametrize("p", profiles.PROFILES)
def test_inference_option(p, tmp_path):
    data = record()
    folder = tmp_path / "spectral"
    folder.mkdir()
    (folder / "weights.json").write_text(json.dumps(data))
    opts = SimpleNamespace(
        cached=None,
        root="local",
        records=tmp_path / "lowbit",
        profile=p,
        save_cache=None,
    )
    api = SimpleNamespace(load_microscale=lambda root, *, bits: (root, bits))
    expected = blend_plan.widths(data["plans"][profiles.PROFILES[p]]["mask"])
    assert generate.prepare(api, opts) == ("local", expected)
    data["plans"][profiles.PROFILES[p]]["mask"].reverse()
    with pytest.raises(ValueError, match="Different spectral"):
        profiles.layout(data, p)


def test_over_budget():
    data = record()
    mask = [3] * 40
    data["plans"]["tail10"] = {
        "mask": mask,
        "resident_bytes": blend_plan.footprint(mask)["resident_bytes"],
    }
    del data["verified"]
    data["verified"] = ev.fingerprint(data)
    with pytest.raises(ValueError, match="budget"):
        profiles.layout(data, "spectral4")


def test_no_duplicate():
    data = record()["plans"]
    assert profiles.aliases(data, [0] * 40) == {k: k for k in profiles.PROFILES}
    data["variance"] = data["tail10"]
    assert set(profiles.aliases(data, [0] * 40).values()) == {"spectral4"}
    assert set(profiles.aliases(data, data["tail10"]["mask"]).values()) == {"channel4"}
