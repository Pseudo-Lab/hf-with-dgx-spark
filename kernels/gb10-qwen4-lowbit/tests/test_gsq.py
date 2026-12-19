"""Reject mismatched GGUF inputs, draft mode and public prompt records."""

from copy import deepcopy

import pytest

import gsq_check as g


@pytest.fixture(scope="module")
def previous():
    return g.controls(g.OUT.parent, False)


def stub(previous):
    q4 = previous[-2]["provenance"]
    return {
        "files": list(g.inputs("iq2-s")),
        "flags": g.options("iq2-s"),
        "manifest_sha256": g.MANIFEST_SHA,
        "device": q4["device"],
        "server_version": q4["server_version"],
        "server_sha256": q4["server_sha256"],
        "llama_cpp": g.cs.CPP,
        "programs": {k: g.cs.sha(v) for k, v in g.programs().items()},
        "commit": "a" * 40,
    }


def test_symmetric_options(previous):
    assert len(g.MANIFEST["files"]) == 4
    for key in g.MODES:
        flags = previous[-2]["flags"].copy()
        flags.remove("-md")
        flags.remove("mtp-q8-head-q2.gguf")
        main, table = g.inputs(key)
        flags[2:3] = [main, "--ple", g.Path(table).name]
        if key.endswith("-plain"):
            flags = flags[: flags.index("--spec-type")]
        assert g.options(key) == flags
        assert table == g.TABLE
        for filename in (main, table):
            data = g.MANIFEST["files"][filename]
            assert data["bytes"] > 10**10
            g.ev.sha(data["sha256"])


@pytest.mark.parametrize(
    "field",
    [
        "files",
        "manifest_sha256",
        "device",
        "flags",
        "commit",
        "programs",
        "server_version",
    ],
)
def test_setup(previous, field):
    setup = stub(previous)
    g.settings(setup, "iq2-s", False)
    setup[field] = (
        [] if type(setup[field]) is list else {} if field == "programs" else "z"
    )
    with pytest.raises(ValueError):
        g.settings(setup, "iq2-s", False)


def test_distinguish_cache_and_draft(previous):
    setup = stub(previous)
    for name in ("iq3-xxs", "q3-k", "iq2-s-plain"):
        with pytest.raises(ValueError):
            g.settings(setup, name, False)


@pytest.mark.parametrize("field", ["correct", "output_sha256", "length", "ids_sha256"])
def test_same_response_grade(previous, field):
    prior = previous[-1]["results"]
    assert g.outcomes(prior, prior)["identical"] == 450
    new = deepcopy(prior)
    new[-1][field] = {
        "correct": not prior[-1]["correct"],
        "output_sha256": "bad",
        "length": 0,
        "ids_sha256": "f" * 64,
    }[field]
    with pytest.raises(ValueError):
        g.outcomes(prior, new)
