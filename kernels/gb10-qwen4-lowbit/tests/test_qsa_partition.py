"""Host-side selection and rejection of incomplete paired QSA graphs."""

from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[1] / "torch-ext")
    from gb10_qwen4_lowbit import front, target

    return front, target


@contextmanager
def observed():
    yield [32768] * 60


def graph(**kw):
    d = {
        "width": 32,
        "expert_tile": 32,
        "attn_tile": 32,
        "rust_mixer": True,
        "linked_layout": None,
        "linked_bf16": False,
        "linked_state": True,
        "rust_vocab32": True,
        "rust_vocab128": False,
    }
    return NS(**(d | kw))


def test_context(api):
    front, _ = api
    assert not front._LINKED_QSA.get()
    with front.linked_qsa():
        with front.linked_qsa(False):
            assert not front._LINKED_QSA.get()
        assert front._LINKED_QSA.get()
    assert not front._LINKED_QSA.get()
    with pytest.raises(TypeError), front.linked_qsa(1):
        pass


def test_partner(monkeypatch, api):
    _, target = api
    verified = []
    runner = NS(
        capacity=32768,
        rust_striped_k=False,
        attention=NS(paired_suffix=observed),
        _preflight=verified.append,
    )
    source = graph(runner=runner)

    def make(r, w, taps, **opts):
        assert r is runner and w == 32 and taps == (1, 2)
        assert opts == {"expert_tile": 32, "attn_tile": 32, "rust_mixer": True}
        return graph(runner=r)

    monkeypatch.setattr(target, "Block", make)
    assert target.for_length(source, 0) is source
    assert target.pair_linked(source, (1, 2)) == 20
    assert verified == [source.paired]
    assert target.for_length(source, 6112) is source.paired
    assert target.for_length(source, 6113) is source
    with pytest.raises(ValueError, match="ranked"):
        target.pair_linked(source, (1, 2))
    monkeypatch.setattr(target, "Block", lambda *a, **kw: graph(linked_state=False))
    with pytest.raises(RuntimeError, match="options"):
        target.pair_linked(graph(runner=runner), ())

    @contextmanager
    def incomplete():
        yield [32768] * 59

    runner.attention.paired_suffix = incomplete
    with pytest.raises(RuntimeError, match="Incomplete"):
        target.pair_linked(graph(runner=runner), ())
    assert verified == [source.paired]


@pytest.mark.parametrize(
    "width,cap,striped", [(32, 2048, False), (16, 32768, False), (32, 32768, True)]
)
def test_preconditions(width, cap, striped, api):
    _, target = api
    runner = NS(capacity=cap, rust_striped_k=striped)
    with pytest.raises(ValueError, match="ranked"):
        target.pair_linked(graph(width=width, runner=runner), ())
