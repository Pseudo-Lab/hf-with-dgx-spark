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
        "linked_experts": None,
        "linked_shared": False,
        "_linked_columns": None,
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


@pytest.mark.parametrize("kind", ("column", "reuse"))
def test_linked_experts(api, monkeypatch, kind):
    from gb10_qwen4_lowbit import batch, moe, w3

    front, target = api
    assert not front._LINKED_EXPERTS.get()
    for bad in (True, 1, "", "tiled", ["vector"]):
        with pytest.raises(ValueError), front.linked_experts(bad):
            pass
    layers = [NS(mlp=NS(experts=NS(up=object(), down=object()))) for _ in range(40)]
    r = NS(text=NS(layers=layers), front=object(), device="GPU")
    assert target._expert_plan(r, 128, 32) == (None, None)
    calls = []
    monkeypatch.setattr(batch, "_tiled_ready", lambda runner: calls.append((runner,)))
    monkeypatch.setattr(front, "_check_dense_jobs", lambda *a: calls.append(a) is None)
    with front.linked_experts("compact"):
        assert target._expert_plan(r, 16, 8) == (None, None)
        assert target._expert_plan(r, 32, 32) == ("compact", None)
        assert target._expert_plan(r, 64, 32) == ("compact", None)
        assert calls == [(r,), (r,), (r.front, r.device, False)]
        with pytest.raises(ValueError):
            target._expert_plan(r, 64, 8)
        with front.linked_experts(None):
            assert target._expert_plan(r, 128, 32) == (None, None)
        with front.linked_experts("vector"), pytest.raises(ValueError):
            target._expert_plan(r, 64, 32)
        assert front._LINKED_EXPERTS.get() == "compact"
        assert not front._W3_TILE_VECTORS.get()
    monkeypatch.setattr(
        moe,
        "_vector_pair",
        lambda op, n, tile: tile == 32 and front._W3_TILE_VECTORS.get(),
    )
    with front.linked_experts("vector"):
        assert target._expert_plan(r, 32, 32) == ("vector", None)
    monkeypatch.setattr(
        w3,
        "ColumnPlan",
        lambda weights: NS(
            nbytes=52428800, columns=dict.fromkeys(weights), ready=lambda: True
        ),
    )
    with front.linked_experts(kind):
        plans = [target._expert_plan(r, width, 32)[1] for width in (32, 64, 128)]
        assert all(p is r._linked_columns for p in plans)
        r._linked_columns.ready = lambda: False
        with pytest.raises(RuntimeError):
            target._expert_plan(r, 128, 32)
        with pytest.raises(RuntimeError, match="replay"):
            target.Block.verify(NS(_linked_columns=plans[0], runner=r), None, None)
    assert front._LINKED_EXPERTS.get() is None
    assert not front._W3_TILE_VECTORS.get()
    monkeypatch.setattr(front, "_check_dense_jobs", lambda *a: False)
    with front.linked_experts("compact"), pytest.raises(RuntimeError):
        target._expert_plan(r, 128, 32)


def test_linked_shared(api, monkeypatch):
    front, target = api
    assert not front._LINKED_SHARED.get()
    with pytest.raises(TypeError), front.linked_shared(1):
        pass
    with front.linked_shared():
        with front.linked_shared(False):
            assert not front._LINKED_SHARED.get()
        assert front._LINKED_SHARED.get()
        with pytest.raises(ValueError, match="qualified gate"):
            target.Block(NS(capacity=32768, front=object()), 32, ())
    assert not front._LINKED_SHARED.get()


def test_narrow_capture(api, monkeypatch):
    from gb10_qwen4_lowbit import moe, w3

    front, target = api
    layers = [NS(mlp=NS(experts=NS(up=object(), down=object()))) for _ in range(40)]
    r = NS(text=NS(layers=layers), front=object())
    for bad in (None, "narrow", 1, []):
        with pytest.raises(ValueError), front.narrow_experts(bad):
            pass
    with front.narrow_experts():
        with pytest.raises(ValueError):
            target._expert_plan(r, 2, 32)
        with pytest.raises(ValueError):
            target._expert_plan(r, 8, 8)
        with front.narrow_experts(False):
            assert target._expert_plan(r, 2, 8) == (None, None)
        assert target._expert_plan(r, 16, 8) == (None, None)
        assert target._expert_plan(r, 128, 32) == (None, None)
        monkeypatch.setattr(
            moe,
            "_vector_pair",
            lambda op, n, tile: (
                tile == 8
                and front._W3_VECTORS.get()
                or tile == 32
                and front._W3_TILE_VECTORS.get()
            ),
        )
        monkeypatch.setattr(
            w3,
            "ColumnPlan",
            lambda weights: NS(
                nbytes=52428800, columns=dict.fromkeys(weights), ready=lambda: True
            ),
        )
        for n in range(2, 9):
            mode, plan = target._expert_plan(r, n, 8)
            assert mode == "narrow" and plan is r._linked_columns
        from gb10_qwen4_lowbit import batch

        monkeypatch.setattr(batch, "_tiled_ready", lambda runner: None)
        with front.linked_experts("column"):
            assert target._expert_plan(r, 32, 32) == ("column", r._linked_columns)
        r._linked_columns.ready = lambda: False
        with pytest.raises(RuntimeError):
            target._expert_plan(r, 4, 8)
    assert not front._W3_NARROW.get() and not front._W3_VECTORS.get()
    assert target._expert_plan(r, 8, 8) == (None, None)
