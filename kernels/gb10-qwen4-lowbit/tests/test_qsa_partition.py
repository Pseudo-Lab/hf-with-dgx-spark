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
        "linked_rows": None,
        "linked_bf16": False,
        "bf16_panel": None,
        "_bf16_panels": None,
        "_vocab_panel": None,
        "linked_experts": None,
        "linked_shared": False,
        "_linked_columns": None,
        "linked_state": True,
        "rust_vocab32": True,
        "rust_vocab128": False,
    }
    return NS(**(d | kw))


def test_panel_owner(api):
    _, target = api
    a, b = object(), object()
    with pytest.raises(RuntimeError, match="Changed BF16"):
        target.Block.verify(
            graph(_bf16_panels=a, runner=NS(_bf16_panels=b)), None, None
        )
    for change in ({"bf16_panel": "compact"}, {"_bf16_panels": b}):
        base = graph(bf16_panel="prepared", _bf16_panels=a)
        partner = graph(**(vars(base) | change))
        with pytest.raises(RuntimeError, match="options changed"):
            target._same_capture(base, partner)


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
            target.Block.verify(
                NS(
                    _linked_columns=plans[0],
                    _bf16_panels=None,
                    _vocab_panel=None,
                    runner=r,
                ),
                None,
                None,
            )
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


@pytest.mark.parametrize("span", [128, 256])
def test_partition_limits(monkeypatch, api, span):
    front, target = api
    verified = []
    widths = []

    @contextmanager
    def build(*, width):
        widths.append(width)
        yield [(32768, 16)] * (30 * span // 16)

    runner = NS(
        capacity=32768,
        rust_striped_k=False,
        attention=NS(compact_suffix=build),
        _preflight=verified.append,
    )
    source = graph(runner=runner, width=span, paired=object())

    def capture(r, n, taps, **kw):
        assert r is runner and n == span
        return graph(width=n, runner=r)

    monkeypatch.setattr(target, "Block", capture)
    assert target.partition_linked(source, ()) == {k: 10 * span // 16 for k in (8, 4)}
    assert widths == [8, 4] and verified == [source.bands[8], source.bands[4]]
    for end, choice in [
        (span, 16),
        (2560, 16),
        (2561, 8),
        (5632, 8),
        (5633, 4),
        (9216, 4),
        (9217, 2),
        (32768, 2),
    ]:
        expected = (
            source.paired
            if choice == 16
            else source
            if choice == 2
            else source.bands[choice]
        )
        assert target.for_length(source, end - span) is expected
    with pytest.raises(ValueError):
        target.partition_linked(source, ())
    assert not front._QSA_BANDS.get()
    with front.linked_qsa(bands=True):
        assert front._QSA_BANDS.get()
        with front.linked_qsa():
            assert not front._QSA_BANDS.get()
        assert front._QSA_BANDS.get()
    assert not front._QSA_BANDS.get()
    for enabled, bands in [(False, True), (True, 1)]:
        with pytest.raises(ValueError), front.linked_qsa(enabled, bands=bands):
            pass


@pytest.mark.parametrize("fail", ["mask", "state", "preflight"])
def test_partition_rejects_incomplete(monkeypatch, api, fail):
    _, target = api
    stages = []

    @contextmanager
    def build(*, width):
        stages.append(width)
        yield [(32768, 16)] * (239 if fail == "mask" and width == 4 else 240)

    def probe(_):
        if fail == "preflight" and stages == [8, 4]:
            raise RuntimeError("fault")

    runner = NS(
        capacity=32768,
        rust_striped_k=False,
        attention=NS(compact_suffix=build),
        _preflight=probe,
    )
    source = graph(runner=runner, width=128, paired=object())
    monkeypatch.setattr(
        target,
        "Block",
        lambda *a, **kw: graph(
            width=128,
            runner=runner,
            linked_state=not (fail == "state" and stages == [8, 4]),
        ),
    )
    with pytest.raises(RuntimeError):
        target.partition_linked(source, ())
    assert stages == [8, 4] and not hasattr(source, "bands")
    for changes in [
        {"width": 64},
        {"paired": None},
        {"runner": NS(rust_striped_k=True)},
        {"runner": NS(capacity=16384, rust_striped_k=False)},
    ]:
        with pytest.raises(ValueError):
            target.partition_linked(
                graph(
                    **({"runner": runner, "width": 128, "paired": object()} | changes)
                ),
                (),
            )


def test_fixed_mode(kernel):
    f = kernel.front
    assert f._FIXED_QSA.get() is None
    for v in (2, 16, 8.0, False, True):
        with pytest.raises(ValueError), f.linked_qsa(fixed=v):
            pass
    with pytest.raises(ValueError), f.linked_qsa(False, fixed=4):
        pass
    with pytest.raises(ValueError), f.linked_qsa(bands=True, fixed=8):
        pass
    with f.linked_qsa(fixed=8):
        assert f._FIXED_QSA.get() == 8 and f._LINKED_QSA.get()
        with f.linked_qsa(bands=True):
            assert f._FIXED_QSA.get() is None
        assert f._FIXED_QSA.get() == 8
    assert f._FIXED_QSA.get() is None
