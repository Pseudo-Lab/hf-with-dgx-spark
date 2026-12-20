"""Preflight only. Full checkpoint replay across real inputs lives in prefill_graph_run."""

from importlib import import_module
from threading import get_ident
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def pg(kernel):
    return import_module(kernel.__name__ + ".prefill_graph")


@pytest.mark.parametrize("n", [0, 1, 12, 2049, 3.5, True, None])
def test_length(pg, n):
    with pytest.raises(ValueError):
        pg._validate_size(n, 4096)


def test_capacity(pg):
    for n in (13, 49, 256, 847, 2048):
        pg._validate_size(n, 2048)
    with pytest.raises(ValueError):
        pg._validate_size(100, 99)


@pytest.mark.parametrize(
    "engine,batch,sizes",
    [("classic", 1, [49]), ("stream", 2, [49]), ("stream", 1, [49, 2049])],
)
def test_options(kernel, engine, batch, sizes):
    import generate

    args = SimpleNamespace(
        engine=engine, batch_size=batch, capacity=2048, prefill_graph=sizes
    )
    with pytest.raises(ValueError, match="Prefill graphs"):
        generate.options(kernel, SimpleNamespace(_gb10_dense="extended"), args)


def test_idle_guard(pg, monkeypatch):
    stream = object()
    runner = SimpleNamespace(
        stream=stream,
        device=None,
        busy=False,
        closed=False,
        owner=get_ident(),
        _ready=lambda: True,
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda d: stream)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    pg._validate_owner(runner)
    for patch in (
        {"stream": object()},
        {"busy": True},
        {"closed": True},
        {"owner": -1},
        {"_ready": lambda: False},
    ):
        with pytest.raises(RuntimeError):
            pg._validate_owner(SimpleNamespace(**{**vars(runner), **patch}))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(RuntimeError):
        pg._validate_owner(runner)


def test_defer_scope(pg, monkeypatch):
    f = pg.front
    src = torch.zeros(1, 49, dtype=torch.int64)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with (
        f.device_plan(),
        pytest.raises(RuntimeError),
        f.active(object(), src, deferred=[]),
    ):
        pass
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    records = []
    with f.device_plan(), f.active(object(), src, deferred=records):
        f._PENDING.get().append(torch.tensor([0] * 6 + [-1, 0]))
    assert f._PENDING.get() is None
    assert len(records) == 1
    with (
        f.device_plan(),
        pytest.raises(RuntimeError),
        f.active(object(), src, deferred=records),
    ):
        pass
    with pytest.raises(ValueError, match="Out-of-range"):
        pg._verify_jobs(records * 40, 49)


def test_check_every_layer(pg):
    records = [torch.tensor([0] * 6 + [392, 13]) for _ in range(40)]
    pg._verify_jobs(records, 49)
    with pytest.raises(RuntimeError):
        pg._verify_jobs(records[:-1], 49)
    for count, length in ((391, 13), (392, 8193), (392, -1)):
        records[-1][6:] = torch.tensor((count, length))
        with pytest.raises(RuntimeError):
            pg._verify_jobs(records, 49)


def test_cache_and_features(pg, monkeypatch):
    def outputs():
        out = SimpleNamespace(
            logits=torch.zeros(1, 1, 10), cache=[torch.zeros(1), torch.arange(2)]
        )
        return out, torch.randn(2, 2048)

    monkeypatch.setattr(pg, "_states", lambda c: c)
    x = outputs()
    y = outputs()
    y[1].copy_(x[1])
    pg._compare(x, y)
    for t in (x[0].logits, x[0].cache[0], x[1]):
        original = t.clone()
        t.view(torch.uint8).flatten()[0] ^= 1
        with pytest.raises(RuntimeError, match="tensor"):
            pg._compare(x, y)
        t.copy_(original)


def test_unprepared_length_uses_original(kernel):
    stream = import_module(kernel.__name__ + ".stream")

    class Plan:
        def replay(self, ids):
            return ids + 1

    instance = SimpleNamespace(
        _prefill_graphs={13: Plan()}, _raw_inputs=lambda ids: ids.clone()
    )
    for n in (12, 13, 14):
        ids = torch.zeros((1, n), dtype=torch.long)
        out = stream.Stream._inputs(instance, ids)
        assert torch.equal(out, ids + int(n == 13))


def test_checked_routes(pg, monkeypatch):
    f = pg.front
    p = pg.prompt_routes
    src = torch.zeros(1, 38, dtype=torch.long)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    with pytest.raises(ValueError):
        p.Captured(None, 2049)
    mark = p._ACTIVE.set(True)
    try:
        with pytest.raises(RuntimeError), f.active(object(), src, deferred=[]):
            pass
        recording = pg.checks._CAPTURING.set(True)
        try:
            with pytest.raises(RuntimeError), f.active(object(), src):
                pass
            with (
                pytest.raises(RuntimeError),
                f.active(object(), src.repeat(1, 55), deferred=[]),
            ):
                pass
            deferred = []
            with f.active(object(), src, deferred=deferred):
                assert f._PENDING.get() is None
                p._PENDING.get().append(torch.tensor([0] * 6 + [304, 10]))
            pg._verify_jobs(deferred * 40, 38)
            assert p._PENDING.get() is None
        finally:
            pg.checks._CAPTURING.reset(recording)
    finally:
        p._ACTIVE.reset(mark)


@pytest.mark.parametrize("w3", [True, False])
def test_route_bindings(pg, w3):
    f, p = pg.front, pg.prompt_routes
    gate = torch.ones(65536, dtype=torch.bfloat16)
    runner = SimpleNamespace(tables=[gate])
    column = SimpleNamespace(ready=lambda: True)
    holders = [p._ACTIVE, f._EXP_GATE, f._GATE_TABLE, f._STAGED]
    values = [True, None, gate, column] if w3 else [True, gate, None, None]
    tokens = [k.set(v) for k, v in zip(holders, values, strict=True)]
    try:
        plan = p.Captured(runner, 128)
        plan.validate()
        with pytest.raises(RuntimeError), plan.control():
            assert not p._ACTIVE.get()
            raise RuntimeError
        plan.validate()
        with pytest.raises(RuntimeError):
            p.Captured(SimpleNamespace(tables=[gate.clone()]), 128)
        if w3:
            column.ready = lambda: False
            with pytest.raises(RuntimeError):
                plan.validate()
    finally:
        for k, t in zip(holders, tokens, strict=True):
            k.reset(t)
    with pytest.raises(RuntimeError):
        plan.validate()


@pytest.mark.parametrize("n", [256, 512, 513, 1024, 1025, 2048])
def test_route_graph_mixer(pg, n):
    mx = import_module(pg.__package__ + ".prompt_mix")
    p, f = pg.prompt_routes, pg.front
    gate = torch.ones(65536, dtype=torch.bfloat16)
    runner = SimpleNamespace(tables=[gate])
    # A new mixer on the same runner does not own this capture.
    checks = pg.checks._CAPTURING
    holders = (p._ACTIVE, f._EXP_GATE, mx._PLAN, checks, p._PENDING)
    tokens = [
        k.set(v) for k, v in zip(holders, (True, gate, None, True, None), strict=True)
    ]
    try:
        with pytest.raises(ValueError, match="mixer"):
            p.Captured(runner, n)
        mx._PLAN.set((object(), (), {}))
        with pytest.raises(ValueError, match="mixer"):
            p.Captured(runner, n)
        mx._PLAN.set((runner, (), {}))
        plan = p.Captured(runner, n)
        assert not mx._recording(runner, n)
        q = p._PENDING.set([])
        try:
            assert mx._recording(runner, n)
            assert not mx._recording(runner, 255)
            assert not mx._recording(runner, 2049)
            assert not mx._recording(object(), n)
            checks.set(False)
            assert not mx._recording(runner, n)
        finally:
            p._PENDING.reset(q)
        plan.validate()
        mx._PLAN.set((runner, (), {}))
        with pytest.raises(RuntimeError):
            plan.validate()
    finally:
        for k, t in zip(holders, tokens, strict=True):
            k.reset(t)
