"""No projection sharing outside the qualified request or worker layout."""

from importlib import import_module
from types import SimpleNamespace

import pytest
import torch


@pytest.mark.parametrize(
    "ns,ok",
    [
        ([33, 128], True),
        ([65] * 16, True),
        ([33] * 17, False),
        ([65], False),
        ([33, 129], False),
        ([32, 65], False),
        ([33, 36.0], False),
        ([True, 33], False),
    ],
)
def test_eligible(kernel, ns, ok):
    module = import_module(kernel.__name__ + ".prefill_join")
    assert module.eligible(ns) is ok


@pytest.mark.parametrize(
    "kind,size,width,active",
    [
        ("cut", 8, 16, False),
        ("join", 16, 64, False),
        ("cut", 8, 32, True),
        ("base", 8, 32, False),
        ("cut", 4, 32, False),
        (False, 8, 32, False),
    ],
)
def test_worker(kernel, kind, size, width, active):
    batch = import_module(kernel.__name__ + ".batch")
    group = SimpleNamespace(width=width, _prefill_groups={1: True} if active else {})
    with pytest.raises(ValueError, match="join or cut"):
        batch.Batch.set_prefill_group(group, size, projections=kind)


def test_cached_or_deferred(kernel):
    module = import_module(kernel.__name__ + ".prefill_group")
    items = [torch.zeros((1, 65), dtype=torch.int64)] * 2
    for opts in ({"deferred": []}, {"caches": [None, None]}):
        with pytest.raises(ValueError, match="fresh"):
            module.packed(None, items, projections=object(), **opts)


def test_failed_qualification_keeps_previous_mode(kernel, monkeypatch):
    batch = import_module(kernel.__name__ + ".batch")
    joined = import_module(kernel.__name__ + ".prefill_join")
    previous = SimpleNamespace(cuts=False)
    group = SimpleNamespace(
        runner=object(),
        width=32,
        _prefill_groups={},
        _prefill_qualified=True,
        prefill_group=8,
        _prompt_projections=previous,
    )
    monkeypatch.setattr(batch, "_available", lambda r: None)
    monkeypatch.setattr(batch, "_wide_ready", lambda r: None)
    monkeypatch.setattr(
        joined, "Projections", lambda r, cuts: SimpleNamespace(cuts=cuts)
    )

    def fail(*args, **kw):
        raise ValueError("Synthetic mismatch")

    monkeypatch.setattr(batch.prefill_group, "qualify", fail)
    with pytest.raises(ValueError, match="Synthetic mismatch"):
        batch.Batch.set_prefill_group(group, 16, projections="cut")
    assert group._prompt_projections is previous and group.prefill_group == 8
    batch.Batch.set_prefill_group(group, 16)
    assert group._prompt_projections is None and group.prefill_group == 16


def test_bf16_prompts(kernel):
    join = import_module(kernel.__name__ + ".prefill_join")
    group = import_module(kernel.__name__ + ".prefill_group")
    for ns in ([129, 33], [33, 64, 65, 96, 97, 129, 327, 512], [512] * 4):
        assert join.eligible(ns, exact=True)
        assert not join.eligible(ns)
    for ns in ([32, 129], [129, 513], [512] * 5, [129.0, 33], [129]):
        assert not join.eligible(ns, exact=True)
    assert list(group.spans([512] * 5, 16)) == [(0, 4), (4, 5)]
    assert not join.eligible([50, 50], exact=1)


def test_bf16_worker(kernel, monkeypatch):
    batch = import_module(kernel.__name__ + ".batch")
    join = import_module(kernel.__name__ + ".prefill_join")
    worker = SimpleNamespace(
        width=128,
        runner=object(),
        _prefill_groups={},
        _prefill_qualified=True,
        _prompt_projections=None,
    )
    for width, mode in ((4, "cut"), (4, "bf16-cut"), (8, "join")):
        with pytest.raises(ValueError):
            batch.Batch.set_prefill_group(worker, width, projections=mode)
    monkeypatch.setattr(batch, "_available", lambda r: None)
    monkeypatch.setattr(batch, "_wide_ready", lambda r: None)
    monkeypatch.setattr(
        join,
        "Projections",
        lambda r, cuts, exact=False: SimpleNamespace(cuts=cuts, exact=exact),
    )
    called = []
    monkeypatch.setattr(
        batch.prefill_group,
        "qualify",
        lambda g, projections: called.append(projections),
    )
    for n in [8, 16]:
        batch.Batch.set_prefill_group(worker, n, projections="bf16-cut")
        assert worker.prefill_group == n and worker._prompt_projections.exact
    assert len(called) == 1 and called[0].cuts
    for n in [16, 8]:
        batch.Batch.set_prefill_group(worker, n, projections="cut")
        assert worker.prefill_group == n and not worker._prompt_projections.exact
    assert len(called) == 2 and called[1].cuts
    batch.Batch.set_prefill_group(worker, 8, projections="bf16-cut")
    assert len(called) == 3 and called[2].exact
    batch.Batch.set_prefill_group(worker, 8)
    assert worker._prompt_projections is None
