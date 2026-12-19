"""Deterministic lane scheduling, inactive positions and stream boundaries."""

from copy import copy
from importlib import import_module
from queue import SimpleQueue
from types import SimpleNamespace

import pytest
import torch

EOS = 248044
END = 248046


def cohort(kernel, monkeypatch, b, *, width=4, interval=0):
    mod = import_module(kernel.__name__ + ".concurrent_mtp")
    c = mod.Cohort.__new__(mod.Cohort)
    c.width = c._captured_width = width
    c._prefix = None
    c.prefill_interval = c._captured_interval = interval
    c.block = b
    c.fixed = c._captured_fixed = False
    c._draft = SimpleNamespace(width=b)
    r = c.runner = SimpleNamespace(
        device=torch.device("cpu"), capacity=16, busy=False, predictor=c._draft
    )

    def active(r, width):
        if r.busy:
            raise RuntimeError("busy")

    monkeypatch.setattr(mod, "_available", active)
    c.tokens = torch.zeros(width * b, 1, dtype=torch.long)
    c.logits = torch.zeros(width * b, 1, 3)
    c.features = torch.zeros(width * b, 1, 1)
    c.choices = torch.zeros(width, b, dtype=torch.long)
    c.back = {}
    c.slots = []
    c.predictors = []

    def slot(j):
        s = SimpleNamespace(position=torch.zeros(1, dtype=torch.long))

        def load(key, n):
            assert j == key
            s.length = n
            s.position.fill_(n)

        s._load = load
        for size in range(1, b + 1):
            if size == b == 2:
                continue
            c.back[j, size] = SimpleNamespace(
                replay=lambda count=size: s.position.sub_(b - count)
            )
        return s

    for j in range(width):
        c.slots.append(slot(j))
        c.predictors.append(
            SimpleNamespace(
                tokens=torch.zeros(1, b, dtype=torch.long),
                prime=lambda *x: None,
                remember=lambda *x: None,
            )
        )

    def prefill(prompts, *, before_layer=None):
        for j, x in enumerate(prompts):
            if before_layer and j == 4:
                for i in range(40):
                    before_layer(i)
            if x[0, 0].item() == 77:
                logits = torch.zeros(1, 1, EOS + 1)
                logits[..., EOS] = 1
            else:
                logits = torch.tensor([[[0.0, 2.0, 0.0]]])
            yield SimpleNamespace(cache=j, logits=logits), x

    c._prefill = prefill

    def verify(end=width):
        for j, s in enumerate(c.slots[:end]):
            assert 1 <= s.position.item() <= r.capacity - b
            s.position.add_(b)
            choices = [
                [EOS, 1, 1, 1],
                [1, 1, 1, 1],
                [2, END, 1, 1],
                [1, 1, 2, 1],
            ][j % 4][:b]
            c.choices[j] = torch.tensor(choices)
            c.tokens.view(width, b)[j, 1:] = 1
            if j % 4 == 2:
                c.tokens.view(width, b)[j, 1] = 2
            c.logits[j * b : (j + 1) * b].fill_(j)

    c.proposer = SimpleNamespace(replay=lambda lengths: None)
    c.graph = SimpleNamespace(replay=verify)
    if interval:
        prefix = copy(c)
        prefix.width = 4
        prefix.slots = c.slots[:4]
        prefix.predictors = c.predictors[:4]
        prefix.choices = c.choices[:4]
        prefix.tokens = c.tokens[: 4 * b]
        prefix.graph = SimpleNamespace(replay=lambda: verify(4))
        c._prefix = prefix
    return c


@pytest.mark.parametrize("b", [2, 3, 4])
@pytest.mark.parametrize("immediate", [True, False])
def test_mixed_stops_and_reuse(kernel, monkeypatch, b, immediate):
    c = cohort(kernel, monkeypatch, b)
    p = [torch.ones(1, 11 - b + j % 2, dtype=torch.long) for j in range(4)]
    q = SimpleQueue()
    final = {}
    scores = []

    def inspect(j, x):
        scores.append((j, x.clone()))
        x.fill_(99)

    def finish(j, s):
        assert j not in final and s.length == s.position.item()
        final[j] = s.length

    ids, saved = c.generate_queue(
        p,
        6,
        token_stream=q,
        emit_groups=immediate,
        inspect_logits=inspect,
        inspect_final=finish,
    )
    assert not c.runner.busy and not any(saved)
    assert ids[:3] == [[1, EOS], [1] * 6, [1, 2, END]]
    assert len(ids[3]) == 6
    assert len(scores) == sum(map(len, ids))
    assert not (c.logits == 99).any()
    reconstructed = [[] for _ in p]
    while not q.empty():
        j, t, last = q.get_nowait()
        reconstructed[j].append(t)
        assert last is (len(reconstructed[j]) == len(ids[j]))
    assert reconstructed == ids
    assert [sum(x) for x in zip(*c.commits, strict=True)] == [
        len(row) - 1 for row in ids
    ]
    assert c.commits[0] == [1, b, 2, min(b, 3)]
    assert final == {j: x.size(1) + len(ids[j]) - 1 for j, x in enumerate(p)}
    new, hist = c.generate_queue(p, 1, output_logits=True)
    assert new == [[1]] * 4 and all(len(x) == 1 for x in hist) and c.commits == []
    assert len({x[0].data_ptr() for x in hist}) == 4
    assert c.generate_queue(p, 6)[0] == ids


def test_bounds_and_callback_failure(kernel, monkeypatch):
    c = cohort(kernel, monkeypatch, 4)
    x = torch.zeros(1, 13, dtype=torch.long)
    for prompts, count, kw in [
        ([x] * 4, 2, {}),
        ([x] * 3, 1, {}),
        ([x] * 4, True, {}),
        ([x] * 4, 1, {"token_stream": []}),
        ([x] * 4, 1, {"emit_groups": True}),
        ([x] * 4, 1, {"output_logits": True, "inspect_logits": print}),
        ([x] * 4, 1, {"inspect_final": print}),
        ([x - 1] * 4, 1, {}),
    ]:
        with pytest.raises(ValueError):
            c.generate_queue(prompts, count, **kw)

    def reenter(j, s):
        c.generate_queue([x] * 4, 1)

    with pytest.raises(RuntimeError, match="busy"):
        c.generate_queue([x] * 4, 1, inspect_logits=reenter)
    assert not c.runner.busy
    assert c.generate_queue([x] * 4, 1)[0] == [[1]] * 4


def test_first_token_eos_is_emitted_once(kernel, monkeypatch):
    c = cohort(kernel, monkeypatch, 3)
    prompts = [torch.tensor([[77]]), torch.tensor([[1]])] * 2
    q = SimpleQueue()
    ids, _ = c.generate_queue(prompts, 5, token_stream=q, emit_groups=True)
    assert ids[0] == ids[2] == [EOS]
    assert all(row[0] == row[2] == 0 for row in c.commits)
    seen = []
    while not q.empty():
        item = q.get_nowait()
        if item[0] in (0, 2):
            seen.append(item)
    assert seen == [(0, EOS, True), (2, EOS, True)]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_fixed_choices_keep_raw_eos_and_ties(kernel, dtype):
    mod = import_module(kernel.__name__ + ".concurrent_mtp")
    scores = torch.tensor(
        [[[7, 8, 9, 5], [9, 9, 9, 9]], [[0, -1, 0, 2], [-5, -4, -3, -1]]], dtype=dtype
    )
    mask = torch.tensor([0, 2])
    saved = scores.clone()
    assert mod._choose(scores, mask).tolist() == [[1, 1], [3, 3]]
    assert mod._choose(scores, None).tolist() == [[2, 0], [3, 3]]
    assert torch.equal(saved.view(torch.uint8), scores.view(torch.uint8))


def test_fixed_first_and_policy_guard(kernel, monkeypatch):
    c = cohort(kernel, monkeypatch, 4)
    c.runner.eos = torch.tensor([EOS])
    prompts = [torch.tensor([[77]]) for _ in range(c.width)]
    c.fixed = True
    with pytest.raises(RuntimeError, match="changed after capture"):
        c.generate_queue(prompts, 1)
    c._captured_fixed = True
    out, logs = c.generate_queue(prompts, 1, output_logits=True)
    assert out == [[0]] * 4
    assert all(x[0].argmax().item() == EOS for x in logs)


@pytest.mark.parametrize("block", [2, 4])
@pytest.mark.parametrize("interval", [5, 10, 20])
@pytest.mark.parametrize("immediate", [True, False])
def test_early_group(kernel, monkeypatch, block, interval, immediate):
    c = cohort(kernel, monkeypatch, block, width=8, interval=interval)
    prompts = [torch.tensor([[77]])] + [torch.tensor([[1]]) for _ in range(7)]
    q = SimpleQueue()
    positions = {}

    def end(j, s):
        assert s.position.item() == s.length
        positions[j] = s.length

    ids, _ = c.generate_queue(
        prompts,
        9,
        token_stream=q,
        emit_groups=immediate,
        inspect_logits=lambda *_: None,
        inspect_final=end,
    )
    assert positions == {i: len(row) for i, row in enumerate(ids)}
    assert ids[0] == [EOS] and ids[4] == [1, EOS]
    assert c.prefix_steps == (
        min(40 // interval, (8 + block - 1) // block if block == 2 else 3)
        if immediate
        else 0
    )
    assert all(x[4:] == [0] * 4 and sum(x) > 0 for x in c.commits[: c.prefix_steps])
    assert [sum(x) for x in zip(*c.commits, strict=True)] == [
        len(row) - 1 for row in ids
    ]
    stream = []
    while not q.empty():
        stream.append(q.get_nowait())
    for i, row in enumerate(ids):
        assert [(t, done) for j, t, done in stream if i == j] == [
            (t, k == len(row) - 1) for k, t in enumerate(row)
        ]
    assert (stream[4][0] < 4) is immediate
    first = [[n for n in col if n] for col in zip(*c.commits, strict=True)]
    ids2, rows = c.generate_queue(prompts, 9, output_logits=True)
    assert ids == ids2 and [len(x) for x in rows] == list(map(len, ids))
    assert [[n for n in col if n] for col in zip(*c.commits, strict=True)] == first
    assert (
        c.generate_queue(prompts, 1)[0] == [row[:1] for row in ids]
        and c.prefix_steps == 0
    )
    c.prefill_interval = 0
    with pytest.raises(RuntimeError):
        c.generate_queue(prompts, 2)


def test_intervals(kernel, monkeypatch):
    c = cohort(kernel, monkeypatch, 2)
    for width, interval in ((4, 5), (8, True), (8, -1), (8, "10"), (8, 1), (8, 10.0)):
        with pytest.raises(ValueError, match="interval"):
            type(c)(c.runner, width, prefill_interval=interval)


def test_two_groups_only(kernel, monkeypatch):
    mod = import_module(kernel.__name__ + ".concurrent_mtp")
    c = cohort(kernel, monkeypatch, 2, width=8, interval=10)
    calls = []

    def pack(r, p, *, retain_hidden, before_layer):
        assert retain_hidden
        calls.append(before_layer is not None)
        return [SimpleNamespace(hidden=t) for t in p]

    monkeypatch.setattr(mod.prefill_group, "packed", pack)
    c.runner._inputs = lambda x: (x, x)
    for sizes, expected in (
        ([512] * 8, [False, True]),
        ([512] * 7 + [513], [False, False]),
        ([1] * 8, []),
    ):
        calls.clear()
        prompts = [torch.zeros((1, n)) for n in sizes]
        assert len(list(mod.Cohort._prefill(c, prompts, before_layer=print))) == 8
        assert calls == expected


@pytest.mark.parametrize(
    "w3, enabled, tile", [(True, False, 32), (False, False, 8), (False, True, 32)]
)
def test_wide_expert_layout(kernel, monkeypatch, w3, enabled, tile):
    mod = import_module(kernel.__name__ + ".concurrent_mtp")
    r = SimpleNamespace(rust_int8=w3, tables=1, front=2, gate_kv=3)
    x = torch.arange(32).view(32, 1, 1)

    def many(op, rows, stripes, tables, front, gate_kv, *, expert_tile):
        assert (op, tables, front, gate_kv, expert_tile) == (0, 1, 2, 3, tile)
        assert len(rows) == 2 and all(len(part) == 16 for part in rows)
        assert stripes == [slice(0, 1), slice(1, 2)]
        return rows

    monkeypatch.setattr(mod.moe, "many", many)
    assert torch.equal(mod._wide_experts(r, 0, x, bf16_tiles=enabled), x)


@pytest.mark.parametrize("width, interval", [(4, 0), (8, 10)])
def test_deferred_slot_finalization(kernel, monkeypatch, width, interval):
    c = cohort(kernel, monkeypatch, 4, width=width, interval=interval)

    class Pending:
        def __init__(self):
            self.used = 0
            self.closed = []

        def accept(self, k):
            self.used += k

        def finish(self):
            self.closed.append(self.used)
            self.used = 0

        def reset(self):
            self.used = 0

    for s in c.slots:
        s._window_buffer = Pending()
    for ctrl in [c, c._prefix]:
        if ctrl is not None:
            ctrl.window_limit = ctrl._captured_limit = 8
    p = [torch.ones(1, 6, dtype=torch.long) for _ in c.slots]
    p[0][0, 0] = 77

    def fail(i, x):
        if i == 1 and c.slots[i]._window_buffer.used:
            raise ValueError("stop inspecting")

    with pytest.raises(ValueError, match="stop inspecting"):
        c.generate_queue(p, 6, inspect_logits=fail)
    for s in c.slots:
        s._window_buffer.closed.clear()

    def observe(i, s):
        assert not s._window_buffer.used and s._window_buffer.closed == [s.length - 6]

    ids, _ = c.generate_queue(
        p,
        6,
        token_stream=SimpleQueue(),
        emit_groups=True,
        inspect_logits=lambda i, x: None,
        inspect_final=observe,
    )
    assert [s._window_buffer.closed for s in c.slots] == [[len(row) - 1] for row in ids]
    c.window_limit = 16
    with pytest.raises(RuntimeError, match="changed"):
        c.generate_queue(p, 6)
