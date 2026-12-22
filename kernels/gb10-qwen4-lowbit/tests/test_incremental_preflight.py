"""All rollbacks, cached head buffers and fault injection on a CPU."""

import importlib
from types import SimpleNamespace

import preflight_check as check
import pytest
import torch


class State:
    device = torch.device("cpu")
    head = None

    def __init__(self):
        self.position = torch.zeros(1, dtype=torch.long)
        self.live = torch.tensor([0.0])
        self.out = torch.empty(1, 1, 1)
        self.steps = []

    def _prefill(self, ids):
        return SimpleNamespace(cache=ids.clone())

    def _load(self, cache, n):
        self.position.fill_(n)
        self.length = n
        self.live.zero_()

    def _step(self, token):
        i = self.length - 18
        assert int(token.item()) == 112 + (i - 1) * 23
        self.steps.append(i)
        self.length += 1
        self.position.add_(1)
        self.live.add_(i)
        return self.out.fill_(self.live.item())

    def _views(self, cache):
        yield "state", self.live, None


class Candidate:
    def __init__(self, width, fault=None, victim=1):
        self.width = width
        self.fault = fault
        self.victim = victim
        self.values = (
            torch.arange(1, width + 1, dtype=torch.float32).cumsum(0).view(-1, 1, 1)
        )
        self.commits = []

    def verify(self, now, guesses):
        assert guesses.shape == (self.width - 1, 1)
        return self.values

    def commit(self, state, take):
        assert state.length == 19 and state.live.item() == 0
        self.commits.append(take)
        state.position.add_(take)
        state.length += take
        state.live.fill_(self.values[take - 1].item())
        if take == self.victim:
            if self.fault == "cache":
                state.live.view(torch.int32).bitwise_xor_(1)
            if self.fault == "counter":
                state.position.sub_(1)
            if self.fault == "score":
                self.values[0].view(torch.int32).bitwise_xor_(1)


@pytest.mark.parametrize("width", [2, 3, 5, 8, 16, 32, 64])
@pytest.mark.parametrize("restart", [False, True])
def test_all_prefixes_and_output_reuse(kernel, width, restart):
    module = importlib.import_module(kernel.__name__ + ".stream")
    state = State()
    block = Candidate(width)
    module.Stream._preflight(state, block, restart=restart)
    wanted = list(range(1, width + 1))
    assert block.commits == wanted
    assert state.steps == (
        [i for n in wanted for i in wanted[:n]] if restart else wanted
    )
    if width >= 16:
        assert state.steps == check.schedule(width, restart)


@pytest.mark.parametrize("fault", ["cache", "counter", "score"])
@pytest.mark.parametrize("victim", (1, 2, 15, 16, 17, 31, 32, 33, 63, 64))
def test_fail_before_extending_a_bad_prefix(kernel, fault, victim):
    module = importlib.import_module(kernel.__name__ + ".stream")
    state = State()
    block = Candidate(64, fault, victim)
    with pytest.raises(RuntimeError):
        module.Stream._preflight(state, block)
    assert state.steps == block.commits == list(range(1, victim + 1))


def test_qualification_counts_and_hashes():
    for bad in (True, 2, 0, 16.0, 128):
        with pytest.raises(ValueError):
            check.schedule(bad, True)
    with pytest.raises(ValueError):
        check.schedule(16, 1)
    for w in check.WIDTHS:
        assert len(check.schedule(w, True)) == w * (w + 1) // 2
        assert len(check.schedule(w, False)) == w
    seq = [{"row": i} for i in range(64)]
    assert check.prefix_hashes(seq, 16) == check.prefix_hashes(seq, 64)[:16]
    with pytest.raises(ValueError):
        check.prefix_hashes(seq[1:], 32)


@pytest.mark.parametrize("where", ["ready", "begun", "committed", "complete"])
def test_interrupted_deferred_request(kernel, where):
    stream = importlib.import_module(kernel.__name__ + ".stream")

    class Buffer:
        width = used = 0
        final = clears = 0

        def finish(self):
            self.final += 1
            self.used = 0

        def reset(self):
            self.clears += 1
            self.width = self.used = 0

    buf = Buffer()

    def sample(*_args):
        if where == "begun":
            buf.width = 7
        if where in ("committed", "complete"):
            buf.used = 3
        if where != "complete":
            raise RuntimeError("cancelled")
        return [2, 3, 4], []

    worker = SimpleNamespace(_flex=buf, _sample=sample)
    args = worker, None, 3, True, None, False, None
    if where == "complete":
        assert stream.Stream._generate(*args) == ([2, 3, 4], [])
    else:
        with pytest.raises(RuntimeError, match="cancelled"):
            stream.Stream._generate(*args)
    assert not worker._only_ids
    assert buf.width == buf.used == 0
    assert buf.clears == int(where in ("begun", "committed"))
    assert buf.final == int(where == "complete")


@pytest.mark.parametrize(
    "width,direct",
    [(n, False) for n in (2, 7, 16, 32, 64, 128)]
    + [(n, True) for n in (32, 64, 128, 256, 512, 1024)],
)
def test_block_cutover(kernel, width, direct):
    target = importlib.import_module(kernel.__name__ + ".target")
    sequence = []
    worker = SimpleNamespace(length=42, _score=lambda x: x)
    graph = SimpleNamespace(replay=lambda: sequence.append("verify"))
    buffer = SimpleNamespace(
        begin=lambda n: sequence.append(("begin", n)),
        accept=lambda n: sequence.append(("accept", n)),
        finish=lambda: sequence.append("materialize"),
    )
    block = SimpleNamespace(
        stem=0,
        buffer=buffer,
        buffered=width <= 16,
        _direct=direct,
        _commit_plan=SimpleNamespace(
            commit=lambda b, r, n: sequence.append(
                ("direct", b is block, r is worker, n, r.length)
            )
        ),
        _linked_columns=None,
        _bf16_panels=None,
        _vocab_panel=None,
        width=width,
        tokens=torch.zeros(width, 1, dtype=torch.long),
        runner=worker,
        graph=graph,
        logits=torch.ones(1),
        back={},
    )
    r = target.Block.verify(block, torch.tensor([[2]]), torch.full((width - 1, 1), 5))
    assert r is block.logits and block.tokens.flatten().tolist() == [2] + [5] * (
        width - 1
    )
    target.Block.commit(block, worker, width)
    assert worker.length == 42 + width
    assert sequence == (
        [("begin", width), "verify", ("accept", width)]
        if width <= 16
        else ["materialize", "verify"]
        + ([("direct", True, True, width, 42)] if direct else [])
    )


@pytest.mark.parametrize("width", [32, 64, 128, 256])
def test_reuse_preserves_all_rollbacks(kernel, width):
    module = importlib.import_module(kernel.__name__ + ".stream")
    state = State()
    mark = torch.zeros(19 + width + 1, dtype=torch.bool)
    state.prefixes = {3: SimpleNamespace(striped=False, unsafe=mark)}

    class Checked(Candidate):
        fresh = 0

        def verify(self, now, guesses):
            self.fresh += 1
            mark[:-1].fill_(True)
            return super().verify(now, guesses)

        def commit(self, state, take):
            assert mark[:-1].all() and not mark[-1]
            mark.fill_(False)
            super().commit(state, take)

    block = Checked(width)
    with kernel.front.reuse_preflight() as calls:
        module.Stream._preflight(state, block)
    assert calls == [
        {
            "width": width,
            "forwards": 3,
            "commits": width,
            "snapshot_bytes": 4 * width + 4 + 8 + len(mark) - 1,
        }
    ]
    assert state.steps == block.commits == list(range(1, width + 1))
    assert block.fresh == 3
    assert kernel.front._REUSE_PREFLIGHT.get() is None


@pytest.mark.parametrize("fault", ["score", "counter", "cache"])
@pytest.mark.parametrize("victim", [1, 2, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128])
def test_reuse_checks_every_take(kernel, fault, victim):
    module = importlib.import_module(kernel.__name__ + ".stream")
    state = State()
    state.prefixes = {}
    block = Candidate(128, fault, victim)
    with pytest.raises(RuntimeError), kernel.front.reuse_preflight() as calls:
        module.Stream._preflight(state, block)
    assert calls == []
    assert state.steps == block.commits == list(range(1, victim + 1))
    assert kernel.front._REUSE_PREFLIGHT.get() is None


def test_reuse_catches_later_outputs(kernel):
    module = importlib.import_module(kernel.__name__ + ".stream")
    state = State()
    state.prefixes = {}

    class Drift(Candidate):
        def verify(self, now, guesses):
            if self.commits:
                self.values[-1].view(torch.int32).bitwise_xor_(1)
            return super().verify(now, guesses)

    block = Drift(32)
    with (
        pytest.raises(RuntimeError, match="replayed logits"),
        kernel.front.reuse_preflight(),
    ):
        module.Stream._preflight(state, block)
    assert block.commits == list(range(1, 16))


def test_reuse_fallback_and_errors(kernel):
    module = importlib.import_module(kernel.__name__ + ".stream")
    for name in ("head", "buffered", "stem", "striped", "flex"):
        state = State()
        state.prefixes = {4: SimpleNamespace(striped=name == "striped")}
        block = Candidate(32)
        block.stem = int(name == "stem")
        block.buffered = name == "buffered"
        if name == "head":
            state.head = True
        if name == "flex":
            state._flex = SimpleNamespace(used=2, width=0)
        with pytest.raises((ValueError, RuntimeError)), kernel.front.reuse_preflight():
            module.Stream._preflight(state, block)
    for width, restart in ((16, False), (32, True)):
        with kernel.front.reuse_preflight() as calls:
            module.Stream._preflight(State(), Candidate(width), restart=restart)
        assert calls == []


def test_joint_preflight(kernel):
    preflight = importlib.import_module(kernel.__name__ + ".preflight")
    state = State()
    state.prefixes = {}
    widths = [32, 32, 64, 64, 128, 128, 128, 128, 256, 256, 256, 256]
    blocks = [Candidate(width) for width in widths]
    with kernel.front.reuse_preflight(shared=True) as records:
        assert kernel.front._SHARED_PREFLIGHT.get()
        with kernel.front.reuse_preflight():
            assert not kernel.front._SHARED_PREFLIGHT.get()
        assert kernel.front._SHARED_PREFLIGHT.get()
        preflight.shared(state, blocks, records)
    assert (
        not kernel.front._SHARED_PREFLIGHT.get()
        and kernel.front._REUSE_PREFLIGHT.get() is None
    )
    assert state.steps == list(range(1, 257))
    assert [x["width"] for x in records] == widths
    assert sum(x["reference_steps"] for x in records) == 256
    assert sum(x["commits"] for x in records) == 1728
    assert sum(x["forwards"] for x in records) == 36
    for block in blocks:
        assert block.commits == list(range(1, block.width + 1))


@pytest.mark.parametrize(
    "idx,victim", [(0, 1), (1, 32), (2, 33), (3, 64), (4, 127), (5, 255), (6, 256)]
)
@pytest.mark.parametrize("fault", ["score", "counter", "cache"])
def test_reject_bad_sibling(kernel, idx, victim, fault):
    preflight = importlib.import_module(kernel.__name__ + ".preflight")
    state = State()
    state.prefixes = {}
    blocks = [Candidate(w) for w in (32, 32, 64, 64, 128, 256, 256)]
    blocks[idx] = Candidate(blocks[idx].width, fault, victim)
    with (
        pytest.raises(RuntimeError),
        kernel.front.reuse_preflight(shared=True) as records,
    ):
        preflight.shared(state, blocks, records)
    assert not records
    assert state.steps == list(range(1, victim + 1))
    assert all(
        b.commits == list(range(1, 1 + min(b.width, victim - (i > idx))))
        for i, b in enumerate(blocks)
    )
    assert not kernel.front._SHARED_PREFLIGHT.get()


def test_bad_group(kernel):
    preflight = importlib.import_module(kernel.__name__ + ".preflight")
    state = State()
    state.prefixes = {}
    b = Candidate(32)
    for bad in ([], [b, b], [Candidate(16)]):
        with pytest.raises(ValueError):
            preflight.shared(state, bad, [])
    b.runner = State()
    with pytest.raises(ValueError):
        preflight.shared(state, [b], [])
    with pytest.raises(TypeError), kernel.front.reuse_preflight(shared=1):
        pass


@pytest.mark.parametrize("fault", [None, "cache", "counter", "score"])
@pytest.mark.parametrize("limit", [512, 1024])
def test_longest_shared(kernel, fault, limit):
    mod = importlib.import_module(kernel.__name__ + ".preflight")
    state = State()
    state.prefixes = {}
    blocks = [Candidate(w) for w in (32, 32, 64, 64, 128, 256)]
    if limit == 1024:
        blocks.append(Candidate(512))
    blocks.append(Candidate(limit, fault, limit - 1))
    with kernel.front.reuse_preflight(shared=True) as records:
        if fault:
            with pytest.raises(RuntimeError):
                mod.shared(state, blocks, records)
            assert not records and state.steps == list(range(1, limit))
        else:
            mod.shared(state, blocks, records)
            assert sum(r["commits"] for r in records) == sum(x.width for x in blocks)
            assert sum(r["forwards"] for r in records) == 3 * len(blocks)
            assert sum(r["reference_steps"] for r in records) == limit
            assert state.steps == list(range(1, limit + 1))
