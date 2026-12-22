"""Session isolation, accounting and validation without GPU allocations."""

from collections import namedtuple
from contextlib import contextmanager
from types import SimpleNamespace as Obj

import pytest

import prefix_session as session


def options(**kwargs):
    defaults = {
        "reuse_prefix": True,
        "delta_prefix_mib": None,
        "batch_size": 1,
        "prefill_graph": [],
        "rust_experts": True,
        "rust_paired_experts": False,
        "rust_h16": False,
        "rust_cyclic": False,
        "engine": "stream",
    }
    return Obj(**(defaults | kwargs))


def test_explicit_only():
    assert session.validate(options(reuse_prefix=False), False) is None
    assert session.validate(options(), False) == 6 << 30
    assert session.validate(options(delta_prefix_mib=0), False) == 0
    assert (
        session.validate(options(delta_prefix_mib=191, rust_experts=False), True)
        == 191 << 20
    )
    session.check_lengths([13, 32768])


@pytest.mark.parametrize(
    "bad",
    [
        {"reuse_prefix": False, "delta_prefix_mib": 0},
        {"delta_prefix_mib": -1},
        {"delta_prefix_mib": True},
        {"prefill_graph": [256]},
        {"batch_size": 2},
        {"engine": "classic"},
        {"rust_experts": False},
        {"rust_paired_experts": True},
        {"rust_h16": True},
        {"rust_cyclic": True},
    ],
)
def test_requires_one_trusted_stream(bad):
    with pytest.raises(ValueError):
        session.validate(options(**bad), False)


@pytest.mark.parametrize("lengths", [[], [6000], [12, 6000], [32769, 6000]])
def test_unusable_lengths(lengths):
    with pytest.raises(ValueError):
        session.check_lengths(lengths)


class Bank:
    def __init__(self):
        self.history = []
        self.data = {}

    @contextmanager
    def keep(self, name):
        data = self.data[name] = []
        self.history.append("+" + name)
        try:
            yield data
        finally:
            self.history.append("-" + name)
            self.data.pop(name)

    def reuse_expert_rows(self, *, compact):
        assert compact
        return self.keep("expert")

    def reuse_delta(self, *, compact, max_bytes):
        assert compact and max_bytes == 20
        return self.keep("delta")

    def reuse_qsa(self):
        return self.keep("qsa")


Entry = namedtuple("Entry", "layer rows storage action", defaults=(None,))


def test_one_snapshot_per_request_and_no_double_counting():
    bank = Bank()
    with session.session(bank, bank, 20) as report:
        with pytest.raises(RuntimeError):
            report()
        bank.data["expert"].append(Obj(hits=0, bypassed=False, anchor_bytes=50))
        bank.data["qsa"].append(Entry(3, 0, 72))
        bank.data["delta"].extend([Entry(0, 0, 10, "save"), Entry(1, 0, 9, "save")])
        first = report()
        assert first["request"] == 1
        assert first["delta_actions"] == {"save": 2}
        assert first["stored_bytes"] == {"experts": 50, "qsa": 72, "delta": 19}
        with pytest.raises(RuntimeError):
            report()
        bank.data["expert"].append(Obj(hits=144, bypassed=False, anchor_bytes=50))
        bank.data["qsa"].append(Entry(3, 768, 72))
        bank.data["delta"].extend([Entry(0, 640, 10, "hit"), Entry(1, 0, 9, "changed")])
        other = report()
        assert other == {
            "request": 2,
            "stored_bytes": first["stored_bytes"],
            "expert_rows": 144,
            "expert_bypassed": False,
            "qsa_rows": 768,
            "delta_rows": 640,
            "delta_actions": {"hit": 1, "changed": 1},
        }
        # No eligible attention call on a short prompt. Retained storage stays.
        bank.data["expert"].append(Obj(hits=0, bypassed=True, anchor_bytes=50))
        tiny = report()
        assert tiny["stored_bytes"] == first["stored_bytes"]
        assert (
            tiny["expert_bypassed"]
            and not tiny["qsa_rows"]
            and not tiny["delta_actions"]
        )
    assert not bank.data
    assert bank.history == ["+expert", "+qsa", "+delta", "-delta", "-qsa", "-expert"]


def test_failure_releases_every_session():
    bank = Bank()
    with (
        pytest.raises(RuntimeError, match="budget"),
        session.session(bank, bank, 20) as report,
    ):
        bank.data["expert"].append(Obj(hits=0, bypassed=False, anchor_bytes=50))
        bank.data["delta"].append(Entry(3, 0, 21, "save"))
        report()
    assert not bank.data
    with pytest.raises(KeyError), session.session(bank, bank, 0):
        assert set(bank.data) == {"expert", "qsa"}
        raise KeyError("interrupted")
    assert not bank.data
