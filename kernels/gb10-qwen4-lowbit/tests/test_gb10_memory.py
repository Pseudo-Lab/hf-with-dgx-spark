"""Host-only tests for the Linux GB10 launch budget."""

from types import SimpleNamespace

import pytest

import gb10_memory as m
from gb10_memory import GIB, MIB


def test_kib(tmp_path):
    info = tmp_path / "meminfo"
    info.write_text("MemFree: 2 kB\nMemAvailable:     65537 kB\n")
    assert m.available(info) == 65537 * 1024
    for raw in ("MemFree: 2 kB", "MemAvailable: 8 GB", "MemAvailable: -1 kB"):
        info.write_text(raw + "\n")
        with pytest.raises(ValueError):
            m.available(info)


def test_parent_cap(tmp_path):
    node = tmp_path / "apps/worker:0"
    node.mkdir(parents=True)
    proc = tmp_path / "cgroup"
    assert m.group_free(proc, tmp_path) is None
    proc.write_text("0::/apps/worker:0\n")
    assert m.group_free(proc, tmp_path) is None
    (node / "memory.max").write_text("max\n")
    (node.parent / "memory.max").write_text("2000\n")
    (node.parent / "memory.current").write_text("1800\n")
    assert m.group_free(proc, tmp_path) == 200
    (node / "memory.max").write_text("1000\n")
    (node / "memory.current").write_text("900\n")
    assert m.group_free(proc, tmp_path) == 100
    (node / "memory.current").write_text("1200\n")
    assert m.group_free(proc, tmp_path) == 0
    (node / "memory.current").write_text("x\n")
    with pytest.raises(ValueError):
        m.group_free(proc, tmp_path)
    proc.write_text("0::/../invalid\n")
    with pytest.raises(ValueError):
        m.group_free(proc, tmp_path)


@pytest.mark.parametrize("gib", [None, 0, -1, 10.1, True])
def test_bad_reserve(gib):
    with pytest.raises(ValueError):
        m.plan(gib, 100 * GIB, None, 120 * GIB, 1, 0)


def test_limit():
    assert (
        m.plan(20, 100 * GIB + MIB - 1, None, 120 * GIB, 1, 0)["limit_bytes"]
        == 80 * GIB
    )
    assert m.plan(20, 100 * GIB, 80 * GIB, 120 * GIB, 1, 0)["limit_bytes"] == 60 * GIB
    assert m.plan(20, 100 * GIB, None, 120 * GIB, 0.25, 0)["limit_bytes"] == 30 * GIB
    with pytest.raises(ValueError, match="Insufficient"):
        m.plan(20, 30 * GIB, None, 120 * GIB, 1, 10 * GIB)


@pytest.mark.parametrize(
    "group,fraction,total,reserved",
    [
        (0, 1, 20, 0),
        (-1, 1, 20, 0),
        (None, 0, 20, 0),
        (None, 1.2, 20, 0),
        (None, float("nan"), 20, 0),
        (None, 1, 0, 0),
        (None, 1, 20, -1),
    ],
)
def test_invalid_memory(group, fraction, total, reserved):
    with pytest.raises(ValueError):
        m.plan(4, 100 * GIB, group, total * GIB, fraction, reserved)


class FakeCuda:
    def __init__(self):
        self.memory = self
        self.fraction = 0.775
        self.calls = []
        self.props = SimpleNamespace(
            total_memory=120 * GIB, name="NVIDIA GB10", major=12, minor=1
        )

    def current_device(self):
        return 1

    def get_allocator_backend(self):
        return "native"

    def get_device_properties(self, device):
        assert device == 1
        return self.props

    def memory_reserved(self, device):
        assert device == 1
        return 0

    def get_per_process_memory_fraction(self, device):
        assert device == 1
        return self.fraction

    def set_per_process_memory_fraction(self, fraction, device):
        assert device == 1
        self.calls.append(fraction)
        self.fraction = fraction


def test_limits_apply_and_remain(monkeypatch):
    cuda = FakeCuda()
    monkeypatch.setattr(m, "available", lambda: 100 * GIB)
    monkeypatch.setattr(m, "group_free", lambda: None)
    a = m.apply(cuda, 6)
    assert not cuda.calls
    b = m.apply(cuda, 28)
    assert a["limit_bytes"] == b["previous_limit_bytes"] == 93 * GIB
    assert b["limit_bytes"] == 72 * GIB
    assert m.apply(cuda, 12)["limit_bytes"] == 72 * GIB
    assert cuda.calls == [0.6]
    cuda.set_per_process_memory_fraction = lambda *args: None
    with pytest.raises(RuntimeError):
        m.apply(cuda, 40)


def test_fail_before_allocator(monkeypatch):
    cuda = FakeCuda()
    monkeypatch.setattr(m, "available", lambda: 10 * GIB)
    monkeypatch.setattr(m, "group_free", lambda: None)
    with pytest.raises(ValueError, match="Insufficient"):
        m.apply(cuda, 16)
    cuda.props.name = "other"
    with pytest.raises(ValueError, match="GB10"):
        m.apply(cuda, 4)
    cuda.get_allocator_backend = lambda: "cudaMallocAsync"
    with pytest.raises(ValueError, match="native"):
        m.apply(cuda, 4)
    assert not cuda.calls


def test_budget_report():
    from prefix_session_cli import check_budget

    info = {
        **m.plan(12, 80 * GIB, 60 * GIB, 120 * GIB, 0.775, 0),
        "peak_reserved_bytes": 34 * GIB,
        "peak_allocated_bytes": 30 * GIB,
    }
    check_budget([{"cuda_budget": info}] * 2, 12)
    for edit in (
        {"peak_reserved_bytes": 49 * GIB},
        {"limit_bytes": 49 * GIB},
        {"reserve_bytes": 0},
        {"peak_reserved_bytes": 31 * GIB},
    ):
        with pytest.raises(ValueError, match="Unverified memory"):
            check_budget(
                [{"cuda_budget": info}, {"cuda_budget": dict(info, **edit)}], 12
            )


def test_gb10_allocator_in_fresh_process():
    """Never perturb the allocator in the test runner."""
    import subprocess
    import sys
    from pathlib import Path

    import torch

    if (
        not torch.cuda.is_available()
        or "GB10" not in torch.cuda.get_device_name()
        or torch.cuda.memory.get_allocator_backend() != "native"
    ):
        pytest.skip("Requires the GB10 native CUDA allocator")
    program = """
import torch
import gb10_memory as m
cuda = torch.cuda
device = cuda.current_device()
total = cuda.get_device_properties(device).total_memory
prior = cuda.memory.get_per_process_memory_fraction(device)
group = m.group_free()
if prior * total < 64 * m.MIB or min(m.available(), group if group is not None else total) < 24*m.GIB + 64*m.MIB:
    raise SystemExit(77)
# Leave the real system snapshot in place and request a tighter budget.
initial = m.apply(cuda, 24)
assert initial["limit_bytes"] <= int(prior * total)
if initial["limit_bytes"] < 64 * m.MIB:
    raise SystemExit(77)
cuda.memory.set_per_process_memory_fraction(64 * m.MIB / total, device)
info = m.apply(cuda, 12)
assert 64 * m.MIB - 1 <= info["limit_bytes"] <= 64 * m.MIB
x = torch.empty(16 * m.MIB, device="cuda", dtype=torch.uint8)
try:
    torch.empty(96 * m.MIB, device="cuda", dtype=torch.uint8)
except torch.OutOfMemoryError:
    assert cuda.memory_allocated() == x.numel()
    assert cuda.memory_reserved() <= info["limit_bytes"]
else:
    raise AssertionError("Ignored allocator ceiling")
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", program],
        cwd=Path(m.__file__).parent,
        timeout=60,
        check=False,
    )
    if proc.returncode == 77:
        pytest.skip("Insufficient free memory or initial allocator budget")
    proc.check_returncode()
