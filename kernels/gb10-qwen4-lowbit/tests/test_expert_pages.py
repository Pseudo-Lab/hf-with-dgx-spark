"""Check sampling without writes or silently skipping the last partial page."""

import importlib
from types import SimpleNamespace as Obj
from unittest.mock import patch

import pytest
import torch

import expert_pages_check as check
import expert_pages_run as run
import generate


def module(kernel):
    return importlib.import_module(kernel.__name__ + ".mapped_pack")


@pytest.mark.parametrize("bad", [True, False, 0, 1, "yes"])
def test_explicit(kernel, bad):
    with pytest.raises(ValueError, match="expert_pages"):
        kernel.load_lossless("unused", mapped_pack=True, expert_pages=bad)
    with pytest.raises(ValueError, match="mapped_pack"):
        kernel.load_lossless("unused", expert_pages="read")


def test_cli():
    a = Obj(
        mapped_pack=False,
        expert_pages="read",
        root="unused",
        cached=None,
        profile="lossless-plus",
    )
    api = Obj(load_lossless=lambda root, **kw: kw)
    with pytest.raises(ValueError, match="mapped-pack"):
        generate.prepare(api, a)
    a.mapped_pack = True
    menu = generate.prepare(api, a)
    assert (
        menu["expert_pages"] == "read"
        and menu["mapped_pack"] is menu["rust_pack"] is True
    )
    for a.profile, a.cached in (("microscale", None), ("lossless-plus", "other")):
        with pytest.raises(ValueError):
            generate.prepare(api, a)


@pytest.mark.parametrize(
    "length,offset",
    [(1, 0), (2048, 0), (2048, 1), (2049, 5), (8192, 16), (12345, 2047)],
)
def test_reads(kernel, length, offset):
    m = module(kernel)
    page = m.mmap.PAGESIZE
    data = torch.arange(length + offset, dtype=torch.int16)
    x = data.view(torch.bfloat16)[offset:]
    original = data.clone()
    sampled = []
    clone = torch.Tensor.clone

    def observe(item, *a, **kw):
        assert item.dtype == torch.uint8
        sampled.extend(
            item.data_ptr() + i * item.stride(0) for i in range(item.numel())
        )
        return clone(item, *a, **kw)

    with patch.object(torch.Tensor, "clone", observe):
        assert m._touch(x) is x
    assert sampled == [
        *range(x.data_ptr(), x.data_ptr() + x.nbytes, page),
        x.data_ptr() + x.nbytes - 1,
    ]
    assert {v // page for v in sampled} == set(
        range(x.data_ptr() // page, (x.data_ptr() + x.nbytes - 1) // page + 1)
    )
    assert torch.equal(data, original)
    for y in (x.float(), x[:0], torch.zeros(6, dtype=x.dtype)[::2]):
        with pytest.raises(ValueError):
            m._touch(y)


def test_worker(kernel, monkeypatch):
    m = module(kernel)
    monkeypatch.setattr(m, "_populate", lambda x: x)
    monkeypatch.setattr(m, "_encode", lambda x, dev, f: x)
    first, second = [torch.zeros(n, dtype=torch.bfloat16) for n in (2048, 4096)]
    d = {}
    with run.watch(kernel, d):
        m._prepare_pages(second)
        m._prepare_pages(first)
        assert m._encode(first, None, None) is first
        assert m._encode(second, None, None) is second
    assert [r["samples"] for r in d["population"]] == [2, 3]
    with pytest.raises(ValueError, match="Did not encode"), run.watch(kernel, d):
        m._prepare_pages(first)


@pytest.mark.parametrize("mode", list("ABCD"))
def test_rules(mode):
    check.proof([], "A")
    ev = []
    for i in range(80):
        n = 1 << (29 if i % 2 else 30)
        ev.append(
            {
                "nbytes": n,
                "populated": mode != "D",
                "touch": mode in ("C", "D"),
                "samples": n // 4096 + 1 if mode in ("C", "D") else 0,
            }
        )
    if mode != "A":
        check.proof(ev, mode)
        with pytest.raises(ValueError):
            check.proof(ev[::-1], mode)
        with pytest.raises(ValueError):
            check.proof(ev[:-1], mode)
        ev[40]["populated"] = 1
    with pytest.raises(ValueError):
        check.proof(ev, mode)
    row = {
        "path": mode,
        "samples": 257 if mode in ("C", "D") else 0,
        "major": 0,
        "read_bytes": 0,
        "populate_ns": int(mode in ("B", "C")),
        "encode_ns": 1,
        "touch_ns": int(mode in ("C", "D")),
        "stage_ns": int(mode == "A"),
        "total_ns": 2 + int(mode == "C"),
    }
    check.verify_step(row, mode, 1 << 20)
    for key, value in (
        ("samples", 2),
        ("path", "F"),
        ("read_bytes", 1),
        ("major", 1),
        ("stage_ns", 2),
        ("encode_ns", True),
        ("total_ns", 5),
    ):
        with pytest.raises(ValueError):
            check.verify_step({**row, key: value}, mode, 1 << 20)


def test_orders():
    assert check.ORDER == "ABCDDCBA"
    assert [check.order(i) for i in range(0, 8, 2)] == [
        "ABCDDCBA",
        "BCDAADCB",
        "CDABBADC",
        "DABCCBAD",
    ]
    for i in range(80):
        seq = check.order(i)
        assert sorted(seq) == list("AABBCCDD") and seq == seq[::-1]
    for i in (-1, 8, True):
        with pytest.raises(ValueError):
            check.options(i)
    for i, m in enumerate(check.ORDER):
        assert check.options(i)["expert_pages"] == {
            "C": "populate-read",
            "D": "read",
        }.get(m)
        assert check.options(i)["mapped_pack"] is (m != "A")
    assert check.starts([{"x": i} for i in range(8)]) == {
        "x": {"A": [0, 7], "B": [1, 6], "C": [2, 5], "D": [3, 4]}
    }
