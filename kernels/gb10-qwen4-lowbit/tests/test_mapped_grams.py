"""No Qwen weights required. Check file identity, index guards and graph lifetime."""

import gc
import importlib
import json
import struct
from types import SimpleNamespace

import pytest
import torch

import generate


def sparse(root, m):
    filename = "rows.safetensors"
    names = [f"table.shard_{i}.weight" for i in range(m.PARTS)]
    header = {
        name: {
            "dtype": "BF16",
            "shape": [m.HEIGHT, 128],
            "data_offsets": [i * m._BYTES, (i + 1) * m._BYTES],
        }
        for i, name in enumerate(names)
    }
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)

    # A sparse file. The only payload is three rows per shard.
    def marker(i, row):
        return torch.tensor(
            [0, -32768, -1, 32640, -128, 1, 127, 32641] + [i, row] * 60,
            dtype=torch.int16,
        )

    with (root / filename).open("wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        start = f.tell()
        for i in range(m.PARTS):
            for j, pos in enumerate((0, m.HEIGHT // 2, m.HEIGHT - 1)):
                f.seek(start + i * m._BYTES + pos * 256)
                f.write(marker(i, j).numpy().tobytes())
    reader = SimpleNamespace(
        root=root, files=dict.fromkeys(names, filename), remaining=set(names)
    )
    return reader, marker


@pytest.mark.parametrize("value", [0, 1, "", None, "yes"])
def test_require_bool(kernel, value):
    with pytest.raises(ValueError, match="mapped_grams"):
        kernel.load_lossless("unused", mapped_grams=value)


def test_options():
    a = SimpleNamespace(
        root="example", cached=None, profile="lossless-plus", mapped_grams=True
    )
    api = SimpleNamespace(load_lossless=lambda *args, **kw: kw)
    assert generate.prepare(api, a) == {
        "dense": "extended",
        "rust_pack": False,
        "direct_read": None,
        "mapped_grams": True,
    }
    for a.profile, a.cached in (("channel4", None), ("lossless-plus", "model")):
        with pytest.raises(ValueError, match="lossless-plus"):
            generate.prepare(api, a)


@pytest.mark.parametrize("head", [0, 8, 248, 256, 1928, 3840, 3848, 4088])
def test_only_intersecting_pages(kernel, head):
    m = importlib.import_module(kernel.__name__ + ".mapped_grams")
    rows = [0, 0, 1, 2, 7, 11, 15, 16, 17, 31, 32, 4095, m.HEIGHT - 1]
    pages = sorted({(head + r * 256 + i) // 4096 for r in rows for i in range(256)})
    ix = m._offsets(torch.tensor(rows, dtype=torch.long), head, 4096).tolist()
    assert [(head + p) // 4096 for p in ix] == pages
    assert all(0 <= p < m._BYTES for p in ix)


def test_file_signature(kernel, tmp_path, monkeypatch):
    m = importlib.import_module(kernel.__name__ + ".mapped_grams")
    # Metadata and mapping checks only. Do not launch a kernel with this geometry.
    monkeypatch.setattr(m, "HEIGHT", 9)
    monkeypatch.setattr(m, "_BYTES", 9 * 256)
    reader, marker = sparse(tmp_path, m)
    names = tuple(reader.files)
    paths = tuple(reader.files.values())
    key = m._identity(tmp_path / paths[0])
    files = (key,) * m.PARTS
    parts = m._read(reader.root, names, paths, files)
    page = m._advice(parts)
    ids = torch.tensor(
        [
            -(1 << 63),
            -1,
            0,
            5,
            6,
            6,
            7,
            8,
            9,
            11,
            128 * 9 - 1,
            128 * 9,
            1 << 32,
            (1 << 63) - 1,
        ]
    )
    m._prefault(ids.flip(0), parts, page)
    m._prefault(ids[:2], parts, page)
    for i, x in enumerate(parts):
        assert torch.equal(x[4].view(torch.int16), marker(i, 1))
    with pytest.raises(RuntimeError, match="private mapping"):
        m._check_mappings((parts[0].clone(), *parts[1:]), files)
    with pytest.raises(RuntimeError, match="private mapping"):
        m._check_mappings(parts, ((0, 0, 0, 0, 0),) * m.PARTS)
    with pytest.raises(ValueError):
        m._check_mappings(parts[:-1], files)
    with pytest.raises(ValueError, match="Invalid mapped"):
        m._check_mappings((parts[0].T, *parts[1:]), files)
    monkeypatch.setattr(m, "HEIGHT", 11)
    with pytest.raises(ValueError, match="signature"):
        m._read(reader.root, names, paths, files)


def test_graph_lifetime(gb10, tmp_path, monkeypatch, same):
    m = importlib.import_module(gb10.__name__ + ".mapped_grams")
    assert m._LIVE is None
    monkeypatch.setattr(m, "_LIVE", None)
    device = torch.device("cuda", torch.cuda.current_device())
    reader, marker = sparse(tmp_path, m)
    names = set(reader.files)
    bad = SimpleNamespace(files=dict.fromkeys(names, "../a.safetensors"))
    with pytest.raises(ValueError, match="basenames"):
        m.attach(bad, "table", device)
    table = m.attach(reader, "table", device)
    assert not reader.remaining
    reader.remaining = names.copy()
    other = m.attach(reader, "table", device).eval()
    assert not reader.remaining and not tuple(other.buffers())
    assert table.weight.numel() == 0 and table.weight.device == device
    with pytest.raises(ValueError, match="inference"):
        table(torch.zeros(1, dtype=torch.long, device=device))
    table.eval()
    for ids in (
        torch.zeros(1, dtype=torch.long),
        torch.zeros(1, device=device),
        torch.zeros(1, device=device, dtype=torch.long).expand(2**24),
        torch._neg_view(torch.ones(1, dtype=torch.long, device=device)),
    ):
        with pytest.raises(ValueError, match="int64"):
            table(ids)
    assert table(torch.empty((2, 0), device=device, dtype=torch.int64)).shape == (
        2,
        0,
        128,
    )
    ids = []
    rows = []
    for i in range(m.PARTS):
        for j, r in enumerate((0, m.HEIGHT // 2, m.HEIGHT - 1)):
            ids.append(i * m.HEIGHT + r)
            rows.append(marker(i, j))
    for bad_id in (-1, -(1 << 63), m.TOTAL, 1 << 32, (1 << 63) - 1):
        ids.append(bad_id)
        rows.append(torch.zeros(128, dtype=torch.int16))
    x = torch.tensor(ids, device=device, dtype=torch.long)
    expected = torch.stack(rows).to(device)
    same(table(x).view(torch.int16), expected)
    same(
        other(x[:-5].view(128, 3).T).view(torch.int16),
        expected[:-5].view(128, 3, 128).transpose(0, 1),
    )
    same(table(x[2]).view(torch.int16), expected[2])
    x = x.repeat(2)
    expected = expected.repeat(2, 1)
    same(other(x).view(torch.int16), expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y = other(x)
    del table, other
    gc.collect()
    for _ in range(3):
        x.copy_(x.flip(0))
        expected = expected.flip(0)
        graph.replay()
        same(y.view(torch.int16), expected)
    graph.reset()
    # A second, different checkpoint is blocked before reading any weight.
    alt = tmp_path / "alt.safetensors"
    alt.touch()
    reader.files = dict.fromkeys(names, alt.name)
    with pytest.raises(RuntimeError, match="fresh worker"):
        m.attach(reader, "table", device)
