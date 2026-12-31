"""No Qwen weights required. Check file identity, index guards and graph lifetime."""

import gc
import importlib
import json
import struct
from types import SimpleNamespace

import pytest
import torch

import generate


def sparse(root, m, *, finite=False):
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
        if finite:
            values = (torch.arange(128) * 13 + 29 * i + row) % 51 - 25
            return (values.float() / 17).bfloat16().view(torch.int16)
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


@pytest.mark.parametrize("value", [0, 1, None, "on"])
def test_require_hint_bool(kernel, value):
    with pytest.raises(TypeError, match="boolean"), kernel.prefetch_grams(value):
        pass


def test_observe_hints(kernel, tmp_path, monkeypatch):
    m = importlib.import_module(kernel.__name__ + ".mapped_grams")
    monkeypatch.setattr(m, "HEIGHT", 65)
    monkeypatch.setattr(m, "_BYTES", 65 * 256)
    reader, _ = sparse(tmp_path, m)
    names = tuple(reader.files)
    paths = tuple(reader.files.values())
    signatures = (m._identity(reader.root / paths[0]),) * m.PARTS
    parts = m._read(reader.root, names, paths, signatures)
    page = m._advice(parts)
    ids = torch.tensor([-1, 0, 1, 1, 64, 65, 65 * m.PARTS - 1, 65 * m.PARTS])
    pages = []
    for i in (0, 1, m.PARTS - 1):
        pages.extend(
            sorted(
                {
                    (parts[i].data_ptr() + (r % 65) * 256 + j) // page * page
                    for r in ids.tolist()
                    if r // 65 == i
                    for j in (0, 255)
                }
            )
        )
    observed = []

    def advise(fd, pointer, n, hint, flags):
        assert hint == m.mmap.MADV_WILLNEED and flags == 0
        assert fd >= 0 and 1 <= n <= 256
        words = (m.ctypes.c_size_t * (n * 2)).from_address(pointer)
        assert list(words[1::2]) == [page] * n
        observed.extend(words[::2])
        return page * n

    # Intercept the C call. Closing the descriptor must survive exceptions.
    monkeypatch.setattr(
        m.ctypes, "CDLL", lambda *args: SimpleNamespace(process_madvise=advise)
    )
    with kernel.prefetch_grams() as first:
        with kernel.prefetch_grams(False) as disabled:
            m._prefault(ids, parts, page)
        assert not first and not disabled and not observed
        m._prefault(ids.flip(0), parts, page)
        with kernel.prefetch_grams() as empty:
            m._prefault(ids[:1], parts, page)
        assert not empty
    assert sorted(observed) == sorted(pages)
    assert first == {"pages": len(pages), "advised": len(pages), "lookups": 1}
    assert m._HINTS.get() is None
    with pytest.raises(KeyError), kernel.prefetch_grams():
        raise KeyError
    assert m._HINTS.get() is None

    def denied(pid):
        assert pid == m.os.getpid()
        raise PermissionError

    monkeypatch.setattr(m.os, "pidfd_open", denied)
    with kernel.prefetch_grams() as fallback:
        m._prefault(ids, parts, page)
    assert fallback == {"pages": len(pages), "advised": 0, "lookups": 1}


@pytest.mark.parametrize(
    "returned,expected", [(None, 513), (0, 256), (-1, 256), (3, 259)]
)
def test_partial_hint(kernel, returned, expected):
    m = importlib.import_module(kernel.__name__ + ".mapped_grams")
    calls = []
    page = 4096
    part = torch.empty(514 * page, dtype=torch.uint8)
    offsets = torch.arange(513, dtype=torch.long) * page

    def advise(fd, pointer, n, hint, flags):
        calls.append(n)
        if returned is not None and len(calls) == 2:
            return returned if returned < 0 else returned * page
        return page * n

    assert m._advise((advise, 42), part, offsets, page) == expected
    assert calls == ([256, 256, 1] if returned is None else [256, 256])


def test_release_reader(kernel):
    m = importlib.import_module(kernel.__name__ + ".mapped_grams")
    with m._reader(True) as available:
        if available is None:
            return
    with pytest.raises(LookupError), m._reader(True) as reader:
        fd = reader[1]
        m.os.fstat(fd)
        raise LookupError
    with pytest.raises(OSError):
        m.os.fstat(fd)


def test_host_function(kernel, monkeypatch):
    native = importlib.import_module(kernel.__name__ + ".gram_transfer")
    c = native.ctypes
    data = torch.arange(128 * 2 * 128, dtype=torch.int16).view(128, 2, 128)
    bases = (c.c_void_p * 128)(*(part.data_ptr() for part in data))
    bound = 1_250_028
    ids = torch.tensor(
        [i * bound + (i % 2) for i in range(128)]
        + [1, 1, -(1 << 63), -1, 128 * bound, 1 << 32, (1 << 63) - 1],
        dtype=torch.int64,
    )
    dst = torch.full((len(ids) + 2, 128), -13, dtype=torch.int16)
    req = native._Request(
        ids.data_ptr(), c.addressof(bases), dst[1].data_ptr(), len(ids)
    )
    lib = native._native()
    lib.read_rows(c.byref(req))
    assert torch.equal(dst[1:129], data[torch.arange(128), torch.arange(128) % 2])
    assert torch.equal(dst[129:131], data[0, 1].expand(2, -1))
    assert not dst[131:-1].any()
    assert (dst[[0, -1]] == -13).all()
    with pytest.raises(ValueError, match="checked CPU views"):
        native._Transfer(tuple(data))
    monkeypatch.setenv("PATH", "")
    with pytest.raises(RuntimeError, match="C11"):
        native._native()


def test_bad_transfer(gb10):
    native = importlib.import_module(gb10.__name__ + ".gram_transfer")
    output = torch.empty(128, device="cuda", dtype=torch.bfloat16)
    for ids in (
        torch.zeros(1, dtype=torch.long, device="cuda"),
        torch.zeros(1, dtype=torch.int32),
        torch.zeros(0, dtype=torch.long),
        torch.zeros(2, dtype=torch.long),
        torch._neg_view(torch.zeros(1, dtype=torch.long)),
    ):
        with pytest.raises(ValueError, match="transfer"):
            native._Transfer._validate(ids, output, False)
    with pytest.raises(RuntimeError, match="status 1"):
        native._check(1)
    with pytest.raises(RuntimeError, match="storage exhausted"):
        native._Transfer._reserve(
            SimpleNamespace(
                lock=native.Lock(), used=0, storage=torch.zeros(512), _unused={}
            ),
            2,
        )


def test_independent_captures(gb10, tmp_path, monkeypatch, same):
    m = importlib.import_module(gb10.__name__ + ".mapped_grams")
    monkeypatch.setattr(m, "_LIVE", None)
    device = torch.device("cuda", torch.cuda.current_device())
    reader, marker = sparse(tmp_path, m)
    table = m.attach(reader, "table", device).eval()

    # Trigger a second 64 MiB chunk. No lookahead over unrequested rows.
    ids = torch.tensor([0, m.TOTAL - 1, -1], dtype=torch.long, device=device)
    expect = torch.stack(
        (marker(0, 0), marker(127, 2), torch.zeros(128, dtype=torch.int16))
    ).to(device)
    same(table(ids.repeat(87382)).view(torch.int16), expect.repeat(87382, 1))

    # The generated graphs each contain two independent host nodes. Their
    # CUDA inputs remain live even after the module falls out of scope.
    graphs = []
    for _ in range(2):
        stream, graph = torch.cuda.Stream(), torch.cuda.CUDAGraph()
        x = ids.clone()
        with torch.cuda.graph(graph, stream=stream):
            a = table(x)
            b = table(x.flip(0))
        graphs.append((stream, graph, x, a, b))
    del table
    gc.collect()
    for j in range(11):
        for k, (stream, graph, x, a, b) in enumerate(graphs):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                x.copy_(ids.roll((j + k) % 3))
                graph.replay()
        for k, (stream, graph, x, a, b) in enumerate(graphs):
            torch.cuda.current_stream().wait_stream(stream)
            order = expect.roll((j + k) % 3, 0)
            same(a.view(torch.int16), order)
            same(b.view(torch.int16), order.flip(0))
    for _, graph, *_ in graphs:
        graph.reset()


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
    with gb10.prefetch_grams() as calls:
        same(other(x).view(torch.int16), expected)
        assert calls["lookups"] == 1
        assert calls["pages"] >= 384 and calls["advised"] <= calls["pages"]
        with torch.cuda.graph(graph):
            y = other(x)
        assert calls["lookups"] == 1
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


@pytest.mark.parametrize("mode", ["recent", "always"])
def test_graph_reads(gb10, tmp_path, monkeypatch, same, mode):
    m = importlib.import_module(gb10.__name__ + ".mapped_grams")
    gt = importlib.import_module(gb10.__name__ + ".gram_transfer")
    monkeypatch.setattr(m, "_LIVE", None)
    device = torch.device("cuda", torch.cuda.current_device())
    reader, marker = sparse(tmp_path, m)
    calls = []
    original = gt._Transfer.capture

    def track(self, *args, **opts):
        calls.append((self, opts["hints"]))
        return original(self, *args, **opts)

    monkeypatch.setattr(gt._Transfer, "capture", track)
    table = m.attach(reader, "table", device).eval()
    indices = [0, m.TOTAL - 1, -1, m.TOTAL, 2**62]
    ids = torch.tensor(indices, device=device, dtype=torch.long)
    zero = torch.zeros(128, dtype=torch.int16)
    want = torch.stack((marker(0, 0), marker(127, 2), zero, zero, zero)).to(device)
    stream = torch.cuda.Stream()
    for n in (16, 256, 257):
        graph = torch.cuda.CUDAGraph()
        x = ids.repeat((n + 4) // 5)[:n].clone()
        expected = want.repeat((n + 4) // 5, 1)[:n]
        with m.graph_gram_reads(mode), torch.cuda.graph(graph, stream=stream):
            rows = table(x)
        assert calls[-1][1] == mode and m._GRAPH.get() is None
        worker = calls[-1][0]
        node = worker.nodes[-1]
        assert type(node) is (gt._Hinted if n <= 256 else gt._Request)
        for shift in (1, -3, 5, 0):
            x.copy_(x.roll(shift))
            expected = expected.roll(shift, 0)
            graph.replay()
            same(rows.view(torch.int16), expected)
        graph.reset()
    with pytest.raises(ValueError, match="recent"), m.graph_gram_reads("invalid"):
        pass
    assert m._GRAPH.get() is None


def test_hint_host(kernel):
    gt = importlib.import_module(kernel.__name__ + ".gram_transfer")
    c = gt.ctypes
    lib = gt._native()
    # The two rows straddle page boundaries. Test *all* byte patterns,
    # no float conversions and no dependence on successful read-ahead.
    size = 4096
    owner = c.create_string_buffer(size * 6)
    base = (c.addressof(owner) + size - 1) // size * size + size - 16
    payload = bytes(range(256)) * 2
    c.memmove(base, payload, len(payload))
    bases = (c.c_void_p * 128)(*[base] * 128)
    values = [-1, 0, 0, 1, 2**63 - 1, 128 * 1250028]
    src = (c.c_int64 * len(values))(*values)
    expect = bytes(256) + payload[:256] + payload + bytes(512)
    for page in (0, 4097, 4096):
        for recent in (0, 1):
            for _ in range(2):
                target = c.create_string_buffer(b"Z" * (len(expect) + 2))
                request = gt._Request(
                    c.addressof(src),
                    c.addressof(bases),
                    c.addressof(target) + 1,
                    len(values),
                )
                h = gt._Hinted(request, page, recent)
                lib.hint_rows(c.byref(h))
                assert target.raw == b"Z" + expect + b"Z\0"
    counts = gt.counters(lib)
    if counts["lookups"]:
        assert counts["lookups"] == 4
        assert counts["requests"] == 3 and counts["pages"] == 12
        assert 0 <= counts["accepted"] <= counts["pages"]
        assert 0 <= counts["partial_or_failed"] <= counts["requests"]


def test_grouped_hints_host(kernel):
    t = importlib.import_module(kernel.__name__ + ".gram_transfer")
    c = t.ctypes
    page = 4096
    owner = c.create_string_buffer(page * 6)
    base = (c.addressof(owner) + page - 1) // page * page + page - 16
    payload = bytes(range(256))
    c.memmove(base, payload, 256)
    bases = (c.c_void_p * 128)(*[base] * 128)
    for n in (256, 257, 511, 512, 513, 8192, 8193, 16383, 16384, 16385):
        values = ([0, -1, 0, 0, 2**62] * ((n + 4) // 5))[:n]
        expected = b"".join(bytes(256) if i else payload for i in values)
        src = (c.c_int64 * n)(*values)
        target = c.create_string_buffer(b"Z" * (n * 256 + 2))
        req = t._Request(
            c.addressof(src), c.addressof(bases), c.addressof(target) + 1, n
        )
        lib = t._native()
        hint = t._Hinted(req, page, 0)
        lib.hint_rows(c.byref(hint))
        assert target.raw == b"Z" + expected + b"Z\0"
        counters = t.counters(lib)
        if n == 256:
            # The hints may be compiled out. Probe once on a single chunk,
            # then require the same behavior up to 1024 tokens x 16 indices.
            enabled = counters["lookups"] != 0
        if enabled and n <= 16384:
            assert counters["lookups"] == (n + 255) // 256 and counters[
                "requests"
            ] == sum(0 in values[i : i + 256] for i in range(0, n, 256))
            assert counters["pages"] == 2 * values.count(0)
        else:
            assert not any(counters.values())
        # Neither pointer nor bound is allowed to advance in a graph replay.
        assert hint.rows.ids == req.ids and hint.rows.n == n


def test_ahead_graph_reads(gb10, tmp_path, monkeypatch, same):
    m = importlib.import_module(gb10.__name__ + ".mapped_grams")
    t = importlib.import_module(gb10.__name__ + ".gram_transfer")
    e = importlib.import_module(gb10.__name__ + ".early_grams")
    monkeypatch.setattr(m, "_LIVE", None)
    device = torch.device("cuda", torch.cuda.current_device())
    reader, marker = sparse(tmp_path, m)
    table = m.attach(reader, "table", device).eval()
    hist = torch.tensor([[248046, 248044]], device=device)
    # Choose offsets so the parity of a two/three-gram hash picks
    # a sentinel payload or zeros, independently in each shard.
    emb = SimpleNamespace(
        ngram_embedding=table,
        layer_multipliers=torch.tensor([1, 3, 5], device=device),
        ngram_heads_vocab_sizes=torch.full((16,), 2, dtype=torch.long, device=device),
        ngram_heads_offsets=torch.arange(16, device=device) * m.HEIGHT,
    )
    layer = SimpleNamespace(ple_embedding=emb)
    runner = SimpleNamespace(
        front=gb10.front.qualify(device),
        rust_ple=True,
        device=device,
        text=SimpleNamespace(layers=[None, SimpleNamespace(ple=layer)]),
        private=SimpleNamespace(get_conv_state=lambda i, j: hist),
    )
    sentinels = torch.stack([marker(i, 0) for i in range(16)]).to(device)
    stream = torch.cuda.Stream()
    for n in (2, 7, 8, 16, 32, 128, 256, 512, 1024):
        ids = torch.arange(n, device=device).view(n, 1)
        graph = torch.cuda.CUDAGraph()
        with gb10.ahead_grams(), m.graph_gram_reads("recent"):
            with pytest.raises(RuntimeError), gb10.ahead_grams():
                pass
            assert e.begin(runner, ids[:1], 0) is None
            with pytest.raises(ValueError):
                e.begin(runner, ids, 1)
            with torch.cuda.graph(graph, stream=stream):
                state = e.begin(runner, ids, 0)
                # The main stream is free to overwrite the live history
                # after the private sequence was copied.
                hist.fill_(97)
                rows = torch.cat(
                    [state.take(layer, len(part)) for part in ids.split(16)]
                )
                state.finish()
        assert e._PLAN.get() is None and not t._LINKED.get()
        assert type(m._LIVE[2].nodes[-1]) is t._Hinted
        for i in (0, 1, 2, 3):
            hist[0, 0] = i
            hist[0, 1] = 248044 if i % 2 == 0 else i
            ids[i % n, 0] = 248044 if i == 0 else 248046
            seq = torch.cat((hist, ids.view(1, -1)), dim=1).view(-1)
            current, prev, before = seq[2:], seq[1:-1], seq[:-2]
            two = current ^ (prev * 3)
            three = two ^ (torch.where(prev == 248044, prev, before) * 5)
            parity = torch.stack([two, three], 1).repeat_interleave(8, dim=1) & 1
            expected = sentinels[None, :, :] * (1 - parity[:, :, None]).to(torch.int16)
            graph.replay()
            same(rows.view(n, 16, 128).view(torch.int16), expected)
            assert hist.tolist() == [[97, 97]]
        graph.reset()


def test_capture_stream_pool_wrap(kernel, monkeypatch):
    # Simulate a recycled stream handle without depending on the pool size.
    e = importlib.import_module(kernel.__name__ + ".early_grams")
    calls = []
    handles = iter(["side", "other", "side", "new", "side", "side"])

    def stream(*, device):
        calls.append(device)
        return next(handles)

    monkeypatch.setattr(torch.cuda, "Stream", stream)
    assert e.capture_stream(3) == ("side", False)
    token = e._PLAN.set((e.get_ident(), "side"))
    try:
        assert e.capture_stream(3) == ("other", False)
        assert e.capture_stream(3) == ("new", True)
        with pytest.raises(RuntimeError, match="distinct"):
            e.capture_stream(3)
        assert calls == [3] * 6
        assert e._PLAN.get()[1] == "side"
    finally:
        e._PLAN.reset(token)


def test_capture_stream_avoids_live_lookup(gb10):
    e = importlib.import_module(gb10.__name__ + ".early_grams")
    device = torch.device("cuda", torch.cuda.current_device())
    with gb10.ahead_grams():
        _, reserved = e._PLAN.get()
        for _ in range(96):
            stream, _ = e.capture_stream(device)
            assert stream.device == device and stream != reserved


def test_joint_sibling_grams(gb10, tmp_path, monkeypatch, same):
    # A pair has two alternative histories of the same length. Avoid using
    # the candidate lookup, row gather or fused projection in the reference.
    import torch.nn.functional as F

    m = importlib.import_module(gb10.__name__ + ".mapped_grams")
    e = importlib.import_module(gb10.__name__ + ".early_grams")
    monkeypatch.setattr(m, "_LIVE", None)
    device = torch.device("cuda", torch.cuda.current_device())
    reader, marker = sparse(tmp_path, m, finite=True)
    table = m.attach(reader, "table", device).eval()
    hist = torch.tensor([[248046, 248044]], device=device)
    emb = SimpleNamespace(
        ngram_embedding=table,
        layer_multipliers=torch.tensor([1, 3, 5], device=device),
        ngram_heads_vocab_sizes=torch.full((16,), 2, dtype=torch.long, device=device),
        ngram_heads_offsets=torch.arange(16, device=device) * m.HEIGHT,
    )
    keys = torch.randn((8192, 2048), device=device, dtype=torch.bfloat16)
    vals = torch.randn((2048, 2048), device=device, dtype=torch.bfloat16)
    layer = SimpleNamespace(
        ple_embedding=emb,
        key_proj=SimpleNamespace(weight=keys),
        value_proj=SimpleNamespace(weight=vals),
    )
    runner = SimpleNamespace(
        front=gb10.front.qualify(device),
        rust_ple=True,
        device=device,
        text=SimpleNamespace(layers=[None, SimpleNamespace(ple=layer)]),
        private=SimpleNamespace(get_conv_state=lambda i, j: hist),
    )
    sentinels = (
        torch.stack([marker(i, 0) for i in range(16)]).view(torch.bfloat16).to(device)
    )

    def reference(seq):
        before, prev, current = seq[-3:]
        two = current ^ (prev * 3)
        three = two ^ ((prev if prev == 248044 else before) * 5)
        mask = torch.tensor(
            [1 - (two & 1)] * 8 + [1 - (three & 1)] * 8, device=device, dtype=torch.bool
        )
        x = torch.where(mask[:, None], sentinels, 0.0).reshape(1, 2048)
        return torch.cat((F.linear(x, keys), F.linear(x, vals)), -1)

    stream = torch.cuda.Stream()
    for n in range(3, 9):
        ids = torch.arange(n, device=device).view(n, 1)
        for bad in (0, n - 1, True, 1.0, -1):
            with pytest.raises(ValueError):
                e.begin(runner, ids, bad, joint_leaf=True)
        graph = torch.cuda.CUDAGraph()
        with (
            gb10.ahead_grams(),
            m.graph_gram_reads("recent"),
            gb10.front.observe(graph_only=True) as hits,
        ):
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                e.begin(runner, ids, n - 2, joint_leaf=True).take(layer, n)
            torch.cuda.current_stream().wait_stream(stream)
            with torch.cuda.graph(graph, stream=stream):
                pending = e.begin(runner, ids, n - 2, joint_leaf=True)
                assert pending.projected
                hist.fill_(99)
                result = torch.cat([pending.take(layer, n - 1), pending.take(layer, 1)])
                pending.finish()
        assert hits.count("sibling_ple") == 1 and hits.count("early_grams") == 1
        assert hits.count("ple_grams") == 2
        for j in range(4):
            start = [72 + j, 248044 if j == 1 else 15 + j]
            shared = list(range(40 + j, 40 + j + n - 2))
            if j == 2:
                shared[-1] = 248044
            candidates = [5 + j, 10 - j]
            trail = start + shared
            hist.copy_(hist.new_tensor([start]))
            ids.copy_(ids.new_tensor(shared + candidates).reshape(n, 1))
            expected = torch.stack(
                [reference(trail[:i]) for i in range(3, len(trail) + 1)]
                + [reference(trail + [t]) for t in candidates]
            )
            graph.replay()
            same(result, expected)
            assert hist.tolist() == [[99, 99]]
        graph.reset()


def test_prefill_overflow_keeps_old_graphs_alive(gb10, tmp_path, monkeypatch, same):
    m = importlib.import_module(gb10.__name__ + ".mapped_grams")
    gt = importlib.import_module(gb10.__name__ + ".gram_transfer")
    monkeypatch.setattr(m, "_LIVE", None)
    device = torch.device("cuda", torch.cuda.current_device())
    reader, marker = sparse(tmp_path, m)
    table = m.attach(reader, "table", device).eval()
    transfer = m._LIVE[2]
    n = 2048
    count = n * 16
    length = gt._bytes(count)
    assert length <= transfer.storage.numel() < 2 * length
    monkeypatch.setattr(gt, "_EXTRA_BYTES", 2 * length)
    with pytest.raises(ValueError, match="prompt tokens"):
        m._prepare_prefill(table, 2049)
    with monkeypatch.context() as probe:
        probe.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        with pytest.raises(RuntimeError, match="outside graph capture"):
            transfer.prepare_prefill(1024)

    ids = torch.tensor(
        [0, m.TOTAL - 1, -1, m.TOTAL], dtype=torch.long, device=device
    ).repeat(count // 4)
    zero = torch.zeros(128, dtype=torch.int16)
    target = (
        torch.stack((marker(0, 0), marker(127, 2), zero, zero))
        .to(device)
        .repeat(count // 4, 1)
    )
    graphs = []
    for j in range(3):
        m._prepare_prefill(table, n)
        m._prepare_prefill(table, n)
        assert len(transfer._extra) == j
        assert all(x.is_pinned() and x.numel() == length for x in transfer._extra)
        stream, graph = torch.cuda.Stream(), torch.cuda.CUDAGraph()
        x = ids.roll(j)
        with torch.cuda.graph(graph, stream=stream):
            y = table(x)
        assert not transfer._unused
        graphs.append((graph, stream, x, y))
    assert len({x.ids for x in transfer.nodes}) == 3
    with pytest.raises(RuntimeError, match="storage exhausted"):
        m._prepare_prefill(table, n)
    with pytest.raises(RuntimeError, match="storage exhausted"):
        transfer._reserve(count)
    # Scope and release of the module never invalidates earlier host nodes.
    del table
    gc.collect()
    for j, (graph, stream, x, y) in enumerate(reversed(graphs)):
        x.copy_(ids.roll(j + 7))
        graph.replay()
        same(y.view(torch.int16), target.roll(j + 7, 0))
        graph.reset()
