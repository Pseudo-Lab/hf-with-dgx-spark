"""Independent BF16 assignments, table packing, and Qwen4 expert arithmetic."""

from dataclasses import replace
from importlib import import_module
from types import SimpleNamespace

import pytest
import torch


def grid(bits, device, walsh=False, sign128=False):
    rows = 128 if sign128 else 16
    z = torch.arange(rows << bits, device=device, dtype=torch.float32).reshape(rows, -1)
    levels = ((z - 64.0) / 256).bfloat16()
    levels[3] = levels[0]
    levels[0, 1] = levels[0, 0]
    levels[1, 0] = -0.0
    if walsh or sign128:
        levels[0, 0] = 0.0
        levels[0, 1] = 0.0
        levels[1::2].copy_(-levels[::2])
    return levels


def slow(raw, levels, walsh=False, sign128=False):
    # Explicit FP32 rounding and first-minimum tie rules, on CPU.
    x = raw.float().view(-1, 4, 4, 2).transpose(1, 2).reshape(-1, 8)
    if walsh:
        # Independently permute the dictionary rows per coordinate.
        levels = torch.stack(
            [
                levels[
                    [t ^ ((((t // 2) & i).bit_count()) % 2) for t in range(len(levels))]
                ]
                for i in range(8)
            ]
        )
    elif sign128:

        def pattern(t):
            interior = [(t >> k) & 1 for k in range(1, 7)]
            return [0, *interior, sum(interior) % 2]

        levels = torch.stack(
            [levels[[t ^ pattern(t)[i] for t in range(128)]] for i in range(8)]
        )
    err, code = (x[..., None, None] - levels.float()).square().min(-1)
    total = torch.zeros_like(err[:, 0])
    for j in range(8):
        total = total + err[:, j]
    tag = total.argmin(1)
    digit = code[torch.arange(len(x)), :, tag]
    word = torch.zeros_like(tag)
    for j in range(8):
        word |= digit[:, j] << (j * 4)
    for j in range(7 if sign128 else 4):
        word |= ((tag >> j) & 1) << (j * 4 + 3)
    return word.int().reshape(*raw.shape[:-1], -1)


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize(
    "walsh,sign128",
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["plain", "walsh", "sign128", "walsh128"],
)
def test_encoded_words(gb10, bits, same, walsh, sign128):
    mod = import_module(gb10.__name__ + ".lane_tables")
    v = grid(bits, "cpu", walsh, sign128)
    op = mod.Encoder(v.cuda(), walsh=walsh, sign128=sign128)
    mags = torch.arange(0x4101).to(torch.int16).view(torch.bfloat16)
    raw = torch.nn.functional.pad(
        torch.cat((mags, -mags)), (0, 17 * 2048 - 2 * len(mags))
    ).view(1, 17, 2048)
    raw[:, 0, :32] = -0.0
    result = op.encode(raw.cuda()).cpu()
    same(result, slow(raw, v, walsh, sign128))
    for bad in (float("inf"), -float("inf"), float("nan"), 8.125):
        wrong = raw.cuda()
        wrong[0, -1, -1] = bad
        with pytest.raises(ValueError):
            op.encode(wrong)
    with pytest.raises(ValueError):
        op.encode(raw.cuda().float())
    with pytest.raises(ValueError):
        op.encode(raw.cuda()[:, :, :256])
    with pytest.raises(ValueError):
        mod.Encoder(v.cuda().fill_(float("nan")))


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("k", [512, 2048])
@pytest.mark.parametrize(
    "walsh,sign128",
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["plain", "walsh", "sign128", "walsh128"],
)
def test_project(gb10, bits, k, same, walsh, sign128):
    mod = import_module(gb10.__name__ + ".lane_tables")
    nested = import_module(gb10.__name__ + ".nested")
    v = grid(bits, "cuda", walsh, sign128)
    enc = mod.Encoder(v, walsh=walsh, sign128=sign128)
    n, m = 8, 1024 if k == 2048 else 2048
    x = (torch.randn((n, m, k), device="cuda") * 0.17).bfloat16()
    x[..., ::61] = -0.0
    raw = enc.encode(x)
    # Include all table IDs, signs and boundary values regardless of the encoder.
    length = 7 if sign128 else 4
    raw[0].view(-1)[: 1 << length] = torch.tensor(
        [
            sum(((i >> j) & 1) << (4 * j + 3) for j in range(length))
            for i in range(1 << length)
        ],
        device=x.device,
        dtype=torch.int32,
    )
    gold = mod.reference(raw, v, walsh=walsh, sign128=sign128)
    for padded in (False, True):
        op = enc.pack(raw, padded=padded)
        width = 8 * bits + (7 if sign128 else 4)
        assert op.low.nbytes == n * m * k * (32 if padded else width) // 64
        assert op.table.nbytes == (2048 if sign128 else 256)
        proxy = nested.Expert(op)
        assert proxy.view().padded == padded
        assert proxy.view().walsh is walsh
        assert proxy.view().sign128 is sign128
        for d in (1, 4, 8):
            ids = torch.rand(d, 8, device="cuda").argsort(1)
            data = torch.randn(
                (d if k == 2048 else d * 8, k), device="cuda", dtype=torch.bfloat16
            )
            vec = data.repeat_interleave(8, 0) if k == 2048 else data
            y = torch.cat(
                [
                    torch.bmm(gold[r], z.unsqueeze(-1)).squeeze(-1)
                    for r, z in zip(ids, vec.split(8), strict=True)
                ]
            )
            same(proxy.view().project(data, ids), y)
            if not padded:
                same(op.project(data, ids, stream=True), y)
                if bits == 2 and not walsh and not sign128:
                    # The unused half of a two-bit table may hold arbitrary words.
                    table = op.table.clone()
                    table[1::2].fill_(-1)
                    same(replace(op, table=table).project(data, ids, stream=True), y)
            else:
                with pytest.raises(ValueError, match="Streaming"):
                    op.project(data, ids, stream=True)
                with pytest.raises(ValueError, match="Streaming"):
                    nested.Expert(op, stream=True)
            for bad_flag in (1, None):
                with pytest.raises(ValueError):
                    op.project(data, ids, stream=bad_flag)
            ids[0, :4] = torch.tensor([-1, n, 2**32, -(2**63)], device="cuda")
            bad = op.project(data, ids)
            assert not bad[:4].view(torch.int16).any()
            same(bad[4:], y[4:])
            if not padded:
                same(op.project(data, ids, stream=True), bad)
        for args in ((data, ids.int()), (data.float(), ids), (data, ids[:, :7])):
            with pytest.raises(ValueError):
                op.project(*args)
        for invalid in (
            replace(op, padded=1),
            replace(op, bits=4),
            replace(op, table=op.table[:-1]),
            replace(op, walsh=None),
            replace(op, sign128=None),
            replace(op, sign128=True, pairs=True),
            replace(op, sign128=not sign128),
            replace(op, pairs=True, walsh=True),
            replace(op, low=op.low[:-1]),
            replace(op, padded=not padded),
        ):
            with pytest.raises(ValueError):
                invalid.validate()
        with pytest.raises(ValueError):
            enc.pack(raw, padded=1)


def test_ragged_tail(gb10, same):
    nested = import_module(gb10.__name__ + ".nested")
    mod = nested.lane_tables
    enc = mod.Encoder(grid(3, "cuda"))
    compact = []
    full = []
    for m, k in ((1024, 2048), (2048, 512)):
        raw = enc.encode(torch.randn(8, m, k, device="cuda").bfloat16() * 0.02)
        compact.append(nested.Expert(enc.pack(raw)))
        full.append(nested.Expert(enc.pack(raw, padded=True)))
    x = torch.randn((129, 2048), dtype=torch.bfloat16, device="cuda")
    idx = torch.rand(129, 8, device="cuda").argsort(1)
    gates = torch.rand(129, 8, device="cuda").softmax(-1).bfloat16()

    def apply(pair):
        return nested.routed(x, idx, gates, *pair, torch.nn.functional.silu)

    y = apply(compact)
    assert torch.isfinite(y).all() and y[-1].count_nonzero()
    same(y, apply(full))


@pytest.mark.parametrize("n", [1, 2, 31, 32, 33, 128, 129, 847, 2048])
def test_lane_jobs(gb10, n):
    mod = import_module(gb10.__name__ + ".lane_tables")
    ids = torch.arange(8 * n, device="cuda")
    random = torch.randint(-2, 259, (n * 8,), device="cuda")
    random[:5] = torch.tensor([2**32, -(2**63), 2**63 - 1, 255, 256], device="cuda")
    for flat in (ids % 256, ids * 0 + 255, ids.clamp(max=255), random):
        jobs = mod._groups(flat.view(n, 8)).cpu()
        assert jobs.shape == (min(8 * n, n + 224), 9)
        # The original route index breaks ties in each group only for
        # this independent set comparison. The CUDA sort may order equal
        # labels differently, without changing the expert or the write slot.
        seen = []
        previous = -1
        tail = False
        for row in jobs.tolist():
            e, *cols = row
            if e == -1:
                tail = True
                assert cols == [-1] * 8
                continue
            assert not tail and 0 <= e < 256 and e >= previous
            previous = e
            slots = [j for j in cols if j >= 0]
            assert slots and cols == slots + [-1] * (8 - len(slots))
            seen.extend((e, j) for j in slots)
        gold = [(v, i) for i, v in enumerate(flat.tolist()) if 0 <= v < 256]
        assert sorted(seen) == sorted(gold)
    for bad in (
        ids.int().view(n, 8),
        ids[:n],
        ids[:0].view(0, 8),
        ids.view(n, 8)[:, :7],
        ids.cpu().view(n, 8),
    ):
        with pytest.raises(ValueError):
            mod._groups(bad)


@pytest.mark.parametrize("bits,padded", [(2, False), (3, False), (2, True), (3, True)])
@pytest.mark.parametrize(
    "walsh,sign128",
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["plain", "walsh", "sign128", "walsh128"],
)
def test_lane_grouped(gb10, bits, padded, same, walsh, sign128):
    nested = import_module(gb10.__name__ + ".nested")
    mod = nested.lane_tables
    encoder = mod.Encoder(
        grid(bits, "cuda", walsh, sign128), walsh=walsh, sign128=sign128
    )
    projections = []
    for m, k in ((1024, 2048), (2048, 512)):
        x = torch.randn((8, m, k), device="cuda", dtype=torch.bfloat16) * 0.035
        projections.append(encoder.pack(encoder.encode(x), padded=padded))
    raw = [nested.Expert(op) for op in projections]
    batched = [nested.Expert(op, grouped=True) for op in projections]
    act = torch.nn.functional.silu
    for n in (1, 2, 8, 49, 129, 257):
        data = torch.randn((n, 2048), device="cuda", dtype=torch.bfloat16)
        data[0] = -0.0
        data[-1, ::37] = 2.0**-127
        ids = torch.randint(8, (n, 8), device="cuda")
        ids[0, :5] = torch.tensor([-1, 2**32, 8, 255, -(2**63)], device="cuda")
        if n == 257:
            ids[1:] = 7
        scores = torch.rand(n, 8, device="cuda").softmax(1).bfloat16()

        same(
            nested.routed(data, ids, scores, *batched, act),
            nested.routed(data, ids, scores, *raw, act),
        )
        if n == 49:
            first = projections[0].project(data, ids)
            gate, value = first.chunk(2, -1)
            target = projections[1].project(act(gate) * value, ids)
            same(mod.grouped(data, ids, *projections, act), target)
            assert not target[:5].view(torch.int16).any()
    with pytest.raises(ValueError):
        mod.grouped(data, ids, *reversed(projections), act)
    with pytest.raises(ValueError):
        nested.routed(data, ids, scores, raw[0], batched[1], act)
    with pytest.raises(ValueError):
        mod._groups(torch.zeros(2049, 8, dtype=torch.int64, device="cuda"))
    with pytest.raises(ValueError):
        mod.grouped(data[:, 1:], ids, *projections, act)
    with pytest.raises(ValueError):
        nested.Expert(projections[0], grouped=1)


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize(
    "walsh,sign128",
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["plain", "walsh", "sign128", "walsh128"],
)
def test_stream_routes(gb10, same, bits, walsh, sign128):
    prefix = (
        ("sign128_" + str(8 * bits + 7))
        if sign128
        else ("walsh" if walsh else "lane") + str(bits) + "5"
    )
    nested = import_module(gb10.__name__ + ".nested")
    encoder = nested.lane_tables.Encoder(
        grid(bits, "cuda", walsh, sign128), walsh=walsh, sign128=sign128
    )
    ops = []
    for m, k in ((1024, 2048), (2048, 512)):
        x = torch.randn((8, m, k), device="cuda", dtype=torch.bfloat16) * 0.035
        ops.append(encoder.pack(encoder.encode(x)))
    prior = [nested.Expert(op, grouped=True) for op in ops]
    new = [nested.Expert(op, grouped=True, stream=True) for op in ops]
    act = torch.nn.functional.silu

    def route(pair):
        return nested.routed(data, ids, gates, *pair, act)

    data = torch.randn((1, 2048), device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(8, device="cuda").view(1, 8)
    gates = torch.rand(1, 8, device="cuda").softmax(1).bfloat16()
    with pytest.raises(ValueError, match="streaming"):
        route((prior[0], new[1]))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        route(new)
    graph = torch.cuda.CUDAGraph()
    with (
        gb10.front.observe(graph_only=True) as calls,
        torch.cuda.graph(graph, stream=stream),
    ):
        # Only a decoder-owned capture may enter the projection path.
        with pytest.raises(ValueError, match="independent GB10 rows"):
            route(new)
        capture = gb10.checks._CAPTURING
        mark = capture.set(True)
        try:
            out = route(new)
        finally:
            capture.reset(mark)
        assert not capture.get()
    assert [s for s in calls if s.startswith(prefix)] == [
        f"{prefix}_stream_up",
        f"{prefix}_stream_down",
    ]
    torch.cuda.current_stream().wait_stream(stream)
    for i in range(4):
        if i == 1:
            ids[0, :5] = torch.tensor([2**32, -1, -(2**63), 8, 7], device="cuda")
            data[0, ::13] = -0.0
        if i == 2:
            ids.fill_(7)
            data.mul_(2.0**-126)
        if i == 3:
            ids.fill_(0)
            data.normal_()
        out.fill_(float("nan"))
        graph.replay()
        same(out, route(prior))

    for n in (2, 49, 128, 129):
        data = torch.randn((n, 2048), device="cuda", dtype=torch.bfloat16)
        ids = torch.randint(8, (n, 8), device="cuda")
        gates = torch.rand(n, 8, device="cuda").softmax(1).bfloat16()
        same(route(new), route(prior))

    # Decoder verification calls moe._finish directly. The prompt path
    # above goes through PackedExperts.forward instead.
    moe = import_module(gb10.__name__ + ".moe")
    codes = torch.arange(65536, device="cuda").short().view(torch.bfloat16)
    tables = (act(codes), codes.sigmoid(), None)
    for n in (1, 4, 8, 16):
        x = torch.randn((n, 1, 2048), device="cuda", dtype=torch.bfloat16)
        labels = torch.randint(8, (n, 8), device="cuda")
        labels[0, :2] = 0
        shared = torch.randn_like(x)
        weight = torch.randn(n, device="cuda", dtype=torch.bfloat16)
        scores = torch.rand(n, 8, device="cuda").softmax(1).bfloat16()

        def finish(
            pair, x=x, shared=shared, weight=weight, scores=scores, labels=labels
        ):
            experts = SimpleNamespace(up=pair[0], down=pair[1])
            return moe._finish(
                SimpleNamespace(experts=experts),
                x,
                tables,
                shared,
                weight,
                scores,
                labels,
                None,
            )

        with pytest.raises(ValueError, match="streaming"):
            finish((new[0], prior[1]))
        ref = finish(prior)
        with gb10.front.observe() as dec:
            fresh = finish(new)
        assert [s for s in dec if s.startswith(prefix)] == [
            f"{prefix}_stream_up",
            f"{prefix}_stream_down",
        ]
        same(fresh, ref)


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize(
    "walsh,sign128",
    [(False, False), (True, False), (False, True), (True, True)],
    ids=["plain", "walsh", "sign128", "walsh128"],
)
def test_verification_panel(gb10, same, bits, walsh, sign128):
    prefix = (
        ("sign128_" + str(8 * bits + 7))
        if sign128
        else ("walsh" if walsh else "lane") + str(bits) + "5"
    )
    nested = import_module(gb10.__name__ + ".nested")
    moe = import_module(gb10.__name__ + ".moe")
    encoder = nested.lane_tables.Encoder(
        grid(bits, "cuda", walsh, sign128), walsh=walsh, sign128=sign128
    )
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = gb10.front.qualify(dev)
    assert binding is not None
    ops = []
    for m, k in ((1024, 2048), (2048, 512)):
        raw = encoder.encode(
            torch.randn((16, m, k), device=dev, dtype=torch.bfloat16) * 0.035
        )
        ops.append(encoder.pack(raw))
        for invalid in ({"panel": 1}, {"panel": True, "stream": True}):
            with pytest.raises(ValueError):
                nested.Expert(ops[-1], **invalid)
        with pytest.raises(ValueError):
            nested.Expert(encoder.pack(raw, padded=True), panel=True)
    baseline = [nested.Expert(op, grouped=True) for op in ops]
    active = [nested.Expert(op, grouped=True, panel=True) for op in ops]
    codes = torch.arange(65536, device=dev).short().view(torch.bfloat16)
    tables = (torch.nn.functional.silu(codes), codes.sigmoid(), None)
    for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16):
        x = torch.randn((n, 1, 2048), device=dev, dtype=torch.bfloat16)
        ids = torch.randn((n, 16), device=dev).topk(8, -1).indices.contiguous()
        shared = torch.randn_like(x)
        weight = torch.randn(n, device=dev, dtype=torch.bfloat16)
        scores = torch.rand(n, 8, device=dev).softmax(1).bfloat16()

        def run(
            pair,
            launch=binding,
            data=x,
            selected=ids,
            values=shared,
            weights=weight,
            gates=scores,
        ):
            op = SimpleNamespace(experts=SimpleNamespace(up=pair[0], down=pair[1]))
            return moe._finish(
                op,
                data,
                tables,
                values,
                weights,
                gates,
                selected,
                None,
                lane_binding=launch,
            )

        with pytest.raises(ValueError, match="panels"):
            run([baseline[0], active[1]])
        if n > 1:
            with pytest.raises(ValueError):
                run(active, None)
        with gb10.front.observe() as calls:
            candidate = run(active)
        same(candidate, run(baseline))
        tag = "vector_" if n > 1 else ""
        assert [s for s in calls if s.startswith(prefix)] == [
            f"{prefix}_{tag}up",
            f"{prefix}_{tag}down",
        ]
        assert calls.count("gather_vectors") == int(n > 1)
        if n not in (2, 8, 16):
            continue
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run(active)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            capture = gb10.checks._CAPTURING
            mark = capture.set(True)
            try:
                y = run(active)
            finally:
                capture.reset(mark)
        torch.cuda.current_stream().wait_stream(stream)
        # Replace the routing on every replay. Cover a second job for the
        # same expert and the boundary at eight positions. Poison stale rows.
        for replay in range(5):
            if replay == 0:
                ids.copy_(torch.arange(8, device=dev).expand_as(ids))
            elif replay == 1:
                ids.copy_((torch.arange(8, device=dev) + 8).expand_as(ids))
                x[:, :, ::7] = -0.0
            elif replay == 2:
                ids.copy_(torch.randn((n, 16), device=dev).topk(8, -1).indices)
                x.mul_(2.0**-126)
            elif replay == 3:
                x.normal_()
                ids[:1].copy_(torch.arange(8, device=dev).unsqueeze(0))
            else:
                ids.fill_(15)
            y.fill_(float("nan"))
            graph.replay()
            same(y, run(baseline))


@pytest.mark.parametrize("bits", [2, 3])
def test_walsh_signs(kernel, bits):
    mod = import_module(kernel.__name__ + ".lane_tables")
    levels = grid(bits, "cpu", True)
    # Independent all-symbol table check. Include both encodings of zero.
    tags = torch.arange(16, dtype=torch.int32).repeat_interleave(1 << bits)
    digits = torch.arange(1 << bits, dtype=torch.int32).repeat(16)
    words = digits * 0x11111111
    for j in range(4):
        words |= ((tags >> j) & 1) << (4 * j + 3)
    raw = words.repeat(2048 * 64 // len(words)).view(1, 2048, 64)
    gold = mod.reference(raw, levels, walsh=True)
    decoded = gold.view(-1, 4, 4, 2).transpose(1, 2).reshape(-1, 8)
    masks = mod._sign_masks("cpu").view(16, 8)
    for j, (tag, code) in enumerate(zip(tags.tolist(), digits.tolist(), strict=True)):
        for pos in range(8):
            flip = tag & 1
            for b in range(3):
                flip ^= (tag >> (b + 1)) & (pos >> b) & 1
            value = levels[tag & ~1, code]
            assert (
                int(decoded[j, pos].view(torch.int16)) ^ int(value.view(torch.int16))
            ) & 0xFFFF == flip << 15
            assert masks[tag, pos] == flip * 128
    for bad in [None, 1, 0]:
        with pytest.raises(ValueError, match="boolean"):
            mod.reference(raw, levels, walsh=bad)
    levels[1, 0] = 0.0
    with pytest.raises(ValueError, match="mirrors"):
        mod.reference(raw, levels, walsh=True)


@pytest.mark.parametrize("bits", [2, 3])
def test_sign128_signs(kernel, bits):
    mod = import_module(kernel.__name__ + ".lane_tables")
    levels = grid(bits, "cpu", sign128=True)
    mask = mod._sign_masks("cpu", sign128=True).view(128, 8)
    assert len({tuple(x) for x in mask.tolist()}) == 128
    tags = torch.arange(128, dtype=torch.int32).repeat_interleave(1 << bits)
    symbols = torch.arange(1 << bits, dtype=torch.int32).repeat(128)
    words = symbols * 0x11111111
    for j in range(7):
        words |= ((tags >> j) & 1) << (4 * j + 3)
    raw = words.repeat(2048 * 64 // len(words)).view(1, 2048, 64)
    gold = mod.reference(raw, levels, sign128=True)
    decoded = gold.view(-1, 4, 4, 2).transpose(1, 2).reshape(-1, 8)
    for i, (t, symbol) in enumerate(zip(tags.tolist(), symbols.tolist(), strict=True)):
        signs = [t & 1] + [(t & 1) ^ ((t >> k) & 1) for k in range(1, 7)]
        signs.append(sum(signs) % 2)
        assert sum(signs) % 2 == 0 and mask[t].tolist() == [128 * z for z in signs]
        start = int(levels[t & ~1, symbol].view(torch.int16))
        assert [((start ^ int(v)) & 65535) for v in decoded[i].view(torch.int16)] == [
            z << 15 for z in signs
        ]
    repeat = mod._sign_masks("cpu", sign128=True, walsh=True).view(128, 8)
    assert torch.equal(repeat, mod._sign_masks("cpu").view(16, 8).repeat(8, 1))
    other = mod.reference(raw, levels, walsh=True, sign128=True)
    second = other.view(-1, 4, 4, 2).transpose(1, 2).reshape(-1, 8)
    for i, (t, symbol) in enumerate(zip(tags.tolist(), symbols.tolist(), strict=True)):
        start = int(levels[t & ~1, symbol].view(torch.int16))
        assert [((start ^ int(v)) & 65535) for v in second[i].view(torch.int16)] == [
            z << 8 for z in repeat[t].tolist()
        ]
    with pytest.raises(ValueError):
        mod.reference(raw, levels)
    levels[1, 0] = 0.0
    with pytest.raises(ValueError, match="mirrors"):
        mod.reference(raw, levels, sign128=True)


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("walsh", [False, True])
def test_sign128_bounds(gb10, same, bits, walsh):
    """All launch geometries, including the last metadata word of the last expert."""
    mod = import_module(gb10.__name__ + ".lane_tables")
    dev = torch.device("cuda", torch.cuda.current_device())
    enc = mod.Encoder(grid(bits, dev, sign128=True), sign128=True, walsh=walsh)
    binding = gb10.front.qualify(dev)
    assert binding is not None
    ids = torch.arange(8, device=dev).roll(1).repeat(2, 1)
    x = torch.randn((2, 2048), device=dev, dtype=torch.bfloat16)
    ops = []
    bases = []
    for m, k in ((1024, 2048), (2048, 512)):
        raw = enc.encode(torch.randn((1, 8, k), device=dev).clamp(-6, 6).bfloat16())
        raw = raw.repeat(8, m // 8, 1)
        # Populate every index and carry a nonzero value in the last tag.
        index = torch.arange(raw.numel(), device=dev, dtype=torch.int32).view_as(raw)
        raw &= 0x77777777
        for j in range(7):
            raw |= ((index >> j) & 1) << (4 * j + 3)
        op = enc.pack(raw)
        wide = enc.pack(raw, padded=True)
        ops.append(op)
        bases.append(wide)
        # One independent integer reconstruction of a full 224-bit stripe
        # at each end. Padded layout stores four canonical words per lane.
        first = bits * raw.numel() // 4
        tail = op.low[first:].view(-1, 7)
        rows = wide.low.view(-1, 32)
        for idx in (0, -1):
            expected = sum(
                ((v >> (4 * j + 3)) & 1) << (i * 7 + j)
                for i, v in enumerate(rows[idx].tolist())
                for j in range(7)
            )
            actual = sum(
                (v & 0xFFFFFFFF) << (i * 32) for i, v in enumerate(tail[idx].tolist())
            )
            assert expected == actual
    panel, packed = mod._panel(binding, x, ids, *ops)
    for i, data in enumerate(
        (x, torch.randn((16, 512), device=dev, dtype=torch.bfloat16))
    ):
        expected = bases[i].project(data, ids)
        same(expected, ops[i].project(data, ids))
        same(expected, ops[i].project(data, ids, stream=True))
        # Decode one position with a new route vector on every replay.
        # A context change only affects future captures.
        prefix = f"sign128_{8 * bits + 7}_"
        side = ("up", "down")[i]
        single = data[: 1 if i == 0 else 8]
        direct = ids[:1].clone()
        unaligned = torch.empty(514, dtype=torch.int32, device=dev)[2:]
        unaligned.copy_(ops[i].table)
        shifted = replace(ops[i], table=unaligned)
        assert unaligned.data_ptr() % 16 == 8
        with mod.single_route_tables(down_only=True), gb10.front.observe() as selected:
            same(expected[:8], ops[i].project(single, direct))
            with mod.single_route_tables():
                same(expected[:8], ops[i].project(single, direct))
            same(expected[:8], ops[i].project(single, direct))
            same(expected[:8], shifted.project(single, direct))
        chosen = prefix + ("token_" if i else "") + side
        assert [s for s in selected if s.startswith(prefix)] == [
            chosen,
            prefix + "token_" + side,
            chosen,
            prefix + side,
        ]
        with mod.single_route_tables(), gb10.front.observe() as names:
            same(expected[:8], ops[i].project(single, direct))
            same(expected, ops[i].project(data, ids))
            same(expected[:8], shifted.project(single, direct))
            with mod.single_route_tables(False):
                same(expected[:8], ops[i].project(single, direct))
            same(expected[:8], ops[i].project(single, direct, stream=True))
            same(expected[:8], ops[i].project(single, direct))
        assert [s for s in names if s.startswith(prefix)] == [
            prefix + suffix + side
            for suffix in ("token_", "", "", "", "stream_", "token_")
        ]
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with mod.single_route_tables(), torch.cuda.graph(graph, stream=stream):
            capture = gb10.checks._CAPTURING
            mark = capture.set(True)
            try:
                replayed = ops[i].project(single, direct)
            finally:
                capture.reset(mark)
        torch.cuda.current_stream().wait_stream(stream)
        for route in ([7] * 8, [-1, 0, 4, 7, 8, 257, 1, 1], list(range(8))):
            direct.copy_(torch.tensor([route], device=dev))
            replayed.fill_(float("nan"))
            graph.replay()
            same(bases[i].project(single, direct), replayed)
        # Both vector kernels consume transposed 4x4 tiles of BF16
        # pairs. gather_vectors produces these for up, and _activate
        # does the same for down. Compare against unpermuted inputs
        # in the streaming, compact and independently padded paths.
        vectors = data.view(-1, 4, 4, 2).transpose(1, 2).contiguous().view_as(data)
        if i == 0:
            same(vectors, packed)
        same(expected, panel(packed if i == 0 else vectors, i == 0))
    same(
        mod.grouped(x, ids, *ops, torch.nn.functional.silu),
        mod.grouped(x, ids, *bases, torch.nn.functional.silu),
    )


def test_single_route_option(kernel):
    mod = import_module(kernel.__name__ + ".lane_tables")
    for on, down in ((False, True), (True, 1), (0, False), (None, None)):
        with pytest.raises(ValueError), mod.single_route_tables(on, down_only=down):
            pass
    assert not mod._SINGLE_ROUTE.get()
