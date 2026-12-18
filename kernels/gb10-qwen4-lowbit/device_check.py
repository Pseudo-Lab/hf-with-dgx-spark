"""Exercise packaged CUDA Rust and Triton kernels under Compute Sanitizer.

Small deterministic inputs start on the host, so initialization checks do
not rely on a device writer excluded by a kernel-name filter. This smoke
test does not replace numeric comparisons in the GPU test suites.
"""

import argparse
import importlib
from pathlib import Path
from types import SimpleNamespace

import torch
from cuda.bindings import driver as cu
from kernels import get_local_kernel


def tensor(*shape, dtype=torch.bfloat16):
    return torch.randn(shape, dtype=dtype, device="cpu").cuda()


def output(*shape, dtype=torch.bfloat16):
    return torch.empty(shape, device="cuda", dtype=dtype)


@torch.inference_mode()
def embedding_cases(low):
    api = importlib.import_module(low.__name__ + ".embeddings")
    x = tensor(8, 2048)
    x[1].zero_()
    x[3].fill_(2**-7)
    tokens = api._Tokens(x)
    classic = low.trellis.Table(1536, 3, x.device)
    classic.weight.fill_(47)
    classic.high.fill_(113)
    classic.scale.zero_()
    classic.scale[10:530].fill_(0.2)
    classic.scale[1024:].fill_(-0.2)
    grams = api._Grams(classic)
    grams._scales()
    ids = torch.tensor([-1, 0, 1, 3, 7, 8, 513, 529, 1023, 1535, 1536], device=x.device)
    tokens(ids)
    grams(ids)


@torch.inference_mode()
def pack_cases(low):
    # Incomplete final CTA, signed zeros and both early and late literals.
    bits = torch.arange(7 * 128, dtype=torch.int32).remainder(128).short().view(7, 128)
    bits[0, 1] = -1
    bits[3, 4] = 32767
    bits[-1, 3] = -32768
    x = bits.view(torch.bfloat16).cuda()
    table = low.lossless.VerbatimEmbedding(7, x.device)
    table.fill((x[:2], x[2:]), rust_pack=True)
    if not torch.equal(
        table.reference().view(torch.int16).reshape_as(bits), x.view(torch.int16)
    ):
        raise RuntimeError("Lossless storage changed bits")


def _reuse_ids():
    # Preserve the histogram thresholds, with distinct experts for all
    # eight assignments in a row. Each run is no longer than the number
    # of tokens, so its members occupy different rows in the transpose.
    counts = [1, 16, 17, 22, 32, 33, 64, 65, 80, 81, 109] + [100] * 4
    labels = torch.repeat_interleave(torch.arange(len(counts)), torch.tensor(counts))
    ids = labels.view(8, -1).T.contiguous()
    assert ids.size(0) >= max(counts)
    assert (ids[:, 1:] > ids[:, :-1]).all().item()
    return ids


@torch.inference_mode()
def reuse_cases(low, context, index):
    api = importlib.import_module(low.__name__ + ".reuse")
    b = (*low.front._functions(context, index), low.front._launch)
    # Exercise all six job kinds, including mixed hits inside the same tile.
    ids = _reuse_ids().cuda()
    x = tensor(len(ids), 2048)
    gates = tensor(len(ids), 8)
    order, plan = low.kernels.schedule(ids, checked=True)
    s = api._stamps(b, ids, gates, order, plan)
    old = api._Record(x.clone(), s, x.clone())
    x[::5, 47] = 2.0
    gates[-1, -1] = -0.0
    now = api._stamps(b, ids, gates, order, plan)
    selected, hits, count = api._filter(b, x, now, old, order, plan)
    assert 0 < count < len(ids)
    assert hits.sum().item() == count
    for k, size in enumerate(selected[2][:6]):
        assert selected[1][k][:size].ge(0).all().item()

    hits, work = api._compare(b, x, now, old)
    misses = work[6].item()
    patched, compact = api._compact(b, hits, order, now, plan, misses)
    cold = ~hits[order // 8]
    expected = order[cold]
    assert torch.isin(expected, patched).all().item()
    assert compact[2][6] == patched.numel()

    # One upper-half tile at the very end of the 32K route set.
    length = 32768
    offsets = torch.arange(1, 9, device="cuda", dtype=torch.int32) * length
    order = torch.arange(8 * length, device="cuda", dtype=torch.long)
    misses = torch.ones(length, device="cuda", dtype=torch.bool)
    misses[-1] = False
    jobs = torch.tensor(
        [(1 << 21) | (255 << 8) | 7, 7], device="cuda", dtype=torch.int32
    )
    kept = torch.empty_like(jobs)
    totals = torch.zeros(7, dtype=torch.int32, device="cuda")
    b[2](
        b[1]["expert_filter"],
        2,
        32,
        offsets,
        order,
        misses,
        jobs,
        kept,
        totals,
        control=5,
    )
    assert totals[5].item() == 1 and kept[0].item() == jobs[0].item()


def binary_cases(binary, context, index, launch):
    f = binary._functions(context, index)[1]
    x = tensor(8, 2048)
    for g in (128, 256):
        weights = torch.randn(32, 2048, dtype=torch.bfloat16, device="cpu")
        words, scales = (t.cuda() for t in binary._pack(weights, g))
        for d in range(1, 9):
            n = d * (2048 // g)
            q = output(d, 2048, dtype=torch.int8)
            scale = output(n, dtype=torch.float32)
            offset = output(n, dtype=torch.int32)
            launch(f[f"input{g}"], n, 32, x, q, scale, offset)
            launch(
                f[f"rank{g}_{d}"], 1, 64, words, scales, q, scale, offset, output(d, 32)
            )

    # Vector-load layout and partially filled mask tiles. The full
    # vocabulary exercises the largest block-wide prefix.
    words, scales = binary._pack(torch.randn(32, 2048, dtype=torch.bfloat16), 256)
    q = output(1, 2048, dtype=torch.int8)
    scale = output(8, dtype=torch.float32)
    offset = output(8, dtype=torch.int32)
    launch(f["input_tile"], 8, 32, x, q, scale, offset)
    launch(
        f["rank_tile"],
        1,
        64,
        words.view(-1, 8, 4, 32).transpose(-1, -2).contiguous().cuda(),
        scales.cuda(),
        q,
        scale,
        offset,
        output(1, 32),
    )
    for rows in (15296, 72480, 248320):
        candidate = tensor(1, rows)
        binary._select128(candidate, f)
        binary._select128(torch.zeros(1, rows, dtype=torch.bfloat16).cuda(), f)


def block_cases(block, context, index, launch):
    code = block._kernels(context, index)
    for k, warps in ((2048, 4), (2048, 8), (6144, 8)):
        q = output(8, k, dtype=torch.int8)
        sx = output(8, k // 128, dtype=torch.float32)
        launch(code["act128"], sx.numel() // 4, 128, tensor(8, k), q, sx)
        for bits in (4, 8):
            weights = torch.randn(32, k, dtype=torch.bfloat16, device="cpu")
            w, sw = (v.cuda() for v in block._pack(weights, bits))
            launch(
                code[f"block{k}_{bits}_{warps}"],
                2,
                warps * 32,
                w,
                sw,
                q,
                sx,
                output(8, 32),
            )


def vector_cases(binary, context, index, launch):
    # Allocate two tiny output tiles for each entry point. Use the front
    # of expert 0 for both routed calls. GPU unit tests also take ID 255.
    code = binary.block._kernels(context, index)
    for shape, (tag, warps, n) in binary.vector._SHAPES.items():
        k = shape[-1]
        q = output(n, k, dtype=torch.int8)
        sx = output(n, k // 128, dtype=torch.float32)
        launch(code["act128"], sx.numel() // 4, 128, tensor(n, k), q, sx)
        ids = torch.zeros(8, dtype=torch.int64, device="cpu").cuda()
        for bits in (4, 8):
            w, sw = (
                v.cuda()
                for v in binary.block._pack(
                    torch.randn(32, k, dtype=torch.bfloat16, device="cpu"), bits
                )
            )
            fn = binary.vector._resolve(context, index, f"vec_{tag}_{bits}_{warps}")
            launch(fn, 2, warps * 32, w, sw, q, sx, output(32), ids)


def routing(front, context, index, launch):
    binding = (*front._functions(context, index), launch)
    # An expert shared by all rows produces one job per group of eight.
    for n in (2, 7, 8, 9, 10, 12, 16, 17, 19, 32, 48, 63, 64, 65, 127, 128):
        labels = torch.arange(8, device="cpu").repeat(n, 1).cuda()
        front._gather(binding, labels)
        if n > 16:
            front._compact(binding, front._gather(binding, labels, tile=32))
        if 16 < n <= 64:
            for mask in (0, -1, -(1 << 63), 0x5555555555555555):
                live = torch.tensor([mask], dtype=torch.int64, device="cpu").cuda()
                front._gather(binding, labels, live)
                front._compact(binding, front._gather(binding, labels, live, tile=32))
    if not front._check_dense_jobs(binding, labels.device, True):
        raise RuntimeError("Invalid full or sparse routing table")
    n = 17
    p = torch.randperm(8 * n, device="cpu").cuda()
    values, inverse = front._fanout(binding, tensor(n, 2048), p)
    front._reduce(binding, values, tensor(n, 8), inverse)
    # Cover side-table and direct restoration, the first and last row,
    # a partial final tile and a nonzero expert prefix.
    for name, m, k, rows, step in (
        ("mid_up", 1024, 2048, 59, 32),
        ("mid_down", 2048, 512, 31, 32),
        ("wide_up", 1024, 2048, 85, 64),
    ):
        total = 2 * m * k
        low = torch.full((total,), 130, dtype=torch.uint8, device="cpu").cuda()
        high = torch.full((total // 8,), 129, dtype=torch.int32, device="cpu").cuda()
        codes = torch.full((total // 128,), 60, dtype=torch.int32, device="cpu")
        codes[1::3] = -1
        side = torch.full((128,), 63, dtype=torch.uint8, device="cpu").cuda()
        offsets = torch.tensor([1, 1 + rows], dtype=torch.int32, device="cpu").cuda()
        jobs = torch.tensor(
            [1 + 256 * i for i in range((rows + step - 1) // step)],
            dtype=torch.int32,
            device="cpu",
        ).cuda()
        threads = 64 if step == 64 else 128
        launch(
            binding[1][name],
            m // (threads // 2),
            threads,
            tensor(rows + 1, k),
            low,
            high,
            codes.cuda(),
            side,
            offsets,
            jobs,
            output(rows + 1, m),
            rows=len(jobs),
        )


def ring_cases(low):
    ring = importlib.import_module(low.__name__ + ".ring")
    for bits in (2, 3):
        args = (
            tensor(8, 32),
            tensor(8, 32, dtype=torch.float32),
            tensor(8, 32, dtype=torch.float32),
            tensor(2, dtype=torch.float32),
            tensor(16 << bits, dtype=torch.float32),
            bits,
        )
        if not torch.equal(ring.encode(*args), ring.encode(*args, paired=False)):
            raise RuntimeError("Two-pass search changed cyclic symbols")
        if bits == 3:
            corrected = ring.encode(*args, correction=torch.zeros_like(args[1]))
            if not torch.equal(corrected, ring.encode(*args)):
                raise RuntimeError("Zero residual changed cyclic symbols")


@torch.inference_mode()
def residual_cases(low):
    # Entire 128-column rings, two experts, every scale tag and the high
    # sign bit in the code. Initialize all data before host-to-device copy.
    ref = importlib.import_module(low.__name__ + ".refine")
    coded = importlib.import_module(low.__name__ + ".parity")
    ops = importlib.import_module(low.__name__ + ".kernels")
    alt = importlib.import_module(low.__name__ + ".refine_matrix")
    coded.match_h16(tensor(4, 16, dtype=torch.float32))
    for bits in (2, 3):
        for k in (512, 2048):
            w = ref.trellis.Expert((2, 16, k), bits, 128, "cpu", cyclic=True)
            w.scale.uniform_(-1, 1)
            w.column.uniform_(0.25, 1.75)
            w.low.random_(-32768, 32768)
            if bits == 3:
                w.high.random_(-32768, 32768)
            code = torch.empty(2, 16, k // 32, dtype=torch.int32, device="cpu")
            code.random_(-(1 << 31), 1 << 31)
            mode = torch.arange(w.scale.numel(), device="cpu").view_as(w.scale) % 16
            tag, _ = ref._metadata(w.scale.float().abs(), mode)
            z = ref.Refined(w, code, tag)
            gold = z.reference()
            got = z.cuda().restore()
            if not torch.equal(gold.view(torch.int16), got.cpu().view(torch.int16)):
                raise RuntimeError("Residual decoder changed BF16 bits")
            words = ref._pack24(code.view(2, 16, k // 128, 4))
            t = ref.Refined(w.cpu(), words.flatten(-2), (mode + 160).byte(), trim=True)
            gold = t.reference()
            got = t.cuda().restore()
            if not torch.equal(gold.view(torch.int16), got.cpu().view(torch.int16)):
                raise RuntimeError("Trimmed decoder changed BF16 bits")

            for scheme in coded.SCHEMES:
                tag = (
                    (mode + 160).byte()
                    if scheme == "e4"
                    else torch.empty(0, dtype=torch.uint8, device="cpu")
                )
                z = coded.Coded(w.cpu(), words, tag, scheme)
                gold = z.reference()
                z.cuda()
                for value in (z.restore(), alt.restore(z)):
                    if not torch.equal(
                        gold.view(torch.int16), value.cpu().view(torch.int16)
                    ):
                        raise RuntimeError("Parity decoder changed BF16 bits")
                if bits == 3:
                    labels = (
                        torch.arange(8, dtype=torch.int64, device="cpu")
                        .remainder(2)
                        .cuda()
                    )
                    ops.unpack(z, torch.tensor([1, -1], device="cpu").cuda())
                    # Use each full output dimension. The bmm contract
                    # does not extend to a small decoder-only fixture.
                    m = 2048 if k == 512 else 1024
                    raw = ref.trellis.Expert((2, m, k), 3, 128, "cpu", cyclic=True)
                    raw.low.random_(-32768, 32768)
                    raw.high.random_(-32768, 32768)
                    raw.scale.uniform_(-1, 1)
                    raw.column.uniform_(0.25, 1.75)
                    z = coded.Coded.empty(raw, scheme)
                    z.code.random_(-(1 << 31), 1 << 31)
                    z.tag.random_(0, 256)
                    z.cuda()
                    x = tensor(8 if k == 512 else 1, k)
                    ops.project(x, z, labels)
                    ops.project(x, z, labels, labels.sort())
                    # Both singleton and multi-row jobs occur within 16 rows.
                    ids = torch.tensor([0, 1, 1, 1], device="cpu").cuda()
                    _, plan = ops.schedule(ids)
                    ops.grouped(tensor(4, k), z, plan)

    h = importlib.import_module(low.__name__ + ".hproj")
    for m, k in ((1024, 2048), (2048, 512)):
        raw = ref.trellis.Expert((2, m, k), 3, 128, "cpu", cyclic=True)
        raw.scale.uniform_(-1, 1)
        raw.column.uniform_(0.25, 1.75)
        raw.low.random_(-32768, 32768)
        raw.high.random_(-32768, 32768)
        z = coded.Coded.empty(raw, "h16")
        z.code.random_(-(1 << 31), 1 << 31)
        z.cuda()
        h.transform(z)
        labels = torch.tensor(
            [0, 1, -1, 1 << 32, 1, -(1 << 32), 0, 2], dtype=torch.int64, device="cpu"
        ).cuda()
        x = tensor(8 if k == 512 else 1, k)
        ops.project(x, z, labels)
        routes = torch.tensor(
            [[0, 0, 2, 4, 6, 8, 10, 12, 14], [1, 1, 3, 5, 7, 9, 11, 13, 15]]
            + [[-1] * 9] * 14,
            device="cpu",
            dtype=torch.int32,
        ).cuda()
        slots = torch.tensor([0, 1] * 8, device="cpu", dtype=torch.int64).cuda()
        y = h.project(tensor(16 if k == 512 else 2, k), z, slots, mapped=routes)
        y.cpu()
        h.audit_weights(z)
        for shared in (False, True):
            h.transform(z, table=not shared, shared=shared)
            h.audit_weights(z)
            ops.project(x, z, labels)
            h.project(tensor(16 if k == 512 else 2, k), z, slots, mapped=routes).cpu()


def cyclic_cases(low):
    tc = importlib.import_module(low.__name__ + ".trellis")
    ops = importlib.import_module(low.__name__ + ".kernels")
    # Exercise reads across both ends of the path and panel boundary.
    labels = torch.zeros(8, dtype=torch.int64, device="cpu").cuda()
    for bits in (2, 3):
        for k in (512, 2048):
            raw = tensor(1, 16, k)
            prior = torch.ones(1, k, dtype=torch.float32, device="cpu").cuda()
            w = tc.pack(raw, bits, 128, prior, cyclic=True)
            x = tensor(8 if k == 512 else 1, k)
            for fragments in (False, True):
                if fragments:
                    ops.fragments.transform(w)
                ops.unpack(w)
                ops.project(x, w, labels)


def exponent_cases(low, context, index):
    """Exercise the encoder, side table and every reduction in exponent mode."""
    import importlib

    mod = importlib.import_module(low.__name__ + ".exponent")
    binding = (*low.front._functions(context, index), low.front._launch)
    panels = importlib.import_module(low.__name__ + ".gate_kv")
    activation = tensor(65536)
    for rows in (1152, 1280, 1664):
        raw = torch.full((rows, 2048), 0.015625, dtype=torch.bfloat16, device="cpu")
        raw[0].zero_()
        packed = panels.Rows(raw.cuda(), binding)
        for length in (1, 2, 3, 5, 7, 8, 9, 11, 13, 15, 16):
            packed.project(tensor(length, 2048), activation if rows == 1280 else None)
    qkv = importlib.import_module(low.__name__ + ".qkv")
    base = torch.full(qkv.QKV.shape, 0.015625, dtype=torch.bfloat16, device="cpu")
    base[0, 0].zero_()
    base[-1, -1, -1] = -0.0
    for vectorized in (False, True):
        weight = qkv.QKV(base.cuda(), binding, vectorized=vectorized)
        for n in (1, 2, 3, 5, 7, 8, 9, 11, 13, 15, 16):
            weight.linear(tensor(n, 2048))
        for kind in ("in_proj_z", "q_proj", "out_proj"):
            shape = qkv.EXTRA[kind]
            raw = torch.full(shape, 0.015625, dtype=torch.bfloat16, device="cpu")
            raw[0, 0].zero_()
            raw[-1, -1, ::8] = -0.0
            projection = qkv.Projection(raw.cuda(), binding, vectorized=vectorized)
            if shape[-1] == 4096:
                x = tensor(1, 4097).view(-1)[1:].view(1, 4096)
                for mode in (False, True):
                    projection.share_input = mode
                    projection.linear(x)
            if not vectorized and shape[-1] == 2048:
                for n in (17, 32):
                    x = tensor(n, 2048)
                    if kind == "in_proj_z":
                        qkv.panel(x, weight, projection)
                    else:
                        qkv.panel(x, projection)
            for n in (1, 2, 3, 5, 7, 8, 9, 11, 13, 15, 16):
                x = tensor(n, shape[-1])
                projection.linear(x)
                if kind == "in_proj_z":
                    qkv.joint(x, weight, projection)
    weights = []
    plain = []
    for m, k in ((1024, 2048), (2048, 512)):
        raw = torch.full((1, m, k), 0.015625, dtype=torch.bfloat16, device="cpu")
        raw[0, 0, ::16] = 0.0
        raw[0, -1, -1] = -0.0
        raw[0, 1, 7::128] = 1.0
        for paired, vectorized in ((False, False), (True, False), (True, True)):
            obj = mod.Exponents(
                raw.cuda(), binding, paired=paired, vectorized=vectorized
            )
            if not paired:
                plain.append(obj)
            if vectorized:
                weights.append(obj)
            labels = torch.zeros((1, 8), dtype=torch.long, device="cpu").cuda()
            obj.project(tensor(1 if k == 2048 else 8, k), labels)
            for n in (17, 64, 65, 128):
                obj.project(tensor(n if k == 2048 else 8 * n, k), labels.repeat(n, 1))
                if not paired:
                    routes = labels.repeat(n, 1)
                    jobs = low.front._gather(binding, routes, tile=32)
                    obj.project(
                        tensor(n if k == 2048 else 8 * n, k), routes, mapped=jobs
                    )
            # Two complete, disjoint eight-slot jobs with a single stored expert.
            plan = torch.full((16, 9), -1, dtype=torch.int32, device="cpu")
            plan[:2, 0] = 0
            plan[:2, 1:] = torch.arange(16, device="cpu").view(2, 8)
            obj.project(
                tensor(2 if k == 2048 else 16, k),
                labels.repeat(2, 1),
                mapped=plan.cuda(),
            )
            shift = int(k == 512)
            for part, count, span in (
                (0, 1, 1),
                (1, 15, 16),
                (2 + shift, 29, 32),
                (4 + shift, 85, 64),
            ):
                num = (count + span - 1) // span
                jobs = [None] * 6
                jobs[part] = (
                    torch.arange(num + 1, dtype=torch.int32, device="cpu") * 256
                ).cuda()
                sizes = [0] * 6 + [count, count]
                # The sentinel block must not touch an expert or an output.
                jobs[part][-1] = -1
                sizes[part] = num + 1
                offsets = torch.tensor([count], dtype=torch.int32, device="cpu").cuda()
                obj.grouped(tensor(count, k), (offsets, jobs, sizes, 32, 64))

            # Slot e has one stored matrix. Read private runs from three
            # distinct prompts, including the high bits of a second subtile.
            offsets = torch.zeros(769, device="cpu", dtype=torch.int32)
            offsets[256:512] = 1
            offsets[512:768] = 20
            offsets[768] = 85
            offsets = offsets.cuda()
            inputs, result = tensor(85, k), output(85, m)
            for shape, row_ids in (
                ("one", [256]),
                ("mid", [2 << 16]),
                ("long", [3 << 16, (3 << 16) + 256]),
            ):
                keys = torch.tensor(row_ids, dtype=torch.int32, device="cpu").cuda()
                binding[2](
                    binding[1][f"{obj._family}_{shape}_{obj.suffix}"],
                    m // 32,
                    64,
                    inputs,
                    obj.low,
                    obj.high,
                    obj.literals,
                    offsets,
                    keys,
                    result,
                    rows=len(row_ids),
                )
    # Masking deliberately leaves parts of both projection buffers
    # unwritten. Initcheck must cover the downstream consumers as well.
    moe = importlib.import_module(low.__name__ + ".moe")
    for tile, table in ((8, weights), (32, plain)):
        op = SimpleNamespace(experts=SimpleNamespace(up=table[0], down=table[1]))
        for n, mask in [
            (17, 0),
            (50, 0x2222222222222),
            (64, -(1 << 63)),
            (64, 14),
            (64, 6),
        ]:
            ids = torch.zeros((n, 8), dtype=torch.int64, device="cpu").cuda()
            live = torch.tensor([mask], dtype=torch.int64, device="cpu").cuda()
            mapped = low.front._gather(binding, ids, live, tile=tile)
            moe._finish(
                op,
                tensor(n, 1, 2048),
                (activation, activation, None),
                tensor(n, 2048),
                tensor(n),
                tensor(n, 8, dtype=torch.float32),
                ids,
                mapped,
                live=live,
            )


def projections(low, context, index):
    # Keep the tiny buffers on the CPU until they are fully initialized.
    # Exercise every PTX specialization, including the extra internal lanes
    # of the 10- and 12-row vector variants and both lossless block types.
    from types import SimpleNamespace

    binding = (*low.front._functions(context, index), low.front._launch)
    t, m = 4, 16
    for bits in (4, 8, 12):
        for k, widths in low.pairs.WIDTHS.items():
            count = t * m * k

            def full(length, kind, value):
                return torch.full((length,), value, dtype=kind, device="cpu").cuda()

            w = SimpleNamespace(shape=(t, m, k), bits=bits, lane_words=True)
            if bits == 4:
                w.low = full(count // 8, torch.int32, 0x135729)
                w.group = 32
                w.scale = full(count // 32, torch.float16, 0.0625)
                w.bias = full(count // 32, torch.float16, -0.25)
                w.column = full(t * k, torch.float16, 0.5)
            elif bits == 8:
                w.low = full(count, torch.int8, -14)
                w.scale = full(count // 128, torch.float16, 0.0625)
            else:
                w.low = full(count, torch.uint8, 91)
                w.high = full(count // 8, torch.int32, 0x1ABC)
                tags = torch.full((count // 128,), 60, dtype=torch.int32, device="cpu")
                tags[1::2] = -1
                w.tags = tags.cuda()
                w.literals = full(128, torch.uint8, 61)
            for d in widths:
                if low.pairs.shape(bits, k, d) is not None:
                    x = tensor(d, 1, k)
                    low.pairs._project(binding, x, w, d)
                    if bits == 4:
                        low.pairs._project(binding, x, w, d, grouped=False)


def prefix_ops(f, launch, quick):
    # Three 128-key tiles exercise first, intermediate and final updates.
    # Issue all heads in the memory check and retain one for race checks.
    n = 384
    q = tensor(16, n, 256)
    k = tensor(2, n, 256)
    v = tensor(2, n, 256)
    masks = torch.full((3, n), -1, dtype=torch.int32).cuda()
    for name in ("attend", "attend_prefetch"):
        launch(
            f[name],
            n // 32,
            128,
            q,
            k,
            v,
            masks,
            output(n, 16, 256),
            rows=1 if quick else 16,
        )

    # Launch all rows for the paired-head permutation. The second tile
    # is completely empty. Exercise all four individually missing panels
    # and a single selected row among 32 as well.
    for pattern in ("all", "mixed"):
        if pattern == "mixed":
            masks[0] = 0x00FF00FF
            masks[0, 31::32] = 0x00000100
            masks[1] = 0
            masks[2] = -16711936
        launch(
            f["attend_sparse"],
            n // 32,
            128,
            q,
            k,
            v,
            masks,
            output(n, 16, 256),
            rows=16,
        )
        for symbol, width in (("attend_short_tail", 16), ("attend_sparse_tail", 32)):
            launch(
                f[symbol],
                (n - 128) // width,
                128,
                q,
                k,
                v,
                masks,
                output(n, 16, 256),
                rows=1 if quick else 16,
                control=128,
            )
    masks.fill_(-1)

    # Match 128-key boundaries from the exact packed word counts. Also
    # enter the atomic path and test a suffix with a live final tile.
    for other in (q, tensor(16, n, 256)):
        length = torch.tensor([n], dtype=torch.int32).cuda()
        launch(
            f["common_qsa"],
            n // 32,
            128,
            q,
            k,
            v,
            masks,
            other,
            k,
            v,
            masks,
            length,
            rows=16,
        )
        if length.item() != (n if other is q else 0):
            raise RuntimeError("Invalid QSA match")
    launch(
        f["attend_tail"],
        (n - 128) // 32,
        128,
        q,
        k,
        v,
        masks,
        output(n, 16, 256),
        rows=1 if quick else 16,
        control=128,
    )

    p = 128
    x = tensor(p, 8192)
    g = tensor(p, 32, dtype=torch.float32)
    b = tensor(p, 32)
    c = tensor(32, p, dtype=torch.float32)
    for other in (x, tensor(p, 8192)):
        changed = torch.tensor([0], dtype=torch.int32).cuda()
        launch(f["delta_equal"], p, 256, x, g, b, c, other, g, b, c, changed)
        if changed.item() != int(other is not x):
            raise RuntimeError("Invalid DeltaNet prefix comparison")

    # Endpoints and a partial block of deferred DeltaNet records.
    for n, capacity in ((3, 8), (8, 8), (16, 16)):
        launch(
            f[f"verify{capacity}"],
            1 if quick else 512 // capacity,
            32 * capacity,
            tensor(n, 8192),
            tensor(n, 2, 32),
            tensor(32, 128, 128, dtype=torch.float32),
            output(n, 32, 128),
            output(n, 32, 260, dtype=torch.float32),
            tensor(1, 32, dtype=torch.float32),
            torch.zeros(65536, device="cuda", dtype=torch.int32),
            tensor(65536),
            control=n,
        )

    # Exercise the dense and sparse portions of lossless checkpoints.
    raw = torch.full((8192,), 0x3900, dtype=torch.int16)
    raw[::64] = -32768
    expected = raw.cuda()
    data = output(3072, dtype=torch.int32)
    extra = output(256, dtype=torch.int32)
    count = torch.zeros(1, dtype=torch.int32, device="cuda")
    launch(f["save_bf12"], 4, 256, expected, data, extra, count, control=57)
    if count.item() != 128:
        raise RuntimeError("Unexpected checkpoint exceptions")
    ctrl = (8192 << 32) | 128
    restored = output(8192, dtype=torch.int16)
    launch(f["read_bf12"], 4, 256, data, restored, control=57)
    launch(f["fix_bf12"], 1, 256, restored, extra, control=ctrl)
    check = torch.zeros(2, dtype=torch.int32, device="cuda")
    launch(f["match_bf12"], 4, 256, restored, data, check, control=57)
    launch(f["test_bf12"], 1, 256, restored, extra, check, control=ctrl)
    if check.tolist() != [128, 0] or not torch.equal(expected, restored):
        raise RuntimeError("Changed stored BF16 words")

    chunks = 2 if quick else 128

    def matrix(*shape):
        return tensor(chunks, *shape, dtype=torch.float32)

    q, k, kb = (matrix(64, 128) for _ in range(3))
    mq, mk = matrix(64), matrix(64)
    pair = matrix(64, 64)
    system, intra = (output(chunks, 64, 64, dtype=torch.float32) for _ in range(2))
    launch(f["equations"], chunks, 256, q, k, kb, mq, mk, pair, system, intra)
    launch(
        f["solve"],
        chunks,
        128,
        system,
        kb,
        output(chunks, 128, 64, dtype=torch.float32),
    )

    # A partial last chunk, including a real update between two barriers.
    # One CTA is sufficient for races. Check all 32 heads and the final
    # state address for initialization and memory errors.
    groups = 2 if quick else 5
    n = 64 * (groups - 1) + 1

    def fp32(*shape):
        return tensor(32, *shape, dtype=torch.float32)

    launch(
        f["delta_scan"],
        1 if quick else 128,
        128,
        fp32(groups, 64, 128),
        fp32(groups, 64, 128),
        fp32(groups, 128, 64),
        fp32(groups, 128, 64),
        fp32(groups, 64, 64),
        fp32(groups),
        fp32(128, 128),
        output(32, 128, 128, dtype=torch.float32),
        output(n, 32, 128),
        control=n,
    )

    # Fused GDN shares 48 KiB across input staging and two solves.
    # Exercise the partial tile and the final address in both RHS arrays.
    width = 257
    count = 5
    raw = tensor(width, 8192)
    qa, ka, va = raw.split((2048, 2048, 4096), dim=1)
    launch(
        f["fused_delta_prepare"],
        1 if quick else 32 * count,
        256,
        qa,
        ka,
        va,
        tensor(width, 32),
        *(output(32, count, 64, 128, dtype=torch.float32) for _ in range(4)),
        fp32(count, 64),
        fp32(count, 64),
        fp32(count, 64, 64),
        output(32, count, 64, 64, dtype=torch.float32),
        control=width,
    )


def suffix_ops(f, launch, quick):
    cap, d = (384, 3) if quick else (32768, 8)
    t = cap // 128
    # Cross a live tile boundary with a final partial group.
    pos = torch.arange(cap - 129, cap - 129 + d, dtype=torch.int64, device="cpu").cuda()
    chosen = torch.arange(cap, dtype=torch.long, device="cpu") % 13 < 3
    live = chosen.repeat(d, 1).cuda()
    q, k, v = tensor(d, 16, 256), tensor(2, cap, 256), tensor(2, cap, 256)

    def scratch(*shape):
        return output(*shape, dtype=torch.float32)

    scores = scratch(d, 16, cap)
    peaks = scratch(d, 16, t)
    # Gathered queries use the tile as grid Z and one word of flags per
    # four keys. Exercise both shared-memory layouts and partial groups.
    for warps in (2, 4):
        launch(
            f[f"query_gather{warps}"],
            d,
            32 * warps,
            q,
            k,
            live,
            live,
            pos,
            scores,
            peaks,
            rows=2,
            planes=t,
        )
    for query in ("query_striped", "query_tiles"):
        launch(f[query], t, 128, q, k, live, live, pos, scores, peaks, rows=2, planes=d)
    # For bounds checking only. The integration tests insert the prefix scan.
    launch(
        f["value_tiles"],
        t,
        128,
        scores,
        peaks,
        v,
        live,
        pos,
        scratch(d, 16, t),
        scratch(d, t, 16, 4),
        scratch(d, t, 16, 256),
        rows=2,
        planes=d,
    )


def selector(att, context, index, launch, quick):
    f = att._functions(context, index)[1]
    prefix_ops(f, launch, quick)
    suffix_ops(f, launch, quick)
    count, width = (2, 128) if quick else (16, 8192)
    for name, threads, group in (("index4", 256, 1), ("index8", 128, 2)):
        launch(
            f[name],
            width * 4 // threads,
            threads,
            tensor(count, 1, 4, 128),
            tensor(1, width, 128),
            output(count, 4, width, dtype=torch.float32),
            rows=count // group,
        )
    for cap, threads in att._DECODE.items():
        scores = tensor(2, 4, cap, dtype=torch.float32)
        pos = torch.tensor([2047, 4 * cap - 1], device="cpu").cuda()
        launch(
            f[f"decode{cap}"],
            2,
            threads,
            scores,
            output(2, cap, dtype=torch.int32),
            pos,
        )
    if quick:
        return
    # Minimal non-trivial prefix. score() intentionally skips the causal
    # triangle which the merged kernel must never read.
    n = 2053
    rows, width = 2080, 640
    w = (n + 3) // 4
    a = tensor(128, 4 * rows, dtype=torch.float32)
    b = tensor(128, width, dtype=torch.float32)
    y = output(rows, width, dtype=torch.float32)
    bits = output(n, (w + 31) // 32, dtype=torch.int32)
    launch(f["score"], width // 32, 128, a, b, y, rows=rows // 32)
    launch(f["merged1024"], n, 256, y, bits)
    dots = tensor(n, 4, w, dtype=torch.float32)
    launch(f["prefill1024"], n, 256, dots, bits)


def mixer_cases(low, context, index):
    mix = importlib.import_module(low.__name__ + ".mixer")
    frag = importlib.import_module(low.__name__ + ".loss_frag")
    binding = low.front._functions(context, index)
    for shape in (mix._DOWN, mix._UP):
        raw = torch.randn(shape, dtype=torch.bfloat16)
        raw[:, ::2, 0::128] = 0
        raw[:, 1::2] = 0.125
        w = mix.lossless.encode(raw)
        frag.transform(w)
        w.cuda()
        signed = mix.symmetric.Symmetric(shape, torch.device("cpu"))
        signed.low.random_(-128, 128)
        signed.scale.fill_(1 / 128)
        mix.symmetric.transform(signed, fragments=True)
        signed.cuda()
        for n in (1, 7, 8, 9, 15, 16, 17, 32, 64, 65, 128):
            x = tensor(n, 1, shape[-1])
            mix._project(binding, x, w)
            mix._project(binding, x, signed)


def grouped_head(low, context, index):
    # Use two complete 16-row tiles and include every verifier width.
    grouped = importlib.import_module(low.__name__ + ".grouped_head")
    w = torch.randn((32, 2048), dtype=torch.bfloat16)
    gain = torch.randn(8192, dtype=torch.bfloat16)
    order = grouped.permutation(gain, w.device)
    words, scales, norms = grouped.pack(w, order)
    probe = SimpleNamespace(
        order=order.cuda(), words=words.cuda(), scales=scales.cuda(), norms=norms.cuda()
    )
    x = torch.randn((8, 2048), dtype=torch.bfloat16)
    full = x.float() @ w.float().T
    for d in range(1, 9):
        z, err = grouped.estimate(probe, x[:d].cuda())
        if not ((z.cpu() - full[:d]).abs() <= err.cpu()).all():
            raise RuntimeError("Unexpected group interval")
    # Restrict the sanitizer launch to the two allocated tiles. Keep
    # the real output stride, including the last positions in the panel.
    _, functions = low.front._functions(context, index)
    launch = low.front._launch
    for d in (16, 32):
        src = torch.randn((d, 2048), dtype=torch.bfloat16, device="cuda")
        si = src.new_empty(d * 2048, dtype=torch.int8)
        scale = src.new_empty(d * 16, 2, dtype=torch.float32)
        tmp = scale.new_empty(d * 16, 3)
        norm = scale.new_empty(d, 2)
        grouped._inputs[(d * 16,)](
            src,
            si,
            scale,
            tmp,
            probe.order,
            128,
            num_warps=2,
            enable_fp_fusion=False,
        )
        grouped._lengths[(d,)](tmp, norm, 16, num_warps=1)
        # Give the final row exactly 32 output cells.
        est = norm.new_empty((d - 1) * 248320 + 32)
        bound = torch.empty_like(est)
        launch(
            functions[f"screen{d}"],
            1,
            64,
            probe.words,
            probe.scales,
            si.view(torch.int32),
            scale,
            norm,
            probe.norms,
            est,
            bound,
        )
        pairs = [grouped.estimate(probe, part) for part in src.split(8)]
        for storage, cols in zip((est, bound), zip(*pairs, strict=True), strict=True):
            found = storage.as_strided((d, 32), (248320, 1))
            if not torch.equal(
                found.view(torch.int32), torch.cat(cols).view(torch.int32)
            ):
                raise RuntimeError("Wide screen changed an output bit")


@torch.inference_mode()
def prompt_lists(low):
    """Exercise padded scans and the 4,096 singleton limit under all four tools."""
    pre = importlib.import_module(low.__name__ + ".prefill_group")
    for prompts in (2, 7, 8, 14, 16):
        total = (prompts + 1) * 256
        counts = torch.ones(total, dtype=torch.int32, device="cpu")
        counts[:256] = 0
        counts = counts.cuda()
        jobs = counts.new_empty((6, 4096))
        sizes = counts.new_empty(6)
        for cluster in (True, False):
            pre._lists[(6,)](
                counts,
                jobs,
                sizes,
                total,
                1 << (total - 1).bit_length(),
                cluster,
                num_warps=8,
            )
            if sizes.tolist() != [prompts * 256, 0, 0, 0, 0, 0]:
                raise RuntimeError("Missing per-prompt singleton")
            expected = list(range(256, total))
            if cluster:
                expected.sort(key=lambda e: e % 256)
            if jobs[0, : prompts * 256].tolist() != expected:
                raise RuntimeError("Incorrect prefill order")


@torch.inference_mode()
def signed_cases(low, context, index):
    mod = importlib.import_module(low.__name__ + ".signed")
    b = (*low.front._functions(context, index), low.front._launch)

    def matrix(shape):
        w = mod.symmetric.Symmetric(shape, torch.device("cuda", index))
        w.low.fill_(-33)
        w.scale.fill_(0.04)
        mod.symmetric.transform(w, fragments=False)
        return w

    byte = importlib.import_module(low.__name__ + ".byteproj")
    raw = list(map(matrix, (mod.Q, mod.Z, mod.OUT)))
    for k, n in byte.PLANS:
        x = tensor(n, k)
        byte.project(b, x, *(raw[:2] if k == 2048 else raw[2:]))
    q, z, out = [mod.Matrix(w, w.shape, torch.device("cuda", index)) for w in raw]
    for k, width in mod.PLANS:
        x = tensor(max(1, width - 1), k)
        if k == 2048:
            mod.project(b, x, q, z)
        else:
            mod.project(b, x, out)


@torch.inference_mode()
def delta_cases(low, context, index):
    mod = importlib.import_module(low.__name__ + ".delta")
    binding = (*low.front._functions(context, index), low.front._launch)
    rows = mod.Rows(tensor(32, 2048), tensor(32, 2048), binding)
    for n in range(1, 17):
        rows.project(tensor(n, 2048))


def mapped_cases(low, context, index):
    # Exercise identical pointer arithmetic under the sanitizers using a
    # fully initialized device allocation. Never pass a file mapping to this device entry.
    functions = low.front._functions(context, index)[1]
    height = 1_250_028
    x = torch.zeros((height, 128), dtype=torch.int16, device="cuda")
    x[0].fill_(-32768)
    x[height // 2].fill_(-1)
    x[-1].fill_(32123)
    ptr = torch.full((128,), x.data_ptr(), device="cuda", dtype=torch.int64)
    ids = torch.tensor(
        [
            -(1 << 63),
            -1,
            0,
            height // 2,
            height - 1,
            127 * height,
            128 * height - 1,
            128 * height,
            1 << 32,
            (1 << 63) - 1,
            1,
        ],
        dtype=torch.int64,
        device="cuda",
    )
    y = torch.empty((ids.numel(), 128), device="cuda", dtype=torch.int16)
    low.front._launch(
        functions["zero_copy_grams"], 3, 128, ids, ptr, y, control=ids.numel()
    )
    expected = torch.tensor(
        [0, 0, -32768, -1, 32123, -32768, 32123, 0, 0, 0, 0],
        dtype=torch.int16,
        device="cuda",
    )
    if not torch.equal(expected[:, None].expand_as(y), y):
        raise RuntimeError("Incorrect mapped n-gram addressing")


def ple_cases(low, context, index):
    ple = importlib.import_module(low.__name__ + ".ple")
    b = (*low.front._functions(context, index), low.front._launch)
    table = tensor(65536)
    weights = tensor(8192, 1, 4)
    # Nonzero, irregular moduli also exercise the integer remainder path.
    fixture = SimpleNamespace(
        layer_multipliers=torch.tensor([5, 7, 11], device="cpu").cuda(),
        ngram_heads_vocab_sizes=torch.arange(83, 99, device="cpu").cuda(),
        ngram_heads_offsets=(torch.arange(16, device="cpu") * 111).cuda(),
    )
    for n in (1, 2, 3, 7, 8, 16):
        ids = torch.arange(n + 2, device="cpu").view(1, -1)
        ids[0, 1] = 248044
        ple._grams(b, ids.cuda(), fixture)
        z = tensor(n, 1, 8192)
        ple._residual(b, tensor(1, 8192, n + 9), weights, table, z, z)


@torch.inference_mode()
def packed_tiles(low, w, bits, book):
    """Use only expert zero in the tiny sanitizer allocation. All three job sizes."""
    _, m, k = w.shape
    jobs = torch.full((40, 33), -1, dtype=torch.int32, device="cpu")
    for j, (start, n) in enumerate(((0, 7), (7, 13), (20, 20))):
        jobs[j + 1, 0] = 0
        jobs[j + 1, 1 : n + 1] = torch.arange(start, start + n, dtype=torch.int32)
    fmt = "p4" if bits == 4 else f"w{bits}"
    name = fmt + ("_tiles_up" if k == 2048 else "_tiles_down")
    aux = (
        (w.low, w.low, w.low)
        if bits == 4
        else (w.low if bits == 2 else w.high, w.scale, w.column)
    )
    warps = 4 if k == 2048 else 8
    low.front._launch(
        importlib.import_module(low.__name__ + ".parity")._functions(w.low.device)[
            name
        ],
        m // (16 * warps),
        warps * 32,
        tensor(5 if k == 2048 else 40, k),
        w.low,
        *aux,
        book,
        jobs.cuda(),
        output(40, m),
        rows=len(jobs),
    )


@torch.inference_mode()
def microscale_cases(low):
    """Full-warp votes, shared LUT, inactive jobs and scale encoding."""
    mod = low.microscale
    ids = torch.tensor([0, 0, 1, -1, 0, 1 << 32, 0, 0], dtype=torch.int64).cuda()
    rows = torch.full((8, 9), -1, dtype=torch.int32, device="cpu")
    rows[3] = torch.tensor([0, *range(8)], dtype=torch.int32)
    rows = rows.cuda()
    for m, k in ((1024, 2048), (2048, 512)):
        w = mod.pack(tensor(1, m, k))
        mod.audit_weights(w)
        w.fragment_words = True
        x = tensor(1 if k == 2048 else 8, k)
        mod.project(x, w, ids)
        mod.project(x, w, ids, rows)
        packed_tiles(low, w, 4, mod.tables(w.low.device)[1])


@torch.inference_mode()
def w3_cases(low, bits):
    """Exercise cooperative table fills, inactive jobs and pre-MMA restore."""
    w3 = importlib.import_module(low.__name__ + ".w3")
    for m, k in ((1024, 2048), (2048, 512)):
        w = low.trellis.Expert((2, m, k), bits, 128, "cpu", cyclic=True)
        w.low.random_(-32768, 32768)
        w.high.random_(-32768, 32768)
        w.scale.uniform_(-1, 1)
        w.column.uniform_(0.25, 1.75)
        w3.transform(w.cuda(), allow_w2=bits == 2)
        w3.audit_weights(w)
        x = tensor(1 if k == 2048 else 8, k)
        ids = torch.tensor([1, 0, -1, 2, 1, 1, 0, 1 << 32], device="cpu").cuda()
        w3.project(x, w, ids)
        rows = torch.full((8, 9), -1, dtype=torch.int32, device="cpu")
        rows[2] = torch.tensor([0, *range(8)], dtype=torch.int32)
        rows = rows.cuda()
        w3.project(x, w, ids, rows)
        w3.project(tensor(8, k), w, ids, rows, out=output(8, m))
        packed_tiles(low, w, bits, w.bias)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip prefix sorting. Decode exercises the same shared-memory radix code.",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    low = get_local_kernel(root / "gb10-qwen4-lowbit/build")
    att = get_local_kernel(root / "gb10-qwen4-attention/build").membership
    binary = get_local_kernel(root / "gb10-binary-draft/build")
    torch.manual_seed(741)
    index = torch.cuda.current_device()
    torch.cuda.init()
    torch.cuda.set_device(index)
    torch.empty(1, device="cuda")  # Ensure the primary context is current.
    context = int(att._checked(cu.cuCtxGetCurrent()))
    binary_cases(binary.dispatch, context, index, att._launch)
    block_cases(binary.block, context, index, att._launch)
    vector_cases(binary, context, index, att._launch)
    print("binary complete", flush=True)
    routing(low.front, context, index, low.front._launch)
    prompt_lists(low)
    print("routing complete", flush=True)
    embedding_cases(low)
    pack_cases(low)
    reuse_cases(low, context, index)
    exponent_cases(low, context, index)
    print("exponents complete", flush=True)
    projections(low, context, index)
    mixer_cases(low, context, index)
    ple_cases(low, context, index)
    mapped_cases(low, context, index)
    delta_cases(low, context, index)
    binding = (*low.front._functions(context, index), low.front._launch)
    low.front.residual_norm._run(
        binding,
        tensor(1, 257, 8192),
        tensor(1, 257, 2048),
        tensor(1, 257, 4),
        tensor(8192),
    )
    signed_cases(low, context, index)
    print("projections complete", flush=True)
    ring_cases(low)
    residual_cases(low)
    w3_cases(low, 2)
    print("W2 complete", flush=True)
    w3_cases(low, 3)
    print("W3 complete", flush=True)
    microscale_cases(low)
    print("microscale complete", flush=True)
    print("ring complete", flush=True)
    if not args.quick:
        cyclic_cases(low)
        print("cyclic complete", flush=True)
    selector(att, context, index, att._launch, args.quick)
    torch.cuda.synchronize()
    print("selector complete", flush=True)
    grouped_head(low, context, index)
    print("grouped head complete", flush=True)


if __name__ == "__main__":
    main()
