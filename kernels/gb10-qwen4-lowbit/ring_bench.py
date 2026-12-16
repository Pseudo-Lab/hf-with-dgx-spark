"""Compare all-state encoders for one signed scale per 128 weights."""

import hashlib
import importlib

import torch
import triton
import triton.language as tl


@triton.jit
def _closed(X, Col, Prior, Scale, Table, Y, B: tl.constexpr, SOFTWARE: tl.constexpr):
    # One program per path. Rows are the sixteen possible seeds.
    # Every column is a current state at the same sequence position.
    D: tl.constexpr = 1 << B
    row = tl.program_id(0)
    a = tl.arange(0, 16)
    state = tl.broadcast_to(a[None, :], (16, 16))
    seed = tl.broadcast_to(a[:, None], (16, 16))
    cost = tl.where(seed == state, 0.0, float("inf"))
    gain = tl.load(Scale + row // 4)
    levels = ()
    prev = ()
    for j in tl.static_range(D):
        levels += (tl.load(Table + j * 16 + a) * gain,)
        prev += ((state >> B) + j * (16 // D),)
    archive = ()
    for part in tl.static_range(4):
        history = tl.full((16, 16), 0, tl.int32)
        for i in range(8):
            p = row * 32 + part * 8 + i
            x = tl.load(X + p).to(tl.float32)
            col = tl.load(Col + p)
            importance = tl.load(Prior + p)
            best = tl.full((16, 16), float("inf"), tl.float32)
            digit = tl.full((16, 16), 0, tl.int32)
            for j in tl.static_range(D):
                xhat = levels[j] * col
                if SOFTWARE:
                    # The 3.8 CPU interpreter truncates this cast. Reproduce
                    # round-to-nearest-even exactly for finite values there.
                    u = xhat.to(tl.uint32, bitcast=True)
                    mask = (u + 32767 + ((u >> 16) & 1)) & 0xFFFF0000
                    rounded = mask.to(tl.float32, bitcast=True)
                else:
                    rounded = xhat.to(tl.bfloat16).to(tl.float32)
                error = (x - rounded) * importance
                trial = tl.gather(cost, prev[j], axis=1) + (error * error)[None, :]
                digit = tl.where(trial < best, j, digit)
                best = tl.minimum(best, trial)
            cost = best
            history = (history << B) | digit
        archive += (history,)
    # Only paths returning to their seed are eligible.
    diagonal = tl.min(tl.where(seed == state, cost, float("inf")), axis=1)
    winner = tl.argmin(diagonal, axis=0)
    last = seed
    lanes = tl.arange(0, 8)
    for part in tl.static_range(4):
        memo = archive[3 - part]
        word = tl.full((16, 16), 0, tl.int32)
        for i in range(8):
            prev_id = (tl.gather(memo, last, axis=1) >> (i * B)) & (D - 1)
            word = (word << B) | (last & (D - 1))
            last = (last >> B) + prev_id * (16 // D)
        # All 16 columns agree. One word at most 24 bits.
        code = tl.max(tl.max(tl.where(seed == winner, word, 0), axis=1), axis=0)
        tl.store(Y + row * 32 + (3 - part) * 8 + lanes, (code >> (lanes * B)) & (D - 1))


def triton_encode(x, column, prior, scales, book, bits, warps, *, software=False):
    out = torch.empty_like(x, dtype=torch.uint8)
    _closed[(x.size(0),)](
        x,
        column,
        prior,
        scales,
        book,
        out,
        bits,
        software,
        num_warps=warps,
        num_stages=1,
        enable_fp_fusion=False,
    )
    return out


def benchmark(api, x, prior, w, check):
    mod = importlib.import_module(api.__name__ + ".ring")
    tc = api.trellis
    args = (
        tc._lanes(x),
        tc._lanes(w.column.float()[:, None].expand_as(x)),
        tc._lanes(prior.float()[:, None].expand_as(x)),
        w.scale.flatten().float(),
        tc._book(w.bits, x.device).float(),
        w.bits,
    )

    def dispatch(name):
        if name in ("rust", "pairs"):
            return mod.encode(*args, paired=name == "pairs")
        return triton_encode(*args, int(name[-1]))

    stream = torch.cuda.Stream(device=x.device)
    stream.wait_stream(torch.cuda.current_stream())
    graphs = {}
    outputs = {}
    with torch.cuda.stream(stream):
        reference = dispatch("rust")
        for name in dict.fromkeys(check.ORDER):
            for _ in range(3):
                actual = dispatch(name)
                if not torch.equal(actual, reference):
                    raise ValueError(f"{name} produced different symbols")
            graph = torch.cuda.CUDAGraph()
            # Warm-up has checked the device, created the module and
            # compared the same fixed inputs outside graph capture.
            marker = api.checks._CAPTURING.set(True)
            try:
                with torch.cuda.graph(graph, stream=stream):
                    outputs[name] = dispatch(name)
            finally:
                api.checks._CAPTURING.reset(marker)
            graph.replay()
            if not torch.equal(outputs[name], reference):
                raise ValueError(f"{name} capture changed symbols")
            graphs[name] = graph
        elapsed = []
        for name in check.ORDER:
            for _ in range(2):
                graphs[name].replay()
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            for _ in range(check.REPLAYS):
                graphs[name].replay()
            b.record()
            b.synchronize()
            elapsed.append([name, 1000 * a.elapsed_time(b) / check.REPLAYS])
        if any(not torch.equal(o, reference) for o in outputs.values()):
            raise ValueError("Replays changed path symbols")
        checksum = hashlib.sha256(reference.cpu().numpy()).hexdigest()
    torch.cuda.current_stream().wait_stream(stream)
    return {"symbols_sha256": checksum, "times_us": elapsed}


def compare_pack(api, x, prior, reference, check):
    """Time the complete conversion of one resident BF16 expert matrix.

    Only this single-threaded benchmark swaps the private encoder. The
    shipped default, argument checks, scale selection, acceptance test and
    final packing all run normally. Fixture checks are outside the timer.
    """
    import time
    from functools import partial
    from unittest.mock import patch

    ring = importlib.import_module(api.__name__ + ".ring")
    encode = ring.encode
    device = x.device

    def buffers(w):
        return {k: v.contiguous().view(torch.uint8) for k, v in w.named_buffers()}

    target = buffers(reference)
    if set(target) != {"low", "high", "scale", "bias", "column"}:
        raise ValueError("Incomplete packed expert")

    def once(name):
        adapter = partial(encode, paired=name == "pairs")
        with patch.object(ring, "encode", adapter):
            torch.cuda.synchronize(device)
            start = time.perf_counter_ns()
            actual = api.trellis.pack(
                x,
                reference.bits,
                128,
                prior,
                signed_scales=True,
                cyclic=True,
                closed_search=True,
            )
            torch.cuda.synchronize(device)
            ns = time.perf_counter_ns() - start
        found = buffers(actual)
        if (
            actual.nbytes != reference.nbytes
            or found.keys() != target.keys()
            or any(not torch.equal(value, found[key]) for key, value in target.items())
        ):
            raise ValueError(f"Conversion changed a packed {name} field")
        return ns

    for name in ("rust", "pairs"):
        once(name)
    return {
        "pack_ns": [[name, once(name)] for name in check.PACK_ORDER],
        "buffer_sha256": {
            k: hashlib.sha256(v.cpu().numpy().tobytes()).hexdigest()
            for k, v in target.items()
        },
    }
