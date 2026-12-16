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
        return (
            mod.encode(*args) if name == "rust" else triton_encode(*args, int(name[-1]))
        )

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
