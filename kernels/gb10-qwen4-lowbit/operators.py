"""Measure isolated GPU operations at the model shapes on generated tensors.

A pair of captured graphs sees the same inputs in the same order. Measure
both directions of execution order and report every event interval. This
is isolated kernel work and does not include tokenizer or CPU overhead.
"""

import argparse
import hashlib
from pathlib import Path
from statistics import median

import kernels
import torch
import torch.nn.functional as F

import evidence as ev
import record as r
import study

BATCH = 32
PAIRS = 12


def random(*shape):
    return torch.randn(shape, dtype=torch.bfloat16, device="cuda")


def same(left, right):
    if (
        left.shape != right.shape
        or left.dtype != right.dtype
        or not torch.equal(
            left.reshape(-1).view(torch.uint8), right.reshape(-1).view(torch.uint8)
        )
    ):
        raise ValueError("Operator changed output bits")


def compare(control, candidate):
    """Use one event pair for a sequence, not a fast CPU enqueue."""
    for i in range(BATCH):
        same(control(i), candidate(i))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i in range(3):
            control(i)
            candidate(i)
    torch.cuda.current_stream().wait_stream(stream)
    graphs = []
    for op in (control, candidate):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for i in range(BATCH):
                op(i)
        graphs.append(graph)
        graph.replay()
    torch.cuda.synchronize()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(PAIRS * 4)]
    for event in events:
        event.record()
    torch.cuda.synchronize()
    samples = []
    for j in range(PAIRS):
        for k in (j % 2, 1 - j % 2):
            i = len(samples) * 2
            events[i].record()
            graphs[k].replay()
            events[i + 1].record()
            samples.append((k, i))
    torch.cuda.synchronize()
    us = [[], []]
    for k, i in samples:
        us[k].append(events[i].elapsed_time(events[i + 1]) * 1000 / BATCH)
    speed = median(us[0]) / median(us[1])
    print(
        "us", *(round(median(v), 2) for v in us), "ratio", round(speed, 3), flush=True
    )
    return {"control_us": us[0], "candidate_us": us[1], "speedup": speed}


def shared(api, d):
    x = random(BATCH, d, 512)
    w = random(BATCH, 2048, 512)

    def baseline(i):
        if d == 1:
            return F.linear(x[i], w[i])
        return torch.cat([F.linear(t, w[i]) for t in x[i].split(1)])

    return compare(baseline, lambda i: api.down(x[i], w[i]))


def route_pair(api, bits):
    raw = random(64, 1024, 2048)
    kernel = api.kernels
    if bits == 12:
        w = api.lossless.encode(raw)
        proj = kernel.loss_frag
    else:
        w = api.pack(raw, bits, group=64, compact=True)
        proj = kernel.fragments
    proj.transform(w)
    result = {}
    for d in (2, 4, 8):
        x = random(BATCH, d, 2048)
        for share in (0, 4, 8):
            # The shared IDs need not occupy the same gate slot.
            labels = []
            for _ in range(BATCH):
                p = torch.randperm(64, device=x.device)
                private = p[share : share + d * (8 - share)].view(d, 8 - share)
                common = p[:share].expand(d, share)
                ids = torch.cat((private, common), 1)
                order = torch.rand(d, 8, device=x.device).argsort(-1)
                labels.append(ids.gather(1, order))
            name = f"{bits}/{d}/{share}"
            print("experts", name, flush=True)

            def before(i, t=x, a=labels):
                return proj.project(t[i], w, a[i])

            def after(i, t=x, a=labels):
                return proj.project(
                    t[i], w, a[i], mapped=kernel.fragments.coalesce(a[i])
                )

            result[name] = compare(before, after)
    return result


def causal(att, d, total):
    # Each ordered query sees its own true prefix within the same fixed KV
    # storage. Include the concatenation needed to return one block.
    q = random(BATCH, d, 1, 16, 256)
    k, v = random(2, BATCH, 1, 2, 2048, 256)
    pos = torch.arange(total - d, total, device=q.device)

    def before(i):
        return torch.cat(
            [
                att.bounded._attention(q[i, j : j + 1], k[i], v[i], pos[j : j + 1])
                for j in range(d)
            ]
        )

    def after(i):
        return att.causal.attend(q[i], k[i], v[i], pos[:1])

    return compare(before, after)


def recurrent(att, d, take):
    # The two sides start equal and see the same warmups and graph replays.
    # Verify every output and the final, repeatedly advanced cache state.
    x = random(BATCH, d, 1, 8192)
    ab = random(BATCH, d, 2, 32)
    weight = random(BATCH, 8192, 1, 4)
    history = random(BATCH, 1, 8192, 4)
    state = torch.randn(BATCH, 1, 32, 128, 128, device=x.device)
    hist, cur = history.clone(), state.clone()
    tables = att.integration.gates.lookup(x.device)
    coeff = (
        torch.rand(256, 32, device=x.device),
        torch.randint(256, (65536,), device=x.device),
    )

    def before(i):
        y, undo = att.window.advance(
            x[i], ab[i], weight[i], history[i], state[i], coeff, tables
        )
        if take < d:
            h, s = undo[take - 1]
            history[i].copy_(h)
            state[i].copy_(s)
        return y

    def after(i):
        y, tails, records = att.window.advance(
            x[i], ab[i], weight[i], hist[i], cur[i], coeff, tables, defer=True
        )
        att.window.commit(cur[i], records, take)
        if take < d:
            hist[i].copy_(tails[take - 1].view_as(hist[i]))
        return y

    data = compare(before, after)
    same(hist, history)
    same(cur, state)
    return data


@torch.inference_mode()
def run(path):
    if path.exists():
        raise ValueError("Use a fresh output path")
    r.setup()
    api = kernels.get_local_kernel(r.HERE / "build")
    if not api.checks.supported(torch.device("cuda", torch.cuda.current_device())):
        raise ValueError("Expected GB10")
    from importlib import import_module

    moe = import_module(api.__name__ + ".moe")
    result = study.environment(api)
    result["sources"][Path(__file__).name] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    result.update(batch=BATCH, pairs=PAIRS, shared={}, experts={})
    for width in (1, 2, 4, 8):
        print("shared", width, flush=True)
        result["shared"][str(width)] = shared(moe, width)
    for bits in (3, 4, 12):
        result["experts"].update(route_pair(api, bits))
    att = study.experiment.kernel()
    result.update(causal={}, recurrent={})
    for width in (2, 3, 4, 6, 8):
        for take in (1, width):
            label = f"{width}/{take}"
            print("recurrent", label, flush=True)
            result["recurrent"][label] = recurrent(att, width, take)
        for total in (128, 1024, 2048):
            label = f"{width}/{total}"
            print("causal", label, flush=True)
            result["causal"][label] = causal(att, width, total)
    result["verified"] = ev.fingerprint(result)
    r.save(path, result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    run(cli.parse_args().output)
