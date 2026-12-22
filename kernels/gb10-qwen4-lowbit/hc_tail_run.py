"""Reproduce a short residual graph using all 80 real block mixers.

Measure synthetic rows in a separate phase after the end-to-end timers.
The final, non-injecting mixer is deliberately excluded. Each trial is one
operation per layer half, unlike a complete model invocation. No model
weights, user tokens, activations or text are exported.
"""

import gc
import math
from importlib import import_module
from statistics import median

import evidence as ev

ORDER = "ABDCBCADCDBADACB" * 4
NAMES = ("short_residual_norm", "hc_tail_prepare", "hc_tail_exact", "hc_tail_i8")


def counts(hits):
    return {k: hits.count(k) for k in NAMES}


def dispatch(mode, policy, blocks):
    ev.check(
        mode in ("bf16", "w3-shared") and policy in (None, "norm", "mixer", "both"),
        "Unknown residual policy",
    )
    fused = policy in ("norm", "both")
    mix = policy in ("mixer", "both")
    return dict(
        zip(
            NAMES,
            (
                79 * blocks * fused,
                80 * blocks * mix,
                80 * blocks * (mix and mode == "bf16"),
                80 * blocks * (mix and mode == "w3-shared"),
            ),
            strict=True,
        )
    )


def check_graphs(mode, policy, counts_):
    ev.check(
        set(counts_) == set(NAMES)
        and all(type(x) is int and x >= 0 for x in counts_.values()),
        "Invalid event counts",
    )
    blocks = (
        0
        if policy is None
        else (counts_[NAMES[0]] // 79 if policy == "norm" else counts_[NAMES[1]] // 80)
    )
    ev.check(
        (not policy or blocks >= 8) and counts_ == dispatch(mode, policy, blocks),
        "Short residual graphs not active",
    )
    return blocks


def micro_counts(mode, arm):
    result = dispatch(mode, {"A": None, "B": "norm", "C": "mixer", "D": "both"}[arm], 1)
    # Here every half-layer is isolated. There is no PLE boundary.
    result[NAMES[0]] = 80 * int(arm in "BD")
    return result


def audit(matrix, mode):
    ev.check(len(matrix) == 8, "Some short widths are missing")
    seen = set()
    total = 0
    rows = []
    for n, rec in enumerate(matrix, 1):
        words = n * 80 * (2 * 8192 + 2048 + 4)
        ev.check(
            rec["width"] == n
            and rec["words"] == words
            and rec["order"] == ORDER
            and rec["calls"] == {k: micro_counts(mode, k) for k in "ABCD"},
            "Different graph or width",
        )
        ev.sha(rec["input"])
        ev.sha(rec["result"])
        seen.update((rec["input"], rec["result"]))
        ev.check(
            rec["candidate"] == dict.fromkeys("BCD", rec["result"]),
            "Changed BF16 residual output",
        )
        elapsed = rec["device_us"]
        ev.check(
            len(elapsed) == len(ORDER)
            and all(type(t) is float and math.isfinite(t) and t > 0 for t in elapsed),
            "Wrong CUDA replay samples",
        )
        row = {
            key: median(v for v, k in zip(elapsed, ORDER, strict=True) if k == key)
            for key in "ABCD"
        }
        total += words
        rows.append(row)
    ev.check(len(seen) == 16, "Duplicate residual data")
    return {"medians_us": rows, "bf16_per_candidate": total}


def compare(matrices, mode):
    ev.check(len(matrices) == 2, "Use both candidate workers")
    for l, r in zip(*matrices, strict=True):
        ev.check(
            all(l[k] == r[k] for k in ("input", "result")),
            "Residual inputs or outputs drifted",
        )
    a, b = (audit(m, mode) for m in matrices)
    ev.check(
        a["bf16_per_candidate"] == b["bf16_per_candidate"], "Different word counts"
    )
    return {
        "bf16_per_candidate": a["bf16_per_candidate"],
        "workers": [a["medians_us"], b["medians_us"]],
    }


def measure(runner, mode):
    import torch
    from record import checksum

    api = import_module(type(runner).__module__.rsplit(".", 1)[0])
    c = import_module(api.__name__ + ".hc_tail")
    t = import_module(api.__name__ + ".target")
    m = import_module(api.__name__ + ".small")
    import_module(api.__name__ + ".mixer").ready(runner)
    b = runner.front
    att = runner.attention
    tab = runner.tables
    ops = [
        op
        for layer in runner.text.layers
        for op in (layer.attn_hyper_connection, layer.mlp_hyper_connection)
    ]
    ev.check(
        len(ops) == 80 and runner.short_residual, "Compute after a short residual run"
    )
    gen = torch.Generator(device=runner.device).manual_seed(1973)

    def sample(n, k):
        return torch.randn(
            (80, n, 1, k), generator=gen, dtype=torch.bfloat16, device=runner.device
        )

    def inspect(n):
        xs, ys, fs = sample(n, 8192), sample(n, 2048), sample(n, 4)
        values = list(zip(ops, xs, ys, fs, strict=True))

        def block(which):
            result = []
            for op, x, y, f in values:
                if which in "BD":
                    joined, norm = c.join(b, op, x, y, f)
                else:
                    joined = m.join(x, y, f)
                    norm = t._normalize(att, op, joined)
                if which in "CD":
                    out, fac = c.project(b, op, norm, tab)
                else:
                    out, fac = t._after_norm(att, op, norm, tab, None)
                result.extend((joined, norm, out, fac))
            return result

        def flat(items):
            return torch.cat([x.view(-1) for x in items]).view(torch.int16)

        expected = flat(block("A"))
        for arm in "BCD":
            ev.check(
                torch.equal(expected, flat(block(arm))), "Changed eager residual bits"
            )
        graphs = {}
        calls = {}
        for arm in "ABCD":
            graph = torch.cuda.CUDAGraph()
            with api.front.observe(graph_only=True) as hits, torch.cuda.graph(graph):
                o = block(arm)
            calls[arm] = counts(hits)
            ev.check(calls[arm] == micro_counts(mode, arm), "Different graph")
            for _ in range(3):
                graph.replay()
            ev.check(torch.equal(flat(o), expected), "Changed captured output")
            graphs[arm] = graph, o
        events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        for event in events:
            event.record()
        events[-1].synchronize()
        samples = []
        for arm in ORDER:
            events[0].record()
            graphs[arm][0].replay()
            events[1].record()
            events[1].synchronize()
            samples.append(events[0].elapsed_time(events[1]) * 1e3)
        ev.check(
            all(torch.equal(flat(o), expected) for _, o in graphs.values()),
            "Replay changed residual bits",
        )
        return {
            "width": n,
            "words": expected.numel(),
            "input": checksum(flat((xs, ys, fs))),
            "result": checksum(expected),
            "order": ORDER,
            "calls": calls,
            "candidate": {k: checksum(flat(graphs[k][1])) for k in "BCD"},
            "device_us": samples,
        }

    rows = []
    for n in range(1, 9):
        rows.append(inspect(n))
        gc.collect()
    audit(rows, mode)
    return rows
