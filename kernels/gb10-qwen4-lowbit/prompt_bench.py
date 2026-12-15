"""Replay real full-model GDN and sparse attention inputs on the same GPU."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import kernels
import torch
from transformers import AutoTokenizer

import accuracy
import evidence as ev
import prompt_check as audit
import record as r
import study
import summarize


def capture(runner, att, tokens):
    original, attend = att.prefill._prepare, att.prompt.attend
    n = tokens.size(1)
    seen = Counter()
    saved = {}

    def save(kind, args):
        index = seen[kind]
        if (kind, index) in audit.LAYERS:
            saved[kind, index] = args
        seen[kind] += 1

    def equations(*args):
        if args[0].size(1) == n:
            ev.check(args[-1] is None, "Unexpected recurrent state")
            save("gdn", args)
        return original(*args)

    def attention(q, k, v, mask):
        if q.size(2) == n:
            save("qsa", (q, k, v, mask))
        return attend(q, k, v, mask)

    # Hooks stay outside the timed sections. Hold these unmodified input
    # tensors, including their real strides, until every replay finishes.
    with (
        patch.object(att.prefill, "_prepare", equations),
        patch.object(att.prompt, "attend", attention),
        att.prompt.observe() as calls,
    ):
        output = runner._prefill(tokens)
    ev.check(seen == {"gdn": 30, "qsa": 10}, "Expected every attention layer")
    ev.check(
        dict(Counter(calls)) == {"equations": 30, "solve": 30, "attend": 10},
        "Unexpected dispatch",
    )
    return saved, accuracy.checksum(output.logits)


def replay(att, x, kind, index):
    def call(mode):
        if kind == "qsa":
            if mode == "segmented":
                return (att.passage.prefill(*x),)
            return (att.prompt.attend(*x),)
        return att.prefill._prepare(*x)[:-1]

    def trace(mode):
        return att.prompt.observe(equations=mode != "separate", solve=mode == "rust")

    inputs = (*x[:-1], x[-1].bits) if kind == "qsa" else x[:-1]
    item = {
        "operation": kind,
        "occurrence": index,
        "inputs": [accuracy.checksum(t) for t in inputs],
        "checks": [],
        "times": [],
    }
    baseline = None
    for mode in audit.METHODS[kind]:
        with trace(mode) as hits:
            y = call(mode)
        if baseline is None:
            baseline = y
            item["output"] = [accuracy.checksum(v) for v in baseline]
            item["elements"] = sum(v.numel() for v in baseline)
        for v, ref in zip(y, baseline, strict=True):
            ev.check(
                v.dtype == ref.dtype
                and v.shape == ref.shape
                and torch.equal(
                    v.contiguous().view(torch.int16), ref.contiguous().view(torch.int16)
                ),
                "Different output bits",
            )
        item["checks"].append({"mode": mode, "kernels": hits})
        del y
    del baseline
    torch.cuda.synchronize()
    for mode in audit.schedule(kind):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with trace(mode) as hits:
            start.record()
            y = call(mode)
            end.record()
        end.synchronize()
        extra = torch.cuda.max_memory_allocated() - before
        item["times"].append(
            {
                "mode": mode,
                "kernels": hits,
                "ms": start.elapsed_time(end),
                "extra_bytes": extra,
            }
        )
        del y
    return item


def _tail_trial(att, buf, q, pos, mask, gold):
    """Use exactly the same last rows and live lengths on both graphs."""
    cap, d = buf.keys.size(-2), q.size(0)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def run():
        return att.causal.attend(q, buf.keys, buf.values, pos, mask, unsafe=buf.unsafe)

    def compare(y):
        ev.check(
            y.shape == gold.shape
            and y.dtype == gold.dtype
            and torch.equal(
                y.contiguous().view(torch.int16), gold.contiguous().view(torch.int16)
            ),
            "Different last-row SDPA bits",
        )

    shots = []
    graphs = {}
    with torch.cuda.stream(stream):
        for prior in (True, False):
            with att.suffix.observe(prior=prior):
                compare(run())
            g = torch.cuda.CUDAGraph()
            with (
                att.suffix.observe(prior=prior) as calls,
                torch.cuda.graph(g, stream=stream),
            ):
                for _ in range(audit.REPLAYS):
                    y = run()
            ev.check(
                calls == ([] if prior else [(cap, d)] * audit.REPLAYS),
                "Expected sparse kernel capture",
            )
            g.replay()
            compare(y)
            graphs[prior] = (g, y)
            del g, y
        for prior in audit.timing_order():
            graph, y = graphs[prior]
            a, b = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            a.record()
            graph.replay()
            b.record()
            b.synchronize()
            shots.append({"prior": prior, "ms": a.elapsed_time(b)})
            compare(y)
    torch.cuda.current_stream().wait_stream(stream)
    return shots


def suffix(att, args, n, occurrence):
    """Hold the real Q, K, V and prefix membership fixed. No model timing here."""
    q, k, v, selection = args
    cap = 1 << (n - 1).bit_length()
    buf = att.bounded.Prefix(q.device, cap)
    buf.keys.fill_(torch.nan)
    buf.values.fill_(torch.nan)
    buf.keys[:, :, :n].copy_(k)
    buf.values[:, :, :n].copy_(v)
    att.watch.mark(buf.keys, buf.values, buf.unsafe, None, cap)
    pos = torch.arange(n - 8, n, device=q.device)
    query = q[0, :, -8:].transpose(0, 1).contiguous().view(8, 1, 16, 256)
    mask = torch.zeros((8, cap), device=q.device, dtype=torch.bool)
    mask[:, :n] = selection.expand(n - 8, n, n).view(8, n)
    rows = []
    for i in range(8):
        edge = n - 7 + i
        # Verify against the original masked BF16 SDPA with the exact live length.
        gold = torch.nn.functional.scaled_dot_product_attention(
            query[i].view(1, 2, 8, 256),
            buf.keys[:, :, :edge].contiguous(),
            buf.values[:, :, :edge].contiguous(),
            mask[i, :edge].view(1, 1, 1, edge),
            scale=0.0625,
        )
        rows.append(gold.contiguous().view(1, 1, 16, 256))
    reference = torch.cat(rows)
    trials = []
    for d in range(1, 9):
        traces = _tail_trial(att, buf, query[-d:], pos[-d:], mask[-d:], reference[-d:])
        trials.append({"width": d, "events": traces})
    return {
        "occurrence": occurrence,
        "capacity": cap,
        "selected": mask.int().sum(-1).tolist(),
        "unsafe": int(buf.unsafe[:n].sum()),
        "hashes": [accuracy.checksum(t) for t in (query, k, v, mask, reference)],
        "operations": audit.REPLAYS,
        "trials": trials,
    }


def main(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    r.setup()
    ref = ev.read(args.records / "lossless-plus.json")
    meta = r.environment(
        [summarize.SOURCES.get(f, ev.HERE) / f for f in sorted(audit.SOURCES)]
    )
    meta["build"] = {
        p.name: study.experiment.check_build(p)
        for p in (ev.HERE, summarize.ATTN, summarize.RMS)
    }
    tok = AutoTokenizer.from_pretrained(
        args.root / "tokenizer-compat", local_files_only=True
    )
    seed = accuracy.corpus(tok)
    ev.check(len(seed) == 297193, "Unexpected WikiText-2 text")
    stream = torch.tensor(seed, dtype=torch.long, device="cuda")
    api = kernels.get_local_kernel(ev.HERE / "build")
    att = study.experiment.kernel()
    rms = kernels.get_local_kernel(summarize.RMS / "build")
    model = api.load_lossless(args.root, dense="extended")
    api.prepare_(model)
    meta["slices"] = []
    with (
        torch.inference_mode(),
        api.decoder(
            model, att, rms=rms, router=True, accelerated=True, capacity=32768
        ) as runner,
    ):
        for offset, n in audit.SLICES:
            tokens = stream[offset : offset + n].view(1, n)
            examples, logits = capture(runner, att, tokens)
            entry = {
                "offset": offset,
                "length": n,
                "prompt": accuracy.checksum(tokens),
                "first_logits": logits,
                "layers": [],
                "suffixes": [],
            }
            for kind, index in audit.LAYERS:
                args0 = examples.pop((kind, index))
                record = replay(att, args0, kind, index)
                entry["layers"].append(record)
                if kind == "qsa":
                    tail = suffix(att, args0, n, index)
                    entry["suffixes"].append(tail)
                    print(
                        "suffix",
                        *list(audit.suffix_rows(tail, n, index, record))[2],
                        flush=True,
                    )
                del args0
                print(*audit.record(record, n, kind, index), flush=True)
            meta["slices"].append(entry)
    meta["verified"] = ev.fingerprint(meta)
    audit.validate(meta, ref, git=True)
    r.save(args.output, meta)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    main(cli.parse_args())
