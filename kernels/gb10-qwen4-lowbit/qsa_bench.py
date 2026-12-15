"""Benchmark the pinned Qwen 4 group selector, with and without causal masks.

The score tensor of an unwritten triangular tile is private and never
included in any digest. Only eligible rows can affect membership.
"""

import argparse
import importlib
from pathlib import Path

import torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import select_compression_indices

import accuracy
import evidence as ev
import head_bench
import head_check
import qsa_check as audit
import record as r
import study
import summarize


def triplets():
    """Probe all 3-subsets in the native FP32 product, separate from timing."""
    import hashlib
    from itertools import combinations

    n = 2049
    w = (n + 3) // 4
    mask = torch.tensor(
        list(combinations(range(128), 3)), dtype=torch.long, device="cuda"
    )
    count = len(mask) * 3
    keys = torch.ones((1, w, 128), device="cuda", dtype=torch.bfloat16)
    values = torch.tensor([1, 2**35, -(2**35)], device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(3, device="cuda")
    result = []
    columns = [0, w // 2, w - 1]
    for start in range(0, count, n * 4):
        ids = torch.arange(start, start + n * 4, device="cuda")
        idx = mask[(ids // 3 % len(mask))[:, None], (ids[:, None] + positions) % 3]
        q = keys.new_zeros((n * 4, 128))
        q.scatter_(1, idx, values[None].expand(n * 4, 3))
        out = q.view(1, n, 4, 128).float() @ keys.transpose(-1, -2).float().unsqueeze(1)
        result.append(out.view(-1, w)[:, columns])
    y = torch.cat(result)[:count].view(-1, 3, len(columns))
    ev.check(torch.equal(y, y[:, :, :1].expand_as(y)), "Column-dependent BMM order")
    flags = y[:, :, 0]
    ev.check(
        bool((((flags == 0) | (flags == 1)).all()) & ((flags.sum(-1) == 1).all())),
        "Unexpected cancellation",
    )
    answers = flags.argmax(-1).byte().cpu().numpy().tobytes()
    probe = {
        "queries": count,
        "columns": columns,
        "sha256": hashlib.sha256(answers).hexdigest(),
    }
    ev.check(probe == audit.expectation(), "Changed FP32 summation order")
    return probe


def query(prefix, n):
    w = (n + 3) // 4
    tri = prefix.integration.triangle
    api = prefix.integration.membership
    qsa = prefix.qsa
    passage = importlib.import_module(prefix.__name__ + ".passage")
    q = torch.randn((1, n, 4, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, w, 128), device=q.device, dtype=q.dtype)
    mask = torch.arange(n + 1, device=q.device)[None, :]
    # Inject cutoff ties without turning every case into an all-equal input.
    q[:, ::37] = 0
    k[:, 32:64] = k[:, :32]

    def heads():
        return q.float() @ k.transpose(-1, -2).float().unsqueeze(1)

    def native():
        values = heads().relu().sum(-2) / 128**0.5
        return select_compression_indices(values, mask, 2048, 4)

    def expand(obj, start, end, length):
        if isinstance(obj, api.Membership):
            return obj.expand(start, end, length)
        return qsa._selection_mask(obj[:, start:end], length)

    def run(method):
        if method == "native":
            return native()
        if method == "ordered":
            return qsa._from_heads(heads(), mask)
        if method == "membership":
            return api.prefix(heads(), mask)
        if method == "triangle":
            return tri.select(q, k, mask)
        raise ValueError(method)

    # Compare every four-head score used for ranking, then issue one mask
    # comparison per aligned SDPA query block. Never time the comparisons.
    ref = heads().relu().sum(-2) / 128**0.5
    reduced = tri._score(api._loaded(q.device), tri._prepare(q, k, mask))
    num = 0
    for begin in range(2048, n, 512):
        end = min(n, begin + 512)
        pos = torch.arange(begin, end, device=q.device)
        active = torch.arange(w, device=q.device)[None, :] < ((pos + 1) // 4)[:, None]
        a = ref[0, begin:end][active]
        b = reduced[begin:end, :w][active]
        ev.check(
            torch.equal(a.view(torch.int32), b.view(torch.int32)),
            "Changed sparse score",
        )
        num += a.numel()
    del a, b, ref, reduced
    selected = {k: run(k) for k in audit.METHODS}
    ev.check(
        torch.equal(selected["native"], selected["ordered"]),
        "Changed direct-call order",
    )
    for name in ("membership", "triangle"):
        ev.check(isinstance(selected[name], api.Membership), "Rust kernel did not run")
    ev.check(
        torch.equal(selected["membership"].bits, selected["triangle"].bits),
        "Different packed group mask",
    )
    digests = []
    for first, last, length in passage._tiles(n, 1024):
        expected = expand(selected["native"], first, last, length)
        for y in audit.METHODS[1:]:
            z = expand(selected[y], first, last, length)
            ev.check(torch.equal(z, expected), "Different attention mask")
            del z
        digests.append(accuracy.checksum(expected))
        del expected

    stats = {
        "n": n,
        "score_count": num,
        "inputs": [accuracy.checksum(x) for x in (q, k)],
        "indices": accuracy.checksum(selected["native"]),
        "index_bytes": selected["native"].nbytes,
        "packed": accuracy.checksum(selected["triangle"].bits),
        "packed_bytes": selected["triangle"].bits.nbytes,
        "masks": digests,
        "times": {},
    }
    del selected

    def pipeline(method, include_masks):
        chosen = run(method)
        if include_masks:
            for begin, end, limit in passage._tiles(n, 1024):
                out = expand(chosen, begin, end, limit)
                del out
        return chosen

    for phase in audit.PHASES:
        do_masks = phase == "with_masks"
        for key in audit.METHODS:
            pipeline(key, do_masks)
        entries = {name: {"ms": [], "peak_bytes": 0} for name in audit.METHODS}
        for i in range(audit.ROUNDS):
            order = audit.order(i)
            for key in order:
                torch.cuda.reset_peak_memory_stats()
                used = torch.cuda.memory_allocated()
                start = r.clock()
                tmp = pipeline(key, do_masks)
                dt = (r.clock() - start) / 1e6
                raised = torch.cuda.max_memory_allocated() - used
                del tmp
                entries[key]["ms"].append(dt)
                entries[key]["peak_bytes"] = max(entries[key]["peak_bytes"], raised)
        stats["times"][phase] = entries
    return stats


def decode(prefix, cap, d):
    api = prefix.integration.membership
    ranking = prefix.ranking
    width = cap // 4
    positions = torch.arange(cap - d, cap, device="cuda")
    samples = [
        torch.randn((d, 4, width), device=positions.device) for _ in head_check.STARTS
    ]
    samples[0].zero_()
    samples[1].round_()
    samples[2][:, :, ::2] = torch.inf
    fns = {
        "triton": lambda x: ranking.mask(x, positions),
        "rust": lambda x: api.decode(x, positions),
    }
    out = []
    for x in samples:
        expected = fns["triton"](x)
        actual = fns["rust"](x)
        ev.check(
            actual is not None and torch.equal(expected, actual),
            "Changed decode membership",
        )
        out.append(accuracy.checksum(actual))
    return {
        "capacity": cap,
        "width": d,
        "output": out,
        "us": head_bench.run_events(fns, samples),
    }


@torch.inference_mode()
def main(args):
    if args.output.exists():
        raise ValueError("Use a new measurement file")
    r.setup()
    records = ev.read(args.records / "reference.json")
    data = r.environment(
        [summarize.SOURCES.get(f, ev.HERE) / f for f in sorted(audit.SOURCES)]
    )
    data.update(
        build=study.experiment.check_build(summarize.ATTN), prefill=[], decode=[]
    )
    api = study.experiment.kernel()
    data["tree"] = triplets()
    for n in audit.LENGTHS:
        case = query(api, n)
        data["prefill"].append(case)
        print("checked prefill", n, case["score_count"], flush=True)
    for cap in audit.CAPACITIES:
        for d in audit.WIDTHS:
            data["decode"].append(decode(api, cap, d))
        print("checked decode", cap, flush=True)
    data["verified"] = ev.fingerprint(data)
    audit.validate(data, records, git=True)
    r.save(args.output, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    main(p.parse_args())
