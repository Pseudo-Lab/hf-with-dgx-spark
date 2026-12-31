"""Check every element and time a fixed, preselected set of HF attention calls."""

import argparse
import hashlib
import importlib
import json
import math
import sys
from pathlib import Path

import flash_plan as p
import torch


def fingerprint(x):
    raw = x.detach().contiguous().view(torch.uint8).cpu().numpy()
    return hashlib.sha256(raw.tobytes()).hexdigest()


def differences(a, b):
    p.require(a.shape == b.shape and a.dtype == b.dtype, "Different tensor layout")
    width = {
        torch.bfloat16: torch.int16,
        torch.float16: torch.int16,
        torch.float32: torch.int32,
    }
    dtype = width[a.dtype]
    return int((a.contiguous().view(dtype) != b.contiguous().view(dtype)).sum().item())


def copy_to(dest, source):
    p.require(dest[3] is source[3], "Changed mask")
    for lhs, rhs in zip(dest[:3], source[:3], strict=True):
        p.require(
            lhs.stride() == rhs.stride()
            and lhs.shape == rhs.shape
            and lhs.dtype == rhs.dtype,
            "Changed inputs",
        )
        lhs.copy_(rhs)


def full(inputs):
    q, k, v, causal = inputs
    b, m, h, d = q.shape
    n, g = k.shape[1:3]
    p.require(m <= n and h % g == 0 and k.shape == v.shape, "Unsupported reference")

    def kv(x):
        return x.transpose(1, 2).double().repeat_interleave(h // g, dim=1)

    logits = q.transpose(1, 2).double() @ kv(k).transpose(-1, -2)
    logits.mul_(d**-0.5)
    if causal:
        cols = torch.arange(n, device=q.device)
        rows = torch.arange(m, device=q.device)
        logits.masked_fill_(cols[None, :] > rows[:, None] + (n - m), -torch.inf)
    values = (logits.softmax(-1) @ kv(v)).transpose(1, 2)
    lse = logits.logsumexp(-1)
    p.require(
        values.shape == (b, m, h, d) and lse.shape == (b, h, m), "Wrong reference shape"
    )
    return values, lse


def errors(out, lse, reference, dtype):
    want, normalizers = reference
    p.require(
        out.shape == want.shape and out.dtype == dtype and out.device == want.device,
        "Wrong output",
    )
    p.require(
        lse.shape == normalizers.shape and lse.dtype == torch.float32, "Wrong LSE"
    )
    relative = ((out.double() - want).norm() / want.norm().clamp_min(1e-12)).item()
    diff = (lse.double() - normalizers).abs().max().item()
    limit = 0.008 if dtype == torch.bfloat16 else 0.001
    p.require(0 <= relative < limit and 0 <= diff < 0.03, "Failed FP64 check")
    return {"relative_l2": relative, "max_lse_difference": diff}


def run_graph(fn, inputs):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn(*inputs)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(p.DEPTH):
            output = fn(*inputs)
    return graph, output


def replay(graph, output):
    # Poison the final allocation. Each replay must overwrite it for changed inputs.
    output.fill_(float("nan"))
    graph.replay()
    return output.clone()


def event_ns(graph, n):
    first = torch.cuda.Event(enable_timing=True)
    last = torch.cuda.Event(enable_timing=True)
    first.record()
    for _ in range(n):
        graph.replay()
    last.record()
    last.synchronize()
    ns = round(first.elapsed_time(last) * 1e6)
    p.require(ns > 0, "Bad event clock")
    return ns


def measure(graphs, case, live, inputs, answers):
    names = p.timed(case)
    rows = []
    trials = []
    # Take one common replay count across the three implementations.
    for name in names:
        graph, _ = graphs[name]
        graph.replay()
        trials.append(event_ns(graph, 4))
    repeats = max(1, min(2048, math.ceil(4 * 30_000_000 / min(trials))))
    for seed, order in p.schedule(case):
        copy_to(live, inputs[seed])
        row = {"seed": seed, "order": order, "elapsed_ns": {}, "after": {}}
        for name in order:
            graph, out = graphs[name]
            for _ in range(3):
                graph.replay()
            row["elapsed_ns"][name] = event_ns(graph, repeats)
            row["after"][name] = fingerprint(out)
            p.require(
                row["after"][name] == answers[seed][name]["no_lse"],
                "Output changed during timing",
            )
        rows.append(row)
    return {"replays": repeats, "pilot_ns": trials, "rows": rows}


def study(sweep, case, raw, timed):
    plans = p.methods(case)
    d = case["shape"][-1]
    hf, dao = sweep.policy_tiles(d, d, case["mask"] == "causal")
    p.require(
        list(hf) == plans["hf_stock"]["mn"] and list(dao) == plans["dao_full"]["mn"],
        "Policy mismatch",
    )
    inputs = {seed: sweep.make_reference(case, seed)[0] for seed in p.SEEDS}
    live = sweep.make_reference(case, p.SEEDS[0])[0]
    active = []
    for name, opt in plans.items():
        p.require(
            sweep.shared_bytes(d, d, opt["mn"]) == opt["bytes"], "Capacity disagreement"
        )
        if opt["bytes"] <= p.BUDGET:
            # Warm up the exact return conventions used later, before capture.
            raw[name](*live, True)
            active.append(name)
    graphs = {name: run_graph(timed[name], live) for name in active}
    answers = {}
    proof = []
    for seed in p.SEEDS:
        args = inputs[seed]
        copy_to(live, args)
        ref = full(args)
        observed = {}
        row = {
            "seed": seed,
            "qkv": [fingerprint(x) for x in args[:3]],
            "fp64": [fingerprint(x) for x in ref],
            "methods": observed,
        }
        baseline = None
        for name in active:
            native, lse = raw[name](*live, True)
            no_lse = timed[name](*live)
            item = errors(native, lse, ref, args[0].dtype)
            item["plain_relative_l2"] = errors(no_lse, lse, ref, args[0].dtype)[
                "relative_l2"
            ]
            first = replay(*graphs[name])
            second = replay(*graphs[name])
            p.require(
                differences(first, no_lse) == differences(second, no_lse) == 0,
                "Replay changed output",
            )
            if name == "hf_stock":
                baseline = (native.clone(), lse.clone(), no_lse.clone())
            a, b, c = baseline
            item.update(
                native=fingerprint(native),
                lse=fingerprint(lse),
                no_lse=fingerprint(no_lse),
                replays=[fingerprint(first), fingerprint(second)],
                changed_output=differences(no_lse, c),
                changed_lse=differences(lse, b),
                changed_native=differences(native, a),
                between_modes=differences(no_lse, native),
            )
            observed[name] = item
        p.require(
            row["qkv"] == [fingerprint(x) for x in live[:3]], "Live inputs modified"
        )
        answers[seed] = observed
        proof.append(row)
    stats = measure(graphs, case, live, inputs, answers)
    return {"case": case, "proof": proof, "timing": stats}


def save(path, record):
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n")
    tmp.replace(path)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pr_directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    dest = args.output
    root = args.pr_directory.resolve()
    cases = p.select(root)
    p.require(
        not dest.exists() and not dest.with_suffix(".pending").exists(),
        "Use a new destination",
    )
    p.require(
        torch.cuda.get_device_capability() == (12, 1)
        and "GB10" in torch.cuda.get_device_name(),
        "GB10 required",
    )
    sys.path.insert(0, str(root))
    sweep = importlib.import_module("sweep")
    for name in ("sweep", "hf_bundle"):
        p.require(
            Path(sys.modules[name].__file__).resolve() == root / (name + ".py"),
            "Shadowed module",
        )
    raw, timed, provenance = sweep.setup_methods("eager")
    p.require(
        {k: v["sha256"] for k, v in provenance.items()} == p.INTERFACES
        and provenance["dao_full"]["commit"] == p.DAO,
        "Changed interfaces",
    )
    p.require(
        sys.modules["hf_bundle"].HF_SNAPSHOT == p.HUB
        and sweep.SHARED_LIMIT == p.BUDGET,
        "Wrong source or capacity",
    )
    log = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "depth": p.DEPTH,
        "dao": p.DAO,
        "hf": p.HUB,
        "interfaces": p.INTERFACES,
        "pr_sources": p.FILES,
        "sources": {n: p.sha(p.HERE / n) for n in ("flash_plan.py", "flash_run.py")},
        "rows": [],
    }
    for case in cases:
        row = study(sweep, case, raw, timed)
        log["rows"].append(row)
        print(
            "case",
            len(log["rows"]),
            case["id"],
            len(row["proof"][0]["methods"]),
            flush=True,
        )
        save(dest.with_suffix(".partial"), log)
    log["verified"] = p.digest(log)
    save(dest, log)


if __name__ == "__main__":
    main()
