"""Change the reuse distance of the same 256 experts in each Qwen4 layer."""

import argparse
import gc
import json
import subprocess
from contextlib import nullcontext
from importlib import import_module
from pathlib import Path

import dual_kernel_run as load
import evidence as ev
import quint_reuse_check as check
import stripe_kernel_run as core
import torch

import kernels


def project(api, ops, rows, labels, name):
    base, _, suffix = name.partition("_")
    warps = tuple(check.kernel.PROFILE.warps.get(base, (8, 8)))
    sign_source = api.warp_signs() if suffix == "reg" else nullcontext()
    digits = api.quint_digits(suffix) if suffix not in ("", "reg") else nullcontext()
    with api.quint_warps(token=warps), sign_source, digits:
        return [
            core.pair(api, ops, r, ids)
            for r, ids in zip(rows.split(1), labels.split(1), strict=True)
        ]


def capture(api, stream, ops, x, ids, name):
    for _ in range(2):
        project(api, ops, x[:1], ids[:1], name)
    graph = torch.cuda.CUDAGraph()
    with api.front.observe(graph_only=True) as hits:
        token = api.checks._CAPTURING.set(True)
        try:
            with torch.cuda.graph(graph, stream=stream):
                outputs = project(api, ops, x, ids, name)
        finally:
            api.checks._CAPTURING.reset(token)
    family = "dual84" if name.removesuffix("_reg") == "dual" else "quint84"
    suffix = name.partition("_")[2]
    route = {"": "_token_", "reg": "_warp_"}.get(suffix, "_" + suffix + "_")
    pair = [family + route + side for side in ("up", "down")]
    ev.check(
        len(x) == len(ids) and len(x) in (127, check.CALLS) and hits == pair * len(x),
        "Unexpected captured token path",
    )
    return graph, outputs, [hits.count(k) for k in pair]


def restore(outputs, index, goal):
    # Recover all routes in the original order and require the bytes
    # of every additional visit to agree with the associated first one.
    scheduled = torch.stack(outputs)
    first = torch.tensor([index.index(i) for i in range(32)], device=scheduled.device)
    canonical = scheduled.index_select(0, first)
    full = canonical.index_select(0, torch.tensor(index, device=scheduled.device))
    core.same(scheduled, full)
    digest = core.sha(canonical)
    ev.check(digest == goal, "Different decoded expert outputs")
    return digest


def measure(captures, x, ids, inputs, routes, window, order, goal):
    index = check.rows(window)
    idx = torch.tensor(index, device=x.device)
    x.copy_(inputs.index_select(0, idx))
    ids.copy_(routes.index_select(0, idx))
    for graph, outputs, _ in captures.values():
        graph.replay()
        restore(outputs, index, goal)
    # Graphs have fixed addresses. Only the order of the
    # activation rows and matching routes was updated outside timing.
    trials = []
    for _ in range(check.TRIALS):
        row = []
        for label in order:
            begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            begin.record()
            captures[label][0].replay()
            end.record()
            row.append((begin, end))
        trials.append(row)
    torch.cuda.current_stream().synchronize()
    return {
        "rows": index,
        "calls": {k: v[2] for k, v in captures.items()},
        "output": {k: restore(v[1], index, goal) for k, v in captures.items()},
        "elapsed_ms": [
            [begin.elapsed_time(end) for begin, end in row] for row in trials
        ],
    }


def hot(captures, x, ids, inputs, routes, layer, length, order, goal, study):
    """Same weights and graph addresses. Only the route dwell time changes."""
    plan = study.indices(layer, length)
    first = {}
    for i, group in enumerate([g for seq in plan for g in seq]):
        first.setdefault(group, i)
    first = torch.tensor([first[g] for g in range(32)], device=x.device)
    flat = torch.tensor(plan, device=x.device, dtype=torch.long)
    outputs = {k: [] for k in captures}
    times = []
    for p, idx in enumerate(flat.unbind(0)):
        x.copy_(inputs.index_select(0, idx))
        ids.copy_(routes.index_select(0, idx))
        for name in order:
            captures[name][0].replay()
        # Keep correctness work out of the measured interval. Two
        # consecutive timings in each direction balance launch order.
        elapsed = []
        for t in range(study.trials(length)):
            row = []
            for name in study.mirror(order, t + p):
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                captures[name][0].replay()
                end.record()
                row.append((start, end))
            elapsed.append(row)
        torch.cuda.current_stream().synchronize()
        times.append([[a.elapsed_time(b) for a, b in row] for row in elapsed])
        for name, (_, out, _) in captures.items():
            outputs[name].append(torch.stack(out))
    digests = {}
    for name, rows in outputs.items():
        observed = torch.cat(rows)
        canonical = observed.index_select(0, first)
        core.same(observed, canonical.index_select(0, flat.flatten()))
        digests[name] = core.sha(canonical)
        ev.check(digests[name] == goal, "Different repeated BF16 projection")
    return {
        "schedule": ev.fingerprint(plan),
        "calls": {k: v[2] for k, v in captures.items()},
        "output": digests,
        "elapsed_ms": times,
    }


def trace_windows(api, stream, ops, control, inputs, layer, study):
    """The trace drives each label. Activation vectors deliberately stay synthetic."""
    import hashlib

    data = torch.frombuffer(bytearray(study.read()), dtype=torch.uint8)
    data = (
        data.view(study.STEPS, 40, study.SLOTS, 8)[:, layer]
        .contiguous()
        .to(device=inputs.device, dtype=torch.long)
    )
    bank = {}
    for size in study.SIZES:
        x = inputs.repeat(check.VISITS, 1)[:size]
        ids = data[:size, 0].contiguous()
        bank[size] = (
            x,
            ids,
            {name: capture(api, stream, ops, x, ids, name) for name in study.NAMES},
        )
    hasher = hashlib.sha256()
    batches = []
    calls = {str(n): {key: c[2] for key, c in v[2].items()} for n, v in bank.items()}
    for seq, (slot, start, length) in enumerate(study.blocks(layer)):
        x, ids, captures = bank[length]
        labels = data[start : start + length, slot].contiguous()
        sample = (
            torch.arange(start, start + length, device=x.device) + 7 * slot
        ) % len(inputs)
        values = inputs.index_select(0, sample)
        with api.single_route_tables(False):
            # Original dual84 storage, independent of the quint84 reordering.
            gate = control[0].project(values, labels)
            expected = control[1].project(core.act(gate), labels)
        ev.check(torch.isfinite(expected).all().item(), "Invalid dual reference")
        hasher.update(expected.view(torch.uint8).cpu().numpy())
        ticks = {}
        for layout in study.sequence(layer, seq):
            index = torch.tensor(study.permutation(layout, length), device=x.device)
            ids.copy_(labels.index_select(0, index))
            x.copy_(values.index_select(0, index))
            goal = expected.view(length, 8, 2048).index_select(0, index)
            order = study.order(layer, seq, layout)
            for name in order[: len(study.NAMES)]:
                captures[name][0].replay()
            times = []
            for name in order:
                a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                captures[name][0].replay()
                b.record()
                times.append((a, b))
            stream.synchronize()
            ticks[layout] = [a.elapsed_time(b) for a, b in times]
            for _, out, _ in captures.values():
                core.same(torch.stack(out), goal)
        batches.append(ticks)
    digest = hasher.hexdigest()
    return {
        "calls": calls,
        "reference": digest,
        "same": dict.fromkeys(study.NAMES, digest),
        "elapsed_ms": batches,
        "routes": study.SHA,
        "schedule": study.fingerprint(layer),
    }


def layer(private, api, refs, rng, raw, i, study, *, repeat=False, trace=False):
    prior = raw["layers"][i]
    inputs = torch.randn(32, 2048, device="cuda", dtype=torch.bfloat16, generator=rng)
    routes = torch.arange(256, device=inputs.device).reshape(32, 8)
    ev.check(core.sha(inputs) == prior["input"], "Wrong activations")
    records = []
    probe = inputs
    earlier = []
    ordered = []
    for j, ref in enumerate(prior["projections"]):
        m = 2 * i + j
        old, base, levels, words, scales, row = load.load(
            private, m, api, refs["rows"][m], refs["levels"][m], validate=False
        )
        new = api.quintets(words, scales, levels)
        row["prior"] = row["packed"]
        row["packed"] = core.sha(new.low)
        ev.check(
            row == {k: v for k, v in ref.items() if k != "bf16"}
            and torch.equal(old.table, new.table),
            "Packed weight or lookup changed",
        )
        # Validate the ordinary route for each side before pairing them.
        # The timed token paths must match the final dense result as well.
        with api.single_route_tables(False):
            values = new.project(probe, routes)
        row["bf16"] = core.sha(values)
        ev.check(row["bf16"] == ref["bf16"], "Changed BF16 projection")
        if j == 0:
            probe = core.act(values)
        records.append(row)
        earlier.append(old)
        ordered.append(new)
        del words, levels, scales, base
    result = {
        "input": core.sha(inputs),
        "projections": records,
        "order": study.schedule(i),
        "windows": {},
    }
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    if trace:
        with torch.cuda.stream(stream):
            result["windows"] = trace_windows(
                api, stream, ordered, earlier, inputs, i, study
            )
        torch.cuda.current_stream().wait_stream(stream)
        study.measured(result, i, prior)
        return result
    with torch.cuda.stream(stream):
        x = inputs.repeat(check.VISITS, 1)
        ids = routes.repeat(check.VISITS, 1)
        captures = {
            name: capture(
                api,
                stream,
                earlier if name.removesuffix("_reg") == "dual" else ordered,
                x,
                ids,
                name,
            )
            for name in study.NAMES
        }
        for window, order in result["order"]:
            if repeat:
                result["windows"][str(window)] = hot(
                    captures,
                    x,
                    ids,
                    inputs,
                    routes,
                    i,
                    window,
                    order,
                    records[1]["bf16"],
                    study,
                )
            else:
                result["windows"][str(window)] = measure(
                    captures, x, ids, inputs, routes, window, order, records[1]["bf16"]
                )
    torch.cuda.current_stream().wait_stream(stream)
    study.measured(result, i, prior)
    return result


@torch.inference_mode()
def run(a):
    torch.set_num_threads(1)
    if a.warp_signs or a.quint_digits or a.quint_hot or a.quint_pairs or a.quint_trace:
        if a.quint_trace:
            import quint_trace_check as study
        elif a.quint_pairs:
            import quint_pairs_check as study
        elif a.quint_hot:
            import quint_hot_check as study
        elif a.quint_digits:
            import quint_digits_check as study
        else:
            import warp_signs_check as study

        sources = study.PROFILE.sources
        warps = study.PROFILE.warps
        expected = study.PROFILE.ptx
    else:
        study = check
        sources = check.SOURCES
        warps = check.kernel.PROFILE.warps
        expected = check.kernel.PROFILE.ptx

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ev.HERE, text=True).strip()

    ev.check(not git("status", "--porcelain"), "Use a clean checkout")
    raw, before = check.kernel.verify(a.inputs / "quint-kernel", a.inputs, True)
    refs, _ = check.kernel.dual.inputs(a.inputs, True)
    a.folder.mkdir(parents=True, exist_ok=False)
    lib = kernels.get_local_kernel(ev.HERE / "build")
    api = import_module(lib.__name__ + ".lane_tables")
    device = torch.device("cuda", torch.cuda.current_device())
    lib.front.qualify(device)
    rng = torch.Generator(device=device).manual_seed(check.kernel.core.SEED)
    (ptx,) = (ev.HERE / "build").rglob("device.ptx")
    ev.check(
        core.export.digest(ptx) == expected,
        "Choose the matching build for this comparison",
    )
    d = {
        "model": ev.REVISION,
        "ptx": core.export.digest(ptx),
        "revision": git("rev-parse", "HEAD"),
        "source": {
            name: core.export.digest(ev.HERE / name) for name in sorted(sources)
        },
        "parent": raw["verified"],
        "gpu": torch.cuda.get_device_name(device),
        "seed": check.kernel.core.SEED,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "warps": warps,
        "layers": [],
    }
    for i in range(40):
        d["layers"].append(
            layer(
                a.private,
                api,
                refs,
                rng,
                raw,
                i,
                study,
                repeat=a.quint_hot,
                trace=a.quint_trace,
            )
        )
        print("verified", i, torch.cuda.max_memory_allocated(), flush=True)
        gc.collect()
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    out = study.audit(d, raw, before, True)
    for k, val in (("measure", d), ("summary", out)):
        (a.folder / f"{k}.json").write_text(
            json.dumps(val, indent=1, allow_nan=False) + "\n"
        )
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("private", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--quint-trace",
        action="store_true",
        help="Replay all W3 queue labels on two-bank weights with fixed synthetic input vectors",
    )
    mode.add_argument(
        "--quint-pairs",
        action="store_true",
        help="Compare whole BF16 pairs with permuted low/high byte tables",
    )
    mode.add_argument(
        "--quint-hot",
        action="store_true",
        help="Change consecutive reuse from 1 to 128 without omitting any experts",
    )
    mode.add_argument(
        "--quint-digits",
        action="store_true",
        help="Compare independent digits with or without bounded division",
    )
    mode.add_argument(
        "--warp-signs",
        action="store_true",
        help="Compare sign sources on both layouts at eight warps",
    )
    run(p.parse_args())
