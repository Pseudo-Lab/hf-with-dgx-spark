"""Test all 20,480 expert matrices against a separate dense BF16 reconstruction."""

import argparse
import gc
import hashlib
import json
import subprocess
from collections import Counter
from importlib import import_module
from pathlib import Path

import evidence as ev
import lane_model_run as build
import matrix_grid_check as matrix
import stripe_export as export
import stripe_kernel_check as check
import torch
from torch.nn.functional import silu

import kernels


def sha(t):
    return hashlib.sha256(
        t.detach().view(torch.uint8).contiguous().cpu().numpy()
    ).hexdigest()


def read(folder, index, shape, dtype, n, h):
    # Materialize the complete private file on the CPU. A mapped page is
    # never handed to the GPU as an input pointer.
    kind = "words" if dtype == torch.int32 else "scales"
    path = folder / f"{index:02}.{kind}"
    host = torch.empty(shape, dtype=dtype, device="cpu")
    ev.check(host.nbytes == n and path.stat().st_size == n, "Wrong stripe file length")
    with path.open("rb") as f:
        ev.check(f.readinto(host.numpy()) == n and not f.read(1), "Short read")
    ev.check(sha(host) == h, "Different canonical bytes")
    x = host.cuda()
    ev.check(sha(x) == h, "Device transfer changed a byte")
    return x


def load(folder, index, api, ref, table, *, validate=True):
    m, k = check.GEO[index % 2]
    count, meta = export.sizes(index)
    words = ref["candidates"]["stripe"]["words"]
    raw = read(folder, index, (256, m, k // 8), torch.int32, count, words)
    codes = read(folder, index, (256, m // 128), torch.uint8, meta, ref["scales"])
    levels = matrix.pad(table)
    enc = build.signed(api, {"grids": {"2": levels}}, 2, walsh=True, sign128=True)
    base = enc.pack(raw, radix84=True)
    op = api.scale_stripes(base, codes)
    if validate:
        build.complete(enc.levels, raw, base, walsh=True, sign128=True)
        check_book(op, base, enc.levels, codes)
    row = {
        "matrix": index,
        "source": ref["input"],
        "words": words,
        "scales": ref["scales"],
        "table": sha(op.table),
        "packed": sha(op.low),
        "bytes": op.table.nbytes + op.low.nbytes,
    }
    return op, base, enc.levels, raw, codes, row


def check_book(op, base, levels, codes):
    ev.check(
        op.validate() == base.validate() and op.low.data_ptr() == base.low.data_ptr(),
        "Unexpected storage duplication",
    )
    table = op.table[:512].view(torch.uint8).view(128, 16)
    pairs = levels[::2].contiguous().view(torch.uint8).repeat_interleave(2, dim=0)
    signs = base.table.view(torch.uint8).view(128, 16)[1::2].reshape(128, 8)
    ev.check(
        torch.equal(table[:, :8], pairs)
        and torch.equal(table[:, 8:], signs)
        and torch.equal(op.table[512:].view(torch.uint8), codes.flatten()),
        "Bad scaled lookup table",
    )


def dense(api, levels, raw, codes, data):
    # Reference loads every one of the original 8-value groups from
    # the CPU format. It never calls radix84_pack or uses the tiled data.
    rows = []
    for w, c, x in zip(raw.split(8), codes.split(8), data.split(8), strict=True):
        y = api.reference(w, levels, walsh=True, sign128=True)
        s = (c.to(torch.int16) + 0x3F00).view(torch.bfloat16)
        z = (y.float() * s.repeat_interleave(128, 1).unsqueeze(-1).float()).bfloat16()
        rows.append(torch.bmm(z, x.unsqueeze(-1)).squeeze(-1))
    return torch.cat(rows)


def act(g):
    a, b = g.chunk(2, -1)
    return silu(a) * b


def same(a, b):
    ev.check(
        a.shape == b.shape
        and a.dtype == b.dtype == torch.bfloat16
        and torch.equal(a.view(torch.int16), b.view(torch.int16)),
        "BF16 changed",
    )


def pair(api, ops, x, ids):
    with api.single_route_tables():
        gate = ops[0].project(x, ids)
        return ops[1].project(act(gate), ids)


def exercise(api, binding, x, ids, ops, reference):
    a, b = reference
    with api.single_route_tables(False), api.front.observe() as hits:
        same(ops[0].project(x, ids), a)
        down = act(a)
        same(ops[1].project(down, ids), b)
        with api.single_route_tables():
            for j in range(32):
                routes = ids[j : j + 1]
                gate = ops[0].project(x[j : j + 1], routes)
                same(gate, a[j * 8 : j * 8 + 8])
                same(ops[1].project(act(gate), routes), b[j * 8 : j * 8 + 8])
        for j in (0, 16):
            panel, packed = api._panel(binding, x[j : j + 16], ids[j : j + 16], *ops)
            gate = panel(packed, True)
            same(gate, a[8 * j : 8 * j + 128])
            inputs = act(gate)
            view = inputs.view(-1, 4, 4, 2).transpose(1, 2).contiguous().view_as(inputs)
            same(panel(view, False), b[8 * j : 8 * j + 128])
        same(api.grouped(x, ids, *ops, silu), b)
    return dict(Counter(hits))


def timed(api, binding, variants, x, ids, want, profile=check.STANDARD):
    def call(t):
        if profile.warps is None or t not in profile.warps:
            return launch_pair(t)
        dims = tuple(profile.warps[t])
        with api.quint_warps(token=dims, panel=dims):
            return launch_pair(t)

    def launch_pair(t):
        if len(ids) == 1:
            return pair(api, variants[t], x, ids)
        launch, packed = api._panel(binding, x, ids, *variants[t])
        z = act(launch(packed, True))
        return launch(
            z.view(-1, 4, 4, 2).transpose(1, 2).contiguous().view_as(z), False
        )

    order = profile.order
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    graphs = {}
    output = {}
    with torch.cuda.stream(stream):
        for t in order[: len(order) // 2]:
            for _ in range(2):
                call(t)
            graph = torch.cuda.CUDAGraph()
            # Only opt in for a capture owned by this runner. The two
            # uncaptured warmups above enforce normal device checks.
            token = api.checks._CAPTURING.set(True)
            try:
                with torch.cuda.graph(graph, stream=stream):
                    output[t] = call(t)
            finally:
                api.checks._CAPTURING.reset(token)
            graphs[t] = graph
            graph.replay()
        same(output[order[1]], output[order[0]])
        same(output[order[2]], want)
        events = []
        for _ in range(check.TRIALS):
            run = []
            for t in order:
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(check.REPEATS):
                    graphs[t].replay()
                end.record()
                run.append((start, end))
            events.append(run)
        stream.synchronize()
        if profile.warps is not None:
            for result in output.values():
                same(result, want)
        same(output[order[1]], output[order[0]])
        same(output[order[2]], want)
        times = [
            [a.elapsed_time(b) * 1000 / check.REPEATS for a, b in trial]
            for trial in events
        ]
        hashes = {k: sha(v) for k, v in output.items()}
    torch.cuda.current_stream().wait_stream(stream)
    return {"output": hashes, "us": times}


def prepare(folder, idx, api, ref, table, inp):
    op, base, levels, raw, codes, row = load(folder, idx, api, ref, table)
    tied = api.scale_stripes(base, torch.full_like(codes, 128))
    return (base, tied, op), row, dense(api, levels, raw, codes, inp)


def stage_pair(a, i, api, binding, refs, parent, rng, profile, prepare_pair):
    x = torch.randn(32, 2048, device="cuda", dtype=torch.bfloat16, generator=rng)
    ids = torch.arange(256, device=x.device).reshape(32, 8)
    ops = {k: [] for k in profile.order[: len(profile.order) // 2]}
    ref = []
    records = []
    for side in range(2):
        idx = i * 2 + side
        inp = x.repeat_interleave(8, 0) if side == 0 else act(ref[0])
        variants, row, result = prepare_pair(
            a.private, idx, api, refs["rows"][idx], parent["levels"][idx], inp
        )
        for name, op in zip(ops, variants, strict=True):
            ops[name].append(op)
        ev.check(bool(torch.isfinite(result).all()), "Invalid reference projection")
        row["bf16"] = sha(result)
        records.append(row)
        ref.append(result)
    hits = exercise(api, binding, x, ids, ops[profile.order[2]], ref)
    ev.check(hits == profile.hits, "Unexpected projection dispatch")
    trials = {}
    for n in (1, 8):
        j = (i % (32 // n)) * n
        trials[str(n)] = timed(
            api,
            binding,
            ops,
            x[j : j + n],
            ids[j : j + n],
            ref[1][8 * j : 8 * (j + n)],
            profile,
        )
    return {"input": sha(x), "projections": records, "calls": hits, "trials": trials}


@torch.inference_mode()
def run(a, *, profile=check.STANDARD, prepare_pair=prepare, fetch=check.inputs):
    torch.set_num_threads(1)
    refs, parent = fetch(a.inputs, True)
    a.folder.mkdir(parents=True, exist_ok=False)
    lib = kernels.get_local_kernel(ev.HERE / "build")
    api = import_module(lib.__name__ + ".lane_tables")
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = lib.front.qualify(dev)
    rng = torch.Generator(device=dev).manual_seed(check.SEED)

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ev.HERE, text=True).strip()

    ev.check(not git("status", "--porcelain"), "Use a clean checkout")
    (ptx,) = (ev.HERE / "build").rglob("device.ptx")
    data = {
        "model": ev.REVISION,
        "gpu": torch.cuda.get_device_name(dev),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "revision": git("rev-parse", "HEAD"),
        "ptx": export.digest(ptx),
        "parent": refs["verified"],
        "seed": check.SEED,
        "source": {k: export.digest(ev.HERE / k) for k in profile.sources},
        "order": profile.order,
        "repeats": check.REPEATS,
        "layers": [],
    }
    if profile.warps is not None:
        data["warps"] = profile.warps
    for i in range(40):
        row = stage_pair(a, i, api, binding, refs, parent, rng, profile, prepare_pair)
        data["layers"].append(row)
        print("checked", i, torch.cuda.max_memory_allocated(), flush=True)
        gc.collect()
    data["peak"] = torch.cuda.max_memory_allocated()
    data["verified"] = ev.fingerprint(data)
    out = a.folder / "measure.json"
    out.write_text(json.dumps(data, indent=1, allow_nan=False) + "\n")
    result = check.audit(data, refs, True, profile)
    (a.folder / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("private", type=Path)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    run(ap.parse_args())
