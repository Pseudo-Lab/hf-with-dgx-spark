"""Time clone, transfer and CUDA Rust encoding separately on resident mappings."""

import argparse
import ctypes
import importlib
import mmap
import resource
from pathlib import Path
from time import perf_counter_ns

import torch

import dash_run as dash
import evidence as ev
import expert_import_check as check
import lossless_import_run as old
import record as r
import retrieval_check
import search_check
import study


def resident(x):
    page = mmap.PAGESIZE
    p = x.data_ptr()
    head = p % page
    n = (head + x.nbytes + page - 1) // page
    bits = (ctypes.c_ubyte * n)()
    fn = ctypes.CDLL(None, use_errno=True).mincore
    fn.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p)
    fn.restype = ctypes.c_int
    if fn(p - head, x.nbytes + head, bits):
        raise OSError(ctypes.get_errno(), "mincore failed")
    return (
        head,
        n,
        bytes(bits).translate(bytes(i & 1 for i in range(256))).count(b"\x01"),
    )


def io():
    major = resource.getrusage(resource.RUSAGE_SELF).ru_majflt
    line = next(
        v
        for v in Path("/proc/self/io").read_text().splitlines()
        if v.startswith("read_bytes:")
    )
    return major, int(line.split()[1])


def trial(x, method, device, mod, functions):
    ev.check(method in check.PATHS, "Unknown import path")
    begin, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    torch.cuda.synchronize()
    major, reads = io()
    t0 = perf_counter_ns()
    if method == "A":
        tmp = x.clone()
        t1 = perf_counter_ns()
    else:
        tmp = x
        t1 = t0
    if method != "B":
        cuda = tmp.to(device)
        torch.cuda.synchronize()
        t2 = perf_counter_ns()
    else:
        t2 = t1
    begin.record()
    if method == "B":
        table = mod._encode(x, device, functions)
    else:
        table = mod.lossless.encode(cuda, rust_pack=True)
    end.record()
    end.synchronize()
    t3 = perf_counter_ns()
    faults, read = io()
    data = {
        "path": method,
        "clone_ns": t1 - t0,
        "transfer_ns": t2 - t1,
        "encode_ns": t3 - t2,
        "encode_cuda_ns": round(begin.elapsed_time(end) * 1e6),
        "major": faults - major,
        "read_bytes": read - reads,
    }
    return table, data


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(parents=True, exist_ok=True)
    path = a.folder / "timing.json"
    tmp = path.with_suffix(".pending")
    ev.check(not path.exists() and not tmp.exists(), "Use a new timing directory")
    refs = check.reference(a)
    api, *_ = dash.modules()
    loader = importlib.import_module(api.__name__ + ".loader")
    mod = importlib.import_module(api.__name__ + ".mapped_pack")
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    d.update(
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        mapped=ev.fingerprint(refs[1]),
        page_bytes=mmap.PAGESIZE,
        cases=[],
    )
    device = torch.device("cuda", torch.cuda.current_device())
    torch.empty(1, device=device)
    mod.mapped_grams._device(device)
    functions = mod.pack_lossless.binding(device)
    reader = loader._Shards(a.root)
    start = r.clock()
    inputs = mod._views(reader, loader.PREFIX, 40)
    d["views_ns"] = r.clock() - start
    for i, matrix in enumerate(refs[1]["experts"]):
        x = inputs.popleft()
        head, n, before = resident(x)
        # Under cache pressure a range can be partially evicted by the
        # time mincore runs. Retry only the untimed preparation. Keep
        # the cost and page counts of every call, even the first failure.
        attempts = []
        populate = 0
        for _ in range(check.TRIES):
            start = perf_counter_ns()
            mod._populate(x)
            populate += perf_counter_ns() - start
            live = resident(x)[2]
            attempts.append(live)
            if live == n:
                break
            print("pages", i, live, "of", n, flush=True)
        ev.check(live == n, f"Incomplete mapping at {i}: {attempts} of {n}")
        if i < 2:
            for key in check.PATHS:
                warm, _ = trial(x, key, device, mod, functions)
                del warm
        row = {
            "identity": matrix["identity"],
            "head": head,
            "pages": n,
            "before": before,
            "resident": live,
            "attempts": attempts,
            "populate_ns": populate,
            "steps": [],
            "equal": [],
        }
        # Retain the six packed tables until timing ends. No host checksum
        # or independent reference calculation is placed inside a timed region.
        tables = []
        for key in check.order(i):
            table, data = trial(x, key, device, mod, functions)
            check.validate_timing(data, key)
            row["steps"].append(data)
            tables.append(table)
        first = tables[0]
        fields = check.prior.prior.old.FIELDS
        row["fields"] = {k: r.checksum(getattr(first, k)) for k in fields}
        ev.check(row["fields"] == matrix["rust"], "Changed packed projection")
        for other in tables:
            for k in fields:
                old.same(getattr(first, k), getattr(other, k), k)
            row["equal"].append(True)
        d["cases"].append(row)
        del x, first, other, table, tables
        if (i + 1) % 10 == 0:
            print(
                "matrices",
                i + 1,
                "first read",
                round(sum(c["populate_ns"] for c in d["cases"]) / 1e9, 3),
                flush=True,
            )
            r.save(tmp, d)
    ev.check(not inputs, "Extra input mapping")
    d["verified"] = ev.fingerprint(d)
    print("complete", check.verify(d, refs, True)["all"], flush=True)
    r.save(tmp, d)
    tmp.rename(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    check.args(p)
    p.set_defaults(git=True)
    run(p.parse_args())
