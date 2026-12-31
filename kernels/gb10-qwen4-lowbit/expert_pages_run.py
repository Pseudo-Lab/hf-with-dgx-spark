"""Fresh mappings for every trial, then independent whole-model starts on GB10."""

import argparse
import importlib
import mmap
import resource
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from time import perf_counter_ns as ns
from unittest.mock import patch

import torch

import dash_run as dash
import evidence as ev
import expert_import_run as base
import expert_pages_check as check
import lossless_import_run as old
import mapped_grams_run as model
import record as r
import retrieval_check
import search_check
import study


@contextmanager
def watch(api, d, *, use_pinned=False):
    """Consume worker events in the same order as the Rust encoder, not completion order."""
    mod = importlib.import_module(api.__name__ + ".mapped_pack")
    populate, touch, encode = mod._populate, mod._touch, mod._encode
    lock = Lock()
    seen = {}
    d.update(population=[], page_size=mmap.PAGESIZE, compared=[])

    def start(x):
        result = populate(x)
        with lock:
            ev.check(result is x and id(x) not in seen, "Reused population")
            seen[id(x)] = {
                "nbytes": x.nbytes,
                "populated": True,
                "touch": False,
                "samples": 0,
            }
        return result

    def sample(x):
        result = touch(x)
        with lock:
            rec = seen.setdefault(
                id(x),
                {"nbytes": x.nbytes, "populated": False, "touch": False, "samples": 0},
            )
            ev.check(result is x and not rec["touch"], "Repeated or copied input")
            rec.update(touch=True, samples=x.nbytes // mmap.PAGESIZE + 1)
        return result

    if use_pinned:
        d["pinned_reads"] = []
    compare = mod._compare

    def record(x, *args):
        if use_pinned:
            if type(x) is not mod.pack_lossless._PinnedInput or x.numel() != 1 << 25:
                raise ValueError("Expected a private pinned input")
            d["pinned_reads"][-1] += 1
        elif not x.is_cuda or x.numel() != 1 << 25:
            raise ValueError("Invalid CUDA stage")
        compare(x, *args)
        d["compared"][-1] += x.numel()

    def consume(x, dev, functions, *, pinned=False):
        ev.check(pinned is use_pinned, "Mismatched encoder")
        if pinned:
            d["pinned_reads"].append(0)
        with lock:
            d["population"].append(seen.pop(id(x)))
            d["compared"].append(0)
        if pinned:
            return encode(x, dev, functions, pinned=True)
        return encode(x, dev, functions)

    with (
        patch.object(mod, "_populate", start),
        patch.object(mod, "_touch", sample),
        patch.object(mod, "_encode", consume),
        patch.object(mod, "_compare", record),
    ):
        yield
    ev.check(not seen, "Did not encode all the prepared files")


def fresh(root, key, shape, loader, mod):
    reader = loader._Shards(root)
    x = reader.tensor(key, shape, torch.bfloat16, backend="mmap")
    identity = mod.mapped_grams._identity(root / reader.files[key])
    mod.mapped_grams._check_views([x], [identity], [shape])
    return x


def trial(x, path, dev, mod, functions, *, paired=False):
    pinned = path.islower()
    ev.check(not pinned or (paired and path in check.PAIRED), "Invalid pinned path")
    path = path.upper()
    head, n, live = base.resident(x)
    observed = 0
    original = mod._compare

    def count(src, *args):
        nonlocal observed
        if type(src) is mod.pack_lossless._PinnedInput:
            ev.check(src.numel() == 1 << 25 and pinned, "Invalid pinned read")
            observed += 1
        else:
            ev.check(not pinned and src.is_cuda, "Default mode expected")
        original(src, *args)

    ev.check(n == live, "Expected an independent, fully resident mapping")
    torch.cuda.synchronize()
    major, reads = base.io()
    minor = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
    begin = ns()
    if path in ("B", "C"):
        mod._populate(x)
        p = ns()
    else:
        p = begin
    if path in ("C", "D"):
        mod._touch(x)
        t = ns()
    else:
        t = p
    if path == "A":
        tmp = x.clone().to(dev)
        torch.cuda.synchronize()
        c = ns()
        table = mod.lossless.encode(tmp, rust_pack=True)
    else:
        c = t
        if paired:
            with patch.object(mod, "_compare", count):
                table = mod._encode(x, dev, functions, pinned=pinned)
        else:
            table = mod._encode(x, dev, functions)
    torch.cuda.synchronize()
    end = ns()
    m = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
    faults, read = base.io()
    step = {
        "path": path,
        "head": head,
        "pages": n,
        "live": live,
        "populate_ns": p - begin,
        "touch_ns": t - p,
        "stage_ns": c - t,
        "encode_ns": end - c,
        "total_ns": end - begin,
        "samples": x.nbytes // mmap.PAGESIZE + 1 if path in ("C", "D") else 0,
        "minor": m - minor,
        "major": faults - major,
        "read_bytes": read - reads,
    }
    if paired:
        step.update(pinned=pinned, pinned_reads=observed)
    check.verify_step(step, path, x.nbytes)
    return table, step


@torch.inference_mode()
def imports(a):
    paths = check.PAIRED if a.paired else check.PATHS
    r.setup()
    a.folder.mkdir(parents=True, exist_ok=True)
    dest = a.folder / "imports.json"
    tmp = dest.with_suffix(".pending")
    ev.check(not dest.exists() and not tmp.exists(), "Choose a new timing directory")
    refs = check.base.reference(a)
    api, *_ = dash.modules()
    loader = importlib.import_module(api.__name__ + ".loader")
    mod = importlib.import_module(api.__name__ + ".mapped_pack")
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    d.update(
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        mapped=ev.fingerprint(refs[1]),
        page_size=mmap.PAGESIZE,
        cases=[],
    )
    if a.paired:
        d["paired"] = True
    device = torch.device("cuda", torch.cuda.current_device())
    torch.empty(1, device=device)
    mod.mapped_grams._device(device)
    functions = mod.pack_lossless.binding(device)
    for i, matrix in enumerate(refs[1]["experts"]):
        identity = matrix["identity"]

        def view(identity=identity, i=i):
            return fresh(a.root, identity["key"], mod.PROJECTIONS[i % 2], loader, mod)

        # Retain this mapping for just the current projection. The eight
        # timed mappings below have no prior CUDA or CPU readers.
        warm = view()
        mod._populate(warm)
        if i < 2:
            for k in paths:
                first, _ = trial(view(), k, device, mod, functions, paired=a.paired)
                del first
        row = {"identity": identity, "steps": [], "equal": [], "fields": {}}
        for j, key in enumerate(check.order(i, paths)):
            x = view()
            pages = base.resident(x)
            attempts = []
            while pages[2] < pages[1] and len(attempts) < check.base.TRIES - 1:
                attempts.append(pages[2])
                mod._populate(warm)
                pages = base.resident(x)
            table, step = trial(x, key, device, mod, functions, paired=a.paired)
            row["steps"].append({**step, "unready": attempts})
            if j == 0:
                ref = table
                row["fields"] = {
                    k: r.checksum(getattr(table, k)) for k in check.model.old.FIELDS
                }
                ev.check(row["fields"] == matrix["rust"], "Different payload")
            for k in check.model.old.FIELDS:
                old.same(getattr(table, k), getattr(ref, k), k)
            row["equal"].append(True)
            del x, table
        del ref, warm
        d["cases"].append(row)
        if (i + 1) % 10 == 0:
            print("matrices", i + 1, flush=True)
            r.save(tmp, d)
    d["verified"] = ev.fingerprint(d)
    print(check.matrix_summary(check.imports(d, a, paired=a.paired), paths), flush=True)
    r.save(tmp, d)
    tmp.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("slot", choices=["imports", *map(str, range(len(check.ORDER)))])
    p.add_argument(
        "--paired",
        action="store_true",
        help="Compare pinned and CUDA scratch with identical page preparation",
    )
    check.args(p)
    p.set_defaults(git=True)
    a = p.parse_args()
    if a.paired and a.slot != "imports":
        p.error("--paired is for resident imports only")
    if a.slot == "imports":
        imports(a)
    else:
        a.slot = int(a.slot)
        model.run(a, spec=check, observe_import=watch)
