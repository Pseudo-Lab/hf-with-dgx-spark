"""Measure fresh-process Qwen4 loading separately from exactness checks."""

import argparse
import importlib
import resource
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run as dash
import delta_scan_run as scan
import evidence as ev
import expert_rows_run as core
import lossless_import_bits as representation
import lossless_import_check as check
import record as r
import retrieval_check
import search_check
import study


def counters():
    ru = resource.getrusage(resource.RUSAGE_SELF)

    def read(path):
        return dict(line.split(":", 1) for line in Path(path).read_text().splitlines())

    status = read("/proc/self/status")
    return {
        "major": ru.ru_majflt,
        "minor": ru.ru_minflt,
        "read_bytes": int(read("/proc/self/io")["read_bytes"]),
        "swap_kib": int(status["VmSwap"].split()[0]),
        "rss_kib": int(status["VmRSS"].split()[0]),
    }


def same(a, b, name):
    ev.check(
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(representation.bits(a), representation.bits(b)),
        name,
    )


def verified(api, root, options):
    """Side-by-side in bounded pieces. No instrumented run enters the timings."""
    loader = importlib.import_module(api.__name__ + ".loader")
    pack = importlib.import_module(api.__name__ + ".pack_lossless")
    cls = api.lossless.Verbatim
    readers = loader._Shards(root), loader._Shards(root)
    read, write, fill = loader._Shards.tensor, pack.write, cls.fill
    counts = Counter()
    signature = {}
    segments, tables = [], []
    parts = []
    total, words, sizes = 0, 0, Counter()

    def triple(reader, name, shape, dtype, **kw):
        nonlocal total
        w = read(reader, name, shape, dtype, **kw)
        ev.check(
            kw["backend"] == "pread" and w.is_cuda and name not in signature,
            "Missing direct read",
        )
        for i, old in enumerate(readers):
            if i == 0:
                value = read(old, name, shape, dtype).clone().to(w.device)
            else:
                value = read(old, name, shape, dtype, device=w.device, backend="mmap")
            same(w, value, name)
            del value
        tag = {torch.bfloat16: "BF16", torch.int64: "I64"}[w.dtype]
        signature[name] = [tag, list(w.shape)]
        total += w.nbytes
        counts[tag] += 1
        return w

    def compare(x, low, high, tags, prior, functions):
        nonlocal words
        raw = write(x, low, high, tags, prior, functions)
        # Use the existing eager packer, including its original transfer size.
        ref = fill(cls((1, 1, x.numel()), x.device), [x])
        same(ref.low, low, "low")
        same(ref.high, high, "high")
        same(torch.where(ref.tags < 0, ref.tags - prior, ref.tags), tags, "tags")
        same(ref.literals, raw.flatten(), "literals")
        same(ref.reference().flatten(), x, "reconstruction")
        words += x.numel()
        segments.append([x.numel(), prior, len(raw)])
        for name in check.FIELDS:
            sizes[name] += getattr(ref, name).nbytes
        parts.append(raw)
        if len(segments) % 100 == 0:
            print("checked", len(segments), words, flush=True)
        return raw

    def table(w, blocks, *, rust_pack=False):
        ev.check(not parts and rust_pack, "Missing Rust encoder")
        result = fill(w, blocks, rust_pack=True)
        n = 0
        for t in parts:
            same(t.flatten(), w.literals[n : n + t.numel()], "final literals")
            n += t.numel()
        ev.check(n == w.literals.numel(), "Unexpected literals")
        tables.append([w.low.numel(), len(parts)])
        parts.clear()
        return result

    def qualification(fn):
        def synthetic(*args, **kwargs):
            # Device checks encode fresh random tensors with the eager routine.
            # Keep their original behavior outside the checkpoint counters.
            with patch.object(cls, "fill", fill):
                return fn(*args, **kwargs)

        return synthetic

    with (
        patch.object(loader, "qualify", qualification(loader.qualify)),
        patch.object(
            loader.linear, "qualify_dense", qualification(loader.linear.qualify_dense)
        ),
        patch.object(loader._Shards, "tensor", triple),
        patch.object(pack, "write", compare),
        patch.object(cls, "fill", table),
    ):
        model = api.load_lossless(root, **options)
    ev.check(not any(reader.remaining for reader in readers), "Unread tensor")
    data = {
        "signature": ev.fingerprint(signature),
        "reads": dict(counts),
        "readers": ["clone", "mmap", "pread"],
        "input_bytes": total,
        "segments": segments,
        "tables": tables,
        "reconstructed": words,
        "bytes": dict(sizes),
    }
    print(
        "coverage",
        data["reads"],
        total,
        len(tables),
        len(segments),
        words,
        sizes,
        flush=True,
    )
    check.coverage(data)
    return model, data


def micro(api, root):
    loader = importlib.import_module(api.__name__ + ".loader")
    reader = loader._Shards(root)
    results = {}
    for name, n in check.MICRO.items():
        shape = {
            2**24: (8192, 2048),
            160003584: (1250028, 128),
            2**29: (256, 1024, 2048),
        }[n]
        data = reader.tensor(name, shape, torch.bfloat16).clone().cuda().view(1, 1, -1)
        d = {
            "source": representation.checksum(data),
            "n": data.numel(),
            "order": check.scan.ORDER,
            "ns": [],
        }
        for k in "AB":
            w = api.lossless.encode(data, rust_pack=k == "B")
            d[k] = {
                field: representation.checksum(getattr(w, field))
                for field in check.FIELDS
            }
            same(data, w.reference(), name)
            del w
        for k in d["order"]:
            start = r.clock()
            w = api.lossless.encode(data, rust_pack=k == "B")
            d["ns"].append(r.clock() - start)
            del w
        results[name] = d
        print(
            name, check.scan.pairs(d["ns"], check.scan.ORDER, 1e6)["ratio"], flush=True
        )
        del data
        torch.cuda.empty_cache()
    check.micro(results)
    return results


def prepare(api, model):
    api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)


def inventory(api, model):
    tables = [w for w in model.modules() if isinstance(w, api.lossless.Verbatim)]
    return len(tables), {
        k: sum(getattr(w, k).nbytes for w in tables) for k in check.FIELDS
    }


@torch.inference_mode()
def run(a):
    r.setup()
    path = a.folder / (a.slot + ".json")
    pending = path.with_suffix(".pending")
    ev.check(not path.exists() and not pending.exists(), "Choose a fresh output")
    refs = check.control(a)
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    d.update(
        slot=a.slot,
        options=check.options(a.slot),
        native=ev.fingerprint(refs[1]),
        settings=check.scan.rows.settings(check.PROFILE),
        corpus=accuracy.WIKI_SHA,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        cases={},
        verification=None,
        timing=None,
        micro=None,
    )
    api, _, att, rms = dash.modules()
    if a.slot == "verify":
        d["micro"] = micro(api, a.root)
        model, d["verification"] = verified(api, a.root, d["options"])
        d["tables"], d["bytes"] = inventory(api, model)
        torch.cuda.empty_cache()
        prepare(api, model)
    else:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t = {"before": counters()}
        start = r.clock()
        model = api.load_lossless(a.root, **d["options"])
        t["load_ns"] = r.clock() - start
        t["peak_load"] = torch.cuda.max_memory_allocated()
        t["loaded"] = counters()
        # Report this sum of two timed intervals without inventory or /proc I/O.
        d["tables"], d["bytes"] = inventory(api, model)
        start = r.clock()
        prepare(api, model)
        t["prepare_ns"] = r.clock() - start
        t["peak_both"] = torch.cuda.max_memory_allocated()
        t["prepared"] = counters()
        d["timing"] = t
        print("load / prepare", a.slot, t["load_ns"], t["prepare_ns"], flush=True)
    r.save(pending, d)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    stream = accuracy.corpus(tok)
    with api.decoder(model, att, rms=rms, **d["settings"]) as runner:
        for key in check.KEYS:
            x = scan.source(stream, key)
            with att.rust_scan() as calls:
                row = core.generate(runner, x, None, key)
            d["cases"][key] = {
                "input": check.scan.INPUTS[key],
                "proof": row["proof"],
                "calls": dict(calls),
            }
            print(key, calls, flush=True)
            torch.cuda.empty_cache()
    d["verified"] = ev.fingerprint(d)
    check.audit(d, a.slot, refs, True)
    r.save(pending, d)
    pending.rename(path)
    print("verified", a.slot, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("slot", choices=["verify", *map(str, range(len(check.ORDER)))])
    check.args(p)
    p.set_defaults(git=True)
    run(p.parse_args())
