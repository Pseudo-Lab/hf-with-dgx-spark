"""Check one independent CLI process. Save only digests and timings in the report."""

import argparse
import io
import json
import stat
import sys
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import accuracy
import evidence as ev
import generate
import record as r
import retrieval_check
import search_check
import signed_cache_check as check
import study
import subject_run as questions
import torch
import wiki_trace
from safetensors import safe_open


def stamps(table):
    n = table.num_embeddings // 128
    ev.check(n == 1250028, "Changed gram shard layout")
    return [
        {
            name: accuracy.checksum(
                t[i * n : (i + 1) * n] if t.size(0) == 128 * n else t
            )
            for name, t in table.state_dict().items()
        }
        for i in range(128)
    ]


def tensors(model, a, d, source):
    """Do not open the comparison file until CLI model preparation has finished."""
    base = a.private / "channel4.safetensors"
    d["reference_file"] = study.file_hash(base)
    ev.check(d["reference_file"] == source["source"], "Wrong control")
    state = model.state_dict()
    buf = torch.zeros(16 << 20, dtype=torch.uint8, device="cpu")
    manifest = {
        name: [str(x.dtype), list(x.shape), wiki_trace.digest(x, buf)]
        for name, x in state.items()
    }
    d.update(
        tensors=len(manifest),
        bytes=sum(x.nbytes for x in state.values()),
        state=ev.fingerprint(manifest),
    )
    names = check.experts(source, a.profile)
    d["experts"] = {name: manifest[name + ".low"][-1] for name in names}
    study.equal(d["experts"], names, "Expert bytes differ")
    d["book"] = check.frozen(a.inputs, a.profile)
    ev.check(
        all(
            manifest[name + ".table"] == ["torch.int32", [512], d["book"]]
            for name in names
        ),
        "Table words differ",
    )
    d["grams"] = None
    packet = a.profile == "walsh84"
    if packet:
        table = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
        d["grams"] = stamps(table)
        study.equal(
            d["grams"], [s["packed"] for s in source["shards"]], "Gram bytes differ"
        )

    def shared(name):
        return ".mlp.experts." not in name and not (
            packet and name.startswith(check.GRAMS)
        )

    common = {k: v for k, v in manifest.items() if shared(k)}
    with safe_open(base, framework="pt", device="cpu") as f:
        ev.check(
            common.keys() == set(filter(shared, f.keys())),
            "Different unchanged tensors",
        )
        for name, expected in common.items():
            y = f.get_tensor(name)
            actual = [str(y.dtype), list(y.shape), wiki_trace.digest(y, buf)]
            study.equal(actual, expected, "Unchanged tensor differs " + name)
    d.update(common=len(common), other=ev.fingerprint(common))


def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    out = a.folder / f"{a.profile}-{a.phase}.json"
    pending = out.with_suffix(".pending")
    ev.check(not out.exists() and not pending.exists(), "Use fresh results")
    source, baseline = check.anchor(a.inputs, a.profile, True)
    fresh = a.phase == "convert"
    ev.check(
        a.cache.is_file() != fresh,
        "Choose a new file for conversion or the same file for reload",
    )
    plan = ev.read(check.sample.PLAN)
    _, work = questions.inputs(a.root, plan)
    tasks = [work[i] for i in check.SELECT]
    prompts = [",".join(map(str, x.input_ids[0].tolist())) for x, _ in tasks]
    d = r.named_environment(
        {name: retrieval_check.source(name) for name in sorted(check.SOURCES)}
    )
    d.update(
        profile=a.profile,
        phase=a.phase,
        options=check.command(),
        save_ns=0,
        selection=check.sample.DIGEST,
        original=baseline["verified"],
        anchor=source["verified"],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    args = ["--profile", a.profile, "--save-cache"] if fresh else ["--cached"]
    argv = ["generate.py", str(a.root), *prompts, *d["options"], *args, str(a.cache)]
    log = io.StringIO()
    api = generate.package("gb10-qwen4-lowbit")
    prepare, save = generate.prepare, api.save_cache

    def saving(model, path):
        begin = r.clock()
        save(model, path)
        d["save_ns"] = r.clock() - begin

    def capture(package, args):
        nonlocal target
        ev.check(package is api, "Expected a single installed low-bit package")
        begin = r.clock()
        target = prepare(package, args)
        d["prepare_ns"] = r.clock() - begin
        ev.check(target._gb10_signed == a.profile, "Different profile")
        tensors(target, a, d, source)
        return target

    def inspect(worker, tok, inputs):
        ev.check(
            worker.head is None and len(inputs) == len(tasks),
            "Expected full vocabulary",
        )
        records = []
        for ids, (x, gold) in zip(inputs, tasks, strict=True):
            ev.check(torch.equal(ids, x.input_ids), "Wrong command inputs")
            row = questions.proof(tok, target, worker, x, gold, native=False)
            records.append(ev.fingerprint(row))
        d["proof"] = records

    def loader(name):
        return api if name == "gb10-qwen4-lowbit" else generate.package(name)

    target = None
    torch.cuda.reset_peak_memory_stats()
    with (
        patch.object(generate, "prepare", capture),
        patch.object(api, "save_cache", saving),
        patch.object(sys, "argv", argv),
        api.front.observe(graph_only=True) as hits,
        redirect_stdout(log),
    ):
        generate.main(loader=loader, after_requests=inspect)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["decode"] = dict(
        Counter(k for k in hits if k.startswith(("sign128_", "radix84_")))
    )
    d["rows"] = []
    for line, idx in zip(log.getvalue().splitlines(), check.SELECT, strict=True):
        row = json.loads(line)
        tokens = row["generated_ids"]
        ev.check(
            row["profile"] == a.profile
            and row["engine"] == "stream"
            and row["rust_gate_kv"]
            and row["prompt_ids"]
            and row["proposal_depth"] == 7
            and row["adaptive"]
            and row["generated_ids"]
            and len(tokens) <= check.sample.LIMIT
            and row["prompt_tokens"] == plan["items"][idx][2],
            "Wrong CLI result",
        )
        d["rows"].append(
            [plan["items"][idx][3], accuracy.digest(tokens), len(tokens), row["eos"]]
        )
    stat_result = a.cache.stat()
    d.update(
        mode=stat.S_IMODE(stat_result.st_mode),
        file_bytes=stat_result.st_size,
        file=study.file_hash(a.cache),
    )
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    n = check.audit(
        ev.read(pending), a.inputs, source, baseline, a.profile, a.phase, True
    )
    pending.rename(out)
    print(a.profile, a.phase, n, d["bytes"], d["prepare_ns"], d["save_ns"], d["peak"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "private", "inputs", "folder", "cache"):
        p.add_argument(arg, type=Path)
    p.add_argument("--profile", choices=check.ARM, required=True)
    p.add_argument("--phase", choices=check.PHASES, required=True)
    run(p.parse_args())
