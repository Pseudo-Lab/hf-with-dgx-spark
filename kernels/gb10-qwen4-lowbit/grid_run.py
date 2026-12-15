"""Measure 17 hash-pinned public prompts without executing tools or generated code."""

import argparse
import gc
import subprocess
from contextlib import nullcontext
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import evidence as ev
import grid_check as check
import grid_fixture
import input_grid
import public_local
import public_original
import public_suite
import record as r
import study
import summarize


def one(runner, tok, entry, depth, cap, repeat):
    _, prompt, spec = entry
    source = torch.tensor([prompt], dtype=torch.long, device="cuda")
    timer = r.b.TokenTimer()
    start = r.clock()
    output, _ = runner.generate(source, spec["max_tokens"], streamer=timer)
    end = r.clock()
    n = len(output)
    ev.tokens(output, n)
    ev.check(n >= 2 and len(timer.times) == n + 1, "Missing streamed tokens")
    ev.check(not set(output[:-1]).intersection(accuracy.EOS), "Generated beyond stop")
    timing = {
        "name": spec["name"],
        "capacity": cap,
        "repeat": repeat,
        "output_tokens": n,
        "output_sha256": public_suite.ids_sha(output),
        "stop": "stop" if output[-1] in accuracy.EOS else "length",
        "first_ns": timer.times[1] - start,
        "decode_ns": timer.times[-1] - timer.times[1],
        "total_ns": end - start,
        **accelerated.coverage(runner, depth, n),
    }
    if spec["category"] == "SATURATION":
        timing["fixture"] = grid_fixture.fixture(
            tok.decode(output, skip_special_tokens=True)
        )
    return timing, output


def setup(method, a):
    native = method == "reference"
    profile = "reference" if native else (a.lowbit or "lossless-plus")
    base = ev.read(a.records / "reference.json")
    previous = ev.read(a.records / (profile + ".json"))
    ev.validate(previous, base)
    files = [summarize.SOURCES.get(f, ev.HERE) / f for f in sorted(check.SOURCES)]
    data = r.environment(files)
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ev.ROOT, text=True
    ).strip()
    for f in files:
        ev.check(
            data["sources"][f.name] == summarize.historical(revision, f),
            "Commit measurement code first",
        )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    jobs = list(input_grid.grid(tok, a.inputs))
    data.update(
        method=method,
        profile=profile,
        measured_at=revision,
        thinking=False,
        prompts=input_grid.audit([row for _, _, row in jobs]),
        input_sha256=input_grid.EXPECTED,
        traces_sha256=ev.fingerprint(previous["traces"]),
        draft=None,
    )
    if native:
        reference = None
    else:
        reference = ev.read(a.out / "reference.json")
        check.inspect_grid(reference, reference, base, git=True)
        study.equal(data["sources"], reference["sources"], "benchmark code")
        data["reference_sha256"] = reference["verified"]
    baseline = None
    if a.lowbit and method != "plain":
        baseline = ev.read(a.out / a.lowbit / "plain.json")
        check.inspect_grid(baseline, reference, previous, git=True, plain=baseline)
        data["plain_sha256"] = baseline["verified"]
    return data, tok, jobs, reference, previous, baseline


def contexts(a, native, info, tok, previous):
    if native:
        stock = r.b.load_model(a.root)
        study.equal(r.native_stamp(stock, tok), previous["traces"], "original traces")
        return lambda cap: nullcontext(public_original.Original(stock))

    api = kernels.get_local_kernel(ev.HERE / "build")
    rms = kernels.get_local_kernel(summarize.RMS / "build")
    att = study.experiment.kernel()
    info["build"] = {
        p.name: study.experiment.check_build(p)
        for p in (ev.HERE, summarize.ATTN, summarize.RMS)
    }
    if info["profile"] == "lossless-plus":
        model = api.load_lossless(a.root, dense="extended")
    else:
        # peer_run also exercises an independently checked low-bit target.
        model = api.load_cache(a.root, a.private / (info["profile"] + ".safetensors"))
        study.equal(
            sum(t.nbytes for t in model.state_dict().values()),
            previous["model_bytes"],
            "target weight size",
        )
    api.prepare_(model)
    draft = None
    if check.greedy.rust(a.method):
        path = check.greedy.RUST
        info["binary_build"] = study.experiment.check_build(path)
        draft = api.load_mtp(
            a.root,
            depth=5,
            adaptive=True,
            binary=kernels.get_local_kernel(path / "build"),
        )
        info["binary"] = {"bytes": draft.nbytes}
    if a.method.endswith("mtp2"):
        draft = api.load_mtp(a.root, depth=2)
    if a.method.endswith("dfauto"):
        draft = api.load_dflash(a.root, a.dflash_root, depth=7, adaptive=True)
        info["draft"] = api.parallel.DIGEST
    return lambda cap: api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        accelerated=True,
        draft=draft,
        capacity=cap,
        screen_head=a.method.startswith(("screen-", "resident-")),
        retain_prefill=a.method.startswith("resident-"),
    )


def record_binary(info, runner):
    if not check.greedy.rust(info["method"]):
        return
    binary = {
        "bytes": info["binary"]["bytes"],
        "index": runner.head.index.nbytes if runner.head is not None else 0,
        "retained": runner.prefill_bytes,
    }
    if "retained" in info["binary"]:
        study.equal(info["binary"], binary, "Binary setup across capacities")
    info["binary"] = binary
    check.deployment(info)


@torch.inference_mode()
def measure(a):
    r.setup()
    label = a.lowbit or ""
    private = a.private / "grid" / label / (a.method + ".json")
    dest = a.out / label / (a.method + ".json")
    ev.check(not private.exists() and not dest.exists(), "Use fresh output paths")
    native = a.method == "reference"
    depth = check.METHODS[a.method]
    data, tok, jobs, original, previous, baseline = setup(a.method, a)
    expected = baseline if a.lowbit else original
    ctx = contexts(a, native, data, tok, previous)
    torch.cuda.reset_peak_memory_stats()
    count = 1 if native else 3
    data["runs"] = [[] for _ in range(count)]
    answers = [[] for _ in range(count)]
    for cap, entries in ((4096, jobs[:16]), (16384, jobs[16:])):
        with ctx(cap) as runner:
            record_binary(data, runner)
            if not native:
                study.equal(
                    r.runner_stamp(runner, tok), previous["traces"], "short traces"
                )
            for i in (1, 2):
                public_local.measure(
                    runner, tok, f"[request krew-w{i}]\nCount from one to fifty.", 128
                )
            for trial in range(count):
                for job in entries:
                    item, output = one(runner, tok, job, depth, cap, trial)
                    if expected is not None:
                        ref = expected["runs"][0][len(answers[trial])]
                        for key in check.MATCHES:
                            study.equal(
                                item.get(key), ref.get(key), item["name"] + " " + key
                            )
                    data["runs"][trial].append(item)
                    answers[trial].append(output)
                    print(
                        a.method,
                        trial,
                        item["name"],
                        item["output_tokens"],
                        item["stop"],
                        round((len(output) - 1) * 1e9 / item["decode_ns"], 3),
                        flush=True,
                    )
        del runner
        gc.collect()
        torch.cuda.empty_cache()
    data["peak_bytes"] = torch.cuda.max_memory_allocated()
    data["verified"] = ev.fingerprint(data)
    check.inspect_grid(
        data,
        original or data,
        previous,
        git=True,
        plain=(baseline or data) if a.lowbit else None,
    )
    r.save(private, answers)
    check.regrade(data, private.parent, tok)
    r.save(dest, data)
    print("verified", a.method, data["verified"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("method", choices=check.METHODS)
    for arg in ("records", "private", "inputs", "out"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--dflash-root", type=Path)
    parser.add_argument("--lowbit", choices=check.LOWBIT)
    options = parser.parse_args()
    if options.lowbit and options.method not in check.LOW_METHODS:
        parser.error("Choose a low-bit method from " + ", ".join(check.LOW_METHODS))
    if options.method.endswith("dfauto") and not options.dflash_root:
        parser.error("Specify the pinned --dflash-root for adaptive verification")
    measure(options)
