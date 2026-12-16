"""Compare three lossless prefill implementations inside one Qwen4 target."""

import argparse
import copy
import importlib
from pathlib import Path
from unittest.mock import patch

import kernels
import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import boundary
import evidence as ev
import expert_run
import greedy_run
import long_context
import prefill_latency_check as check
import record as r
import retrieval_check
import study


def prompts(root):
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    short = r.inputs(tok)
    ids = accuracy.corpus(tok)
    ev.check(len(ids) == 297193, "Wrong WikiText-2 stream")
    stream = torch.tensor(ids, device="cuda", dtype=torch.long)
    for name, offset, n, count in check.CASES:
        x = short[name] if offset is None else long_context.data_for(stream, offset, n)
        ev.check(x.input_ids.size() == (1, n), "Wrong prompt")
        yield name, x, count


@torch.inference_mode()
def original(a, data, model):
    for name, x, n in prompts(a.root):
        ids, raw, scores, cache = r.native(model, x, n, fixed=True, inspect=True)
        length = x.input_ids.size(1) + n - 1
        state = r.cache_stamp(r.cached(cache), length)
        trace = boundary.stats(ids, raw, scores, x.input_ids, state)
        data["rows"].append(
            {
                "name": name,
                "trace": trace,
                "inputs": accuracy.digest(x.input_ids[0].tolist()),
                "prefix": accuracy.digest(ids[: check.TOKENS]),
            }
        )
        print("original", name, n, flush=True)
        del cache, raw, scores


@torch.no_grad()
def dispatch(weights, current, previous):
    # Decode keeps the very same model objects and captured graph. Only
    # the work on the prompt sees this table. The sign/mantissa arrays
    # are equal and shared after independent pack-and-restore checks.
    device = weights[0].low.device
    single = current.qualify(device, paired=False)
    old = previous.qualify(device, paired=True)
    calls = {key: {} for key in check.METHODS}
    extra = 0
    for w in weights:
        one = current.Exponents(w.restore(), single)
        ev.check(
            w.paired and not one.paired and torch.equal(w.low, one.low),
            "Different sign or mantissa",
        )
        one.low = w.low
        extra += one.nbytes - one.low.nbytes
        # No writes to parameters or buffers of the installed model.
        other = copy.copy(w)
        other.binding = old
        calls["single"][w] = one.grouped
        calls["earlier"][w] = previous.Exponents.grouped.__get__(other)
        calls["tuned"][w] = w.grouped
    return calls, extra


def sample(runner, x, count, control, index, cls, calls):
    jobs = []

    def route(w, src, plan):
        jobs.append((w.suffix, plan[2]))
        return calls[w](src, plan)

    with patch.object(cls, "grouped", route):
        if index is None:
            trace = boundary.candidate(runner, x, count)
            study.equal(trace, control["trace"], "Full scores, tokens, and state")
            original_jobs = list(jobs)
            jobs.clear()
            ids, logits = runner.generate(x.input_ids, count, fixed=True)
            state = greedy_run.cache_after(runner, x.input_ids.size(1) + count - 1)
            ev.check(
                not logits
                and jobs == original_jobs
                and accuracy.digest(ids) == trace["output_sha256"]
                and state == trace["state"],
                "Screened output, route, or state mismatch",
            )
            out = {
                "trace": ev.fingerprint(trace),
                "screened": ev.fingerprint([accuracy.digest(ids), state]),
            }
        else:
            ids, obs = r.stream_runner(runner, x, check.TOKENS)
            out = dict(obs, output_tokens=len(ids), output_sha256=accuracy.digest(ids))
            check.long_check.sample(out, check.TOKENS, control["prefix"])
    ev.check(
        len(jobs) == 80 and [s for s, _ in jobs] == ["up", "down"] * 40,
        "Missing grouped prefill",
    )
    sizes = [list(row) for _, row in jobs]
    ev.check(sizes[::2] == sizes[1::2], "Different schedules within a layer")
    return out, sizes[::2]


def compare(a, data, reference, control):
    api, att, rms = [kernels.get_local_kernel(p / "build") for p in check.PACKAGES]
    previous = kernels.get_local_kernel(a.previous / "build")
    ev.check(api is not previous, "Expected independent packages")
    data["previous"] = study.experiment.check_build(a.previous)
    check.tiles.builds(data)
    model = api.load_lossless(a.root, dense="extended")
    api.prepare_(model, rust_paired_experts=True, rust_attn_proj=True)
    cls = importlib.import_module(api.__name__ + ".exponent")
    old = importlib.import_module(previous.__name__ + ".exponent")
    weights = [
        w
        for layer in model.model.language_model.layers
        for w in (layer.mlp.experts.up, layer.mlp.experts.down)
    ]
    data["pairs"] = expert_run.paired_counts(model, True)
    data["experts"] = sum(w.nbytes for w in weights)
    calls, data["extra"] = dispatch(weights, cls, old)
    accelerated.release()
    print("prepared three paths", data["experts"], data["extra"], flush=True)
    with (
        torch.inference_mode(),
        api.decoder(
            model,
            att,
            rms=rms,
            accelerated=True,
            router=True,
            rust_gate_kv=True,
            screen_head=True,
            screen_bits=4,
            retain_prefill=True,
            capacity=check.CAPACITY,
        ) as runner,
    ):
        for i, ((name, x, n), ref) in enumerate(
            zip(prompts(a.root), reference["rows"], strict=True)
        ):
            ev.check(
                name == ref["name"]
                and accuracy.digest(x.input_ids[0].tolist()) == ref["inputs"],
                "Wrong prompt",
            )
            row = {"name": name, "proof": [], "timed": []}
            for key in check.METHODS:
                proof, jobs = sample(runner, x, n, ref, None, cls.Exponents, calls[key])
                if "jobs" in row:
                    study.equal(jobs, row["jobs"], "Route changed")
                row["jobs"] = jobs
                row["proof"].append(dict(method=key, **proof))
            row["before"] = r.hardware()
            for j, key in enumerate(check.order(i)):
                obs, jobs = sample(runner, x, n, ref, j, cls.Exponents, calls[key])
                study.equal(jobs, row["jobs"], "Different timed route")
                row["timed"].append(dict(method=key, **obs))
                print(name, j, key, round(obs["ttft_ms"], 3), flush=True)
            row["after"] = r.hardware()
            data["rows"].append(row)
    del runner, calls, weights
    accelerated.release()
    data["weights"] = expert_run.verify(api, model, a, control)


def run(a):
    path = a.folder / (a.phase + ".json")
    ev.check(not path.exists(), "Choose a new output directory")
    r.setup()
    base = ev.read(a.records / "reference.json")
    control = ev.read(a.records / "lossless-plus.json")
    ev.validate(control, base)
    data = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    data.update(
        phase=a.phase,
        build={p.name: study.experiment.check_build(p) for p in check.PACKAGES},
        rows=[],
    )
    if a.phase == "reference":
        original(a, data, r.b.load_model(a.root))
        data["verified"] = ev.fingerprint(data)
        check.audit_reference(data, base, True)
    else:
        ref = ev.read(a.folder / "reference.json")
        check.audit_reference(ref, base, True)
        data["reference"] = ref["verified"]
        compare(a, data, ref, control)
        data["verified"] = ev.fingerprint(data)
        print(check.report(data, ref, base, control, True))
    r.save(path, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("reference", "model"))
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument(
        "--previous",
        type=Path,
        required=True,
        help="Built lowbit directory at " + check.tiles.PREVIOUS,
    )
    p.add_argument("--private", type=Path, required=True)
    p.add_argument("--records", type=Path, default=ev.OUT)
    run(p.parse_args())
