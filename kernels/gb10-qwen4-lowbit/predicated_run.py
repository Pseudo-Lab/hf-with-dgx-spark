"""Compare the compiled half-warp stores without changing the attention grid."""

import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

import torch
from cuda.bindings import driver as cu
from transformers import AutoTokenizer

import dash_run as dash
import evidence as ev
import gpuwerk32_run as replay
import packed_queue_check as queue
import paired_panel_run as micro
import predicated_check as check
import record as r
import retrieval_check
import search_check
import study
import vocab32_check as wide32
import vocab32_run as model_run


def previous(binding, *, comparison=check, family="paired"):
    def unwrap(pair):
        status, value = pair
        ev.check(status == cu.CUresult.CUDA_SUCCESS, "Failed to load baseline PTX")
        return value

    # Only these two handles are changed. Both graphs use the same device
    # context, all other modules and pointers of the same initialized runner.
    context, functions, launch = binding
    src = check.ptx(comparison.PREVIOUS, comparison.BEFORE)
    mod = unwrap(cu.cuModuleLoadData(src + b"\0"))
    patched = dict(functions)
    ev.check(family in ("paired", "mixed"), "Unrecognized projection")
    keys = {f"panel_i8_{family}_{k}_32" for k in (2048, 4096)}
    for key in keys:
        patched[key] = unwrap(cu.cuModuleGetFunction(mod, key.encode("ascii")))
    ev.check(
        {k for k, h in functions.items() if int(patched[k]) != int(h)} == keys,
        "Invalid attention binding",
    )
    return mod, (context, patched, launch)


def exercise(api, runner, d, samples, prompts, gold):
    path = Path(api.front.__file__).with_name("device.ptx")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    ev.check(digest == check.AFTER, "Expected the predicated kernel build")
    module, old = previous(runner.front)
    workers = {}
    d["ptx"] = dict(zip(check.ORDER, (check.BEFORE, digest), strict=True))
    d["predecessor"] = check.PREVIOUS
    d["projections"] = micro.benchmark(api, runner, prompts, samples, previous=old)
    for tag, binding in zip(check.ORDER, (old, runner.front), strict=True):
        with patch.object(runner, "front", binding):
            workers[tag], row = model_run.capture(
                api, runner, wide32.settings("p8-wide")
            )
        row["ptx"] = d["ptx"][tag]
        d["arms"][tag] = row
        print("captured", tag, row["attention_grid"][:2], flush=True)
    for tag, worker in workers.items():
        with api.front.observe() as calls:
            traces, schedule = replay.proof(worker, prompts, d["limit"])
        model_run.clean(worker)
        proof = {
            "results": traces,
            "schedule": schedule,
            "heads": calls.count("shared_prompt_head"),
            "plans": calls.count("prompt_plan"),
        }
        wide32.proof(gold, proof)
        d["arms"][tag]["proof"] = proof
        print("proof", tag, sum(x["tokens"] for x in gold), flush=True)
    for tag in check.TRIALS:
        worker = workers[tag]
        run = replay.timed(worker, prompts, d["limit"], sync=True)
        model_run.clean(worker)
        wide32.timing(gold, run)
        d["runs"].append(dict(run, layout=tag))
        print("timed", tag, run["ns"], flush=True)

    # The driver releases the module on context teardown. Its kernels
    # must outlive every graph that holds a function handle.
    del workers, module


@torch.inference_mode()
def run(a, *, experiment=check, compare=exercise):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    dest = a.folder / "result.json"
    pending = dest.with_suffix(".pending")
    ev.check(not pending.exists() and not dest.exists(), "Choose a new directory")
    source = experiment.inputs(a)
    refs, long, samples = source
    path = a.private / (wide32.wide.PROFILE + ".safetensors")
    ev.check(study.file_hash(path) == refs[3], "Wrong W3 cache")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    work, meta = replay.render(tok, a.suite, cuda=True)
    study.equal(meta, long["inputs"], "Different inputs")
    prompts = [x.input_ids for x in work[: wide32.N]]
    d = r.environment([retrieval_check.source(n) for n in sorted(experiment.SOURCES)])
    settings = wide32.preset.ab.local.settings(wide32.wide.PROFILE)
    d.update(
        settings=settings,
        width=32,
        group=queue.GROUP,
        panels=queue.PANELS,
        limit=512,
        status=[long["verified"], samples["verified"]],
        cache=refs[3],
        arms={},
        runs=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    api, _, att, rms = dash.modules()
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    with api.decoder(model, att, rms=rms, **settings) as runner:
        ev.check(
            runner.predictor is None and runner.head is None, "Unexpected sampling path"
        )
        stamp = r.runner_stamp(runner, tok)
        study.equal(stamp, refs[1]["traces"], "Serial replay changed")
        d["traces"] = ev.fingerprint(stamp)
        compare(api, runner, d, samples, prompts, long["runs"][0]["serial"][: wide32.N])
        d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(experiment.audit(d, source, True), flush=True)
    pending.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for k in ("root", "private", "suite", "folder"):
        p.add_argument(k, type=Path)
    p.set_defaults(git=True)
    run(p.parse_args())
