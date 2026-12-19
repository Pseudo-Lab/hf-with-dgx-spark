"""Compare six eager projection schedules on one verified W3 prompt stream."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoTokenizer

import dash_run as dash
import evidence as ev
import gpuwerk32_run as replay
import group_prefill_run as baseline
import prefill_join_check as check
import record as r
import retrieval_check
import search_check
import study


def prepare(worker, mode, spec=check):
    width, setting = spec.PROFILES[mode]
    torch.cuda.synchronize()
    start = r.clock()
    worker.set_prefill_group(width, projections=setting)
    torch.cuda.synchronize()
    return r.clock() - start


def trial(api, worker, mode, waves, prior, *, verify, spec=check):
    scope = getattr(spec, "scope", None)
    with scope(api, mode) if scope else nullcontext():
        return measure(api, worker, mode, waves, prior, verify=verify, spec=spec)


def measure(api, worker, mode, waves, prior, *, verify, spec):
    took = prepare(worker, mode, spec)
    with api.front.observe() if verify else nullcontext() as calls:
        samples = [baseline.measure(worker, w, True, verify) for w in waves]
    row = {"mode": mode, "waves": samples}
    if verify:
        row["setup_ns"] = took
        row["calls"] = {t: calls.count(t) for t in spec.CALLS}
        study.equal(row["calls"], spec.expected(mode), "Projection calls")
    spec.trial(row, mode, prior, verify)
    print(
        "proof" if verify else "timed",
        mode,
        sum(s["elapsed"] for s in samples),
        flush=True,
    )
    return row


@torch.inference_mode()
def run(a, source, spec=check, *, observe=None, capture=None):
    refs, prior, cuts = source
    path = a.private / "ring-mid.safetensors"
    ev.check(study.file_hash(path) == refs[3], "Unexpected W3 weights")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    work, meta = replay.render(tok, a.suite, cuda=True)
    ev.check(meta == prior["inputs"], "Changed prompt order")
    waves = [[x.input_ids for x in work[j : j + 32]] for j in range(0, 128, 32)]
    keys = sorted(spec.SOURCES)
    d = r.environment([retrieval_check.source(k) for k in keys])
    d["sources"] = {name: d["sources"][Path(name).name] for name in keys}
    d.update(
        parents=[prior["verified"], cuts["verified"]],
        source=refs[3],
        input_hash=ev.fingerprint(meta),
        limit=check.group.LIMIT,
        settings=prior["settings"],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    api, _, att, rms = dash.modules()
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    with api.decoder(model, att, rms=rms, **d["settings"]) as runner:
        with api.front.observe(graph_only=True) as names:
            worker = runner.batch(
                32, skip_idle=True, **check.group.queue.PANELS
            ).set_prefill_group(8)
        d["calls"] = [
            k
            for k in names
            if "panel_i8_" in k or k.startswith(("w3_", "mixer_", "w2_", "p4_"))
        ]
        study.equal(d["calls"], prior["calls"], "Different decode graph")
        d["proofs"] = [
            trial(api, worker, m, waves, prior, spec=spec, verify=True)
            for m in spec.PROFILES
        ]
        d["runs"] = [
            trial(api, worker, m, waves, prior, spec=spec, verify=False)
            for m in spec.ORDER
        ]
        if capture is not None:
            d["micro"] = capture(api, runner, worker, waves)
    if observe is not None:
        d.update(observe(api, att))
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    return d


def main(spec=check, *, observe=None, capture=None):
    p = argparse.ArgumentParser(description=spec.__doc__)
    spec.options(p)
    for name in ("root", "private", "suite", "folder"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.git = True
    r.setup()
    target = a.folder / "result.json"
    a.folder.mkdir(parents=True, exist_ok=True)
    ev.check(not target.exists(), "Choose a fresh output path")
    source = spec.inputs(a)
    data = run(a, source, spec, observe=observe, capture=capture)
    print({k: v["seconds"] for k, v in spec.audit(data, source, True).items()})
    r.save(target, data)


if __name__ == "__main__":
    main()
