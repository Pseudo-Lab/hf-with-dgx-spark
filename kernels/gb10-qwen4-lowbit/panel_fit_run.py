"""Compare signed W2/W3 Qwen4 panels across both search and scale engines."""

import argparse
import gc
from contextlib import contextmanager
from functools import partial
from pathlib import Path

import torch

import dash_run
import evidence as ev
import expert_cache_check as cache
import panel_fit_check as audit
import record as r
import retrieval_check
import search_check
import study
import survivor_run as prior


@contextmanager
def arm(api, tag):
    with (
        api.rust_viterbi(tag in ("C", "D")) as v,
        api.rust_panel_fit(tag in ("B", "D")) as p,
    ):
        calls = {}
        yield calls
        calls.update(v)
        calls.update(p)


@torch.inference_mode()
def run(a):
    folder = a.folder
    folder.mkdir(exist_ok=True, parents=True)
    dst, full = folder / "result.json", folder / "full.json"
    ev.check(not dst.exists(), "Use a fresh output directory")
    r.setup()
    base = audit.base
    control = ev.read(a.inputs / "survivor" / "result.json")
    base.compare(control, a.inputs, True)
    refs = cache.model.references(a.inputs, True)
    target = cache.target(refs, a.inputs / "expert-widths", base.PROFILE, True)
    ref = ev.read(a.inputs / "expert-cache" / base.PROFILE / "direct.json")
    packages = dash_run.modules()
    api = packages[0]
    d = r.environment([retrieval_check.source(k) for k in sorted(audit.SOURCES)])
    d.update(
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        profile=base.PROFILE,
        mask=ref["mask"],
        control=ref["verified"],
        previous=control["verified"],
        threads=api.survivor.THREADS,
        order=audit.ORDER,
    )
    if full.exists():
        loaded = ev.read(full)
        ev.check(
            loaded.pop("verified") == ev.fingerprint(loaded)
            and all(loaded[k] == v for k, v in d.items()),
            "Different partial experiment",
        )
        d = loaded
    else:
        with api.rust_panel_fit() as calls:
            prior.complete(a, packages, refs, target, ref, d, panel_calls=calls)
        d["panel_calls"] = dict(calls)
        print("panel launches", d["panel_calls"], flush=True)
        r.save(full, {**d, "verified": ev.fingerprint(d)})
    audit.model_launches(d, stages=True)
    gc.collect()
    torch.cuda.empty_cache()
    trial = partial(prior.experiment, context=arm, warm=audit.ARMS, order=audit.ORDER)
    d["samples"] = prior.samples(api, a.root, protocol=audit, trial=trial)
    d["verified"] = ev.fingerprint(d)
    pending = dst.with_suffix(".pending")
    r.save(pending, d)
    audit.compare(d, a.inputs, True)
    pending.rename(dst)
    print("verified", d["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "inputs", "folder"):
        p.add_argument(k, type=Path)
    run(p.parse_args())
