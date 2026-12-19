"""Pack a predeclared W3/P4 mixture and evaluate the complete Qwen4 decoder."""

import argparse
from pathlib import Path

import torch

import blend_run
import evidence as ev
import record as r
import retrieval_check
import search_check
import spectral_eval_check as spectral
import study


@torch.inference_mode()
def run(a, check=spectral, *, assembler=None):
    r.setup()
    refs, weights, _, aliases = check.control(a)
    key = a.profile
    ev.check(aliases[key] == key, "Identical selection is evaluated only once")
    a.folder = a.folder / key
    dst = a.folder / (a.mode + ".json")
    pending = dst.with_suffix(".pending")
    a.path = a.private / (key + ".safetensors")
    ev.check(not dst.exists() and not pending.exists(), "Use a fresh evaluation")
    d = r.environment([retrieval_check.source(name) for name in sorted(check.SOURCES)])
    d.update(
        profile=key,
        weights=weights["verified"],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    api, rust, att, rms = [
        blend_run.kernels.get_local_kernel(p / "build") for p in search_check.BUILDS
    ]
    opts = {"git": True, "sources": check.SOURCES}
    if a.mode == "target":
        assemble = assembler(a, refs) if assembler else None
        d.update(
            blend_run.convert(
                api, a.root, a.path, weights["plans"][key], assemble=assemble
            )
        )
    else:
        t = ev.read(a.folder / "target.json")
        check.blend.target(t, refs, weights, key, **opts)
        d["target"] = t["verified"]
        d.update(
            blend_run.evaluate(
                a, api, rust, att, rms, weights, t, refs, sources=check.SOURCES
            )
        )
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    if a.mode == "target":
        check.blend.target(d, refs, weights, key, **opts)
    elif a.mode == "classic":
        check.blend.classic(d, refs, weights, t, key, **opts)
    else:
        c = ev.read(a.folder / "classic.json")
        check.blend.answers(d, refs, weights, t, c, key, **opts)
    pending.rename(dst)
    print("verified", key, a.mode, d["verified"], flush=True)


def parse(check=spectral, description=__doc__):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("root", type=Path)
    p.add_argument("private", type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    p.add_argument("mode", choices=("target", "classic", "answers"))
    check.args(p)
    p.set_defaults(git=True)
    return p.parse_args()


if __name__ == "__main__":
    run(parse())
