"""Schedule one fresh model process in the fixed, mirrored serial MTP comparison."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoTokenizer

import compact_mtp_run as harness
import dash_run as dash
import evidence as ev
import expert_serial_check as check
import holdout
import record as r
import retrieval_check
import search_check
import study


@torch.inference_mode()
def main(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    i = a.slot
    profile = check.ORDER[i]
    dest = a.folder / f"{i}.json"
    pending = dest.with_suffix(".pending")
    ev.check(not dest.exists() and not pending.exists(), "Use a fresh path")
    refs = check.references(a.inputs, profile, True)
    _, ctrl, answers, sha = refs
    scored = {}
    first = i < len(check.PROFILES)
    if not first:
        j = len(check.ORDER) - i - 1
        prior = ev.read(a.folder / f"{j}.json")
        check.verify(prior, j, refs, True)
        scored["subset"] = prior["proof"]
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    d.update(
        slot=i,
        profile=profile,
        config=check.cache.CONFIG,
        control=ev.fingerprint(ctrl),
        cache=sha,
        answers=answers["verified"],
        inputs=holdout.INPUT_SHA,
        depth=7,
        capacity=2048,
        prefix=check.mtp.LARGE,
        bits=check.mtp.expert_check.PACK,
        collected=first,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    packages = dash.modules()
    api = packages[0]
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    cases = list(holdout.questions(r.q))
    path = (a.private if profile == "channel4" else a.private / "expert-cache") / (
        profile + ".safetensors"
    )
    ev.check(study.file_hash(path) == sha, "Different checkpoint")
    start = r.clock()
    m = api.load_cache(a.root, path)
    api.prepare_(m)
    d["load_ns"] = r.clock() - start
    print("prepared", profile, d["load_ns"] / 1e9, flush=True)
    config = SimpleNamespace(
        root=a.root, profile=check.cache.CONFIG, prefix=check.mtp.LARGE
    )
    d["run"] = harness.measure(
        config, "subset", packages, m, tok, cases, ctrl, answers["results"], scored
    )
    d["proof"] = scored["subset"]
    d["checked"] = study.file_hash(path)
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    result = check.verify(d, i, refs, True)
    print("verified", profile, i, result["rates"]["all"], flush=True)
    pending.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "inputs", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("slot", type=int, choices=range(len(check.ORDER)))
    main(p.parse_args())
