"""Run the selected MTP7 cutoffs with a separate pooled-throughput measurement."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accelerated
import compact_mtp_run as base
import dash_run as dash
import evidence as ev
import holdout
import record as r
import retrieval_check
import search_check
import short_mixer_run as fixed
import study
import threshold_answers_check as check


def verify(prior, inputs):
    def audit(key, policy, runner):
        proofs = {}
        events = {}
        for tag, x in inputs.items():
            proofs[tag] = check.probe.common.mask(r.trace_runner(runner, x))
            events[tag] = fixed.schedule(runner)
        data = {
            "condition": key,
            "wide_suffix": policy.wide_suffix,
            "rust_shortlist": policy.rust_shortlist,
            "thresholds": list(policy.thresholds)
            if policy.thresholds is not None
            else None,
            "proof": ev.fingerprint(proofs),
            "schedule": ev.fingerprint(events),
        }
        check.preflight(data, key, prior)
        return data

    return audit


@torch.inference_mode()
def run(a):
    r.setup()
    path = a.folder / "answers.json"
    pending = path.with_suffix(".pending")
    ev.check(not path.exists() and not pending.exists(), "Use a fresh result path")
    refs = check.common.references(a, a.profile)
    _, ctrl, answers, sha = refs
    prior = check.pilot(a, refs)
    cache = a.private / (a.profile + ".safetensors")
    study.equal(study.file_hash(cache), sha, "Changed packed checkpoint")
    data = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    data.update(
        profile=a.profile,
        inputs=holdout.INPUT_SHA,
        pilot=prior["verified"],
        control=ev.fingerprint(ctrl),
        answers=answers["verified"],
        cache=sha,
        depth=7,
        bits=check.common.expert_check.PACK,
        capacity=2048,
        full={},
        runs=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    packages = dash.modules()
    api = packages[0]
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    cases = list(holdout.questions(r.q))
    labels = answers["results"]
    preflight = verify(prior, fixed.prompts(tok, a.panel.parent))
    model = api.load_cache(a.root, cache)
    api.prepare_(model)
    for key in check.ORDER:
        item = base.measure(
            a,
            "rust",
            packages,
            model,
            tok,
            cases,
            ctrl,
            labels,
            data["full"],
            key=key,
            proposal={"thresholds": check.limits(key), "wide_suffix": True},
            preflight=preflight,
        )
        data["runs"].append(item)
        stats = check.detail(item, data["full"][key], labels)
        print(key, stats["rates"]["all"], flush=True)
        r.save(pending, data)
        accelerated.release()
    data["verified"] = ev.fingerprint(data)
    r.save(pending, data)
    result = check.audit(data, refs, prior, True)
    pending.rename(path)
    print("verified", result["paired"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.common.q.args(p)
    for key in ("root", "private", "folder"):
        p.add_argument(key, type=Path)
    p.set_defaults(profile=check.TARGET, prefix=check.common.PREFIX, git=True)
    run(p.parse_args())
