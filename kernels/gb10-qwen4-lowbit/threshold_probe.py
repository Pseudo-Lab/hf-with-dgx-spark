"""MTP7 branch thresholds on one captured GB10 runner. No weight calibration."""

import argparse
import hashlib
import importlib
from pathlib import Path
from unittest.mock import patch

import dash_run as dash
import evidence as ev
import record as r
import retrieval_check
import search_check
import short_mixer_check as common
import short_mixer_run as short
import study
import torch
from transformers import AutoTokenizer

POLICIES = {
    "A": (0.45, 0.75),
    "B": (0.55, 0.85),
    "C": (0.33, 0.60),
    "D": (0.21, 0.45),
    "E": (0.12, 0.30),
    "F": (0.07, 0.20),
}
ORDER = tuple(POLICIES) + tuple(reversed(POLICIES))


def logic(policy, log=None):
    keep, extend = POLICIES[policy]

    def choose(probability, length, budget, *, depth=5):
        if depth != 7 or not 1 <= length <= budget <= 7:
            raise ValueError("Only adaptive MTP7")
        if log is not None:
            log.append(probability)
        if not keep <= probability <= 1.0:
            return max(1, length - 1)
        if probability >= extend and length < budget:
            return None
        return length

    return choose


@torch.inference_mode()
def run(a):
    r.setup()
    _, ctrl, _, sha = common.source.references(a, a.profile)
    path = a.folder / (a.profile + ".json")
    ev.check(not path.exists(), "Use new output")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    x = short.prompts(tok, a.panel.parent)
    prior = ev.read(a.panel.parent / "short-mixer" / (a.profile + ".json"))
    packages = dash.modules()
    api, rust, att, rms = packages
    cfg = common.source.settings(a.profile, "rust")
    d = {
        **r.environment(
            [retrieval_check.source(name) for name in sorted(common.SOURCES)]
        ),
        "profile": a.profile,
        "settings": cfg,
        "control": ev.fingerprint(ctrl),
        "cache": sha,
        "script": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "build": {p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        "policies": POLICIES,
        "proof": prior["proof"],
        "events": {},
        "timed": [],
    }
    branch = importlib.import_module(api.__name__ + ".draft")
    if sha is None:
        model = api.load_lossless(a.root, dense="extended")
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        root = a.private / (a.profile + ".safetensors")
        study.equal(study.file_hash(root), sha, "Checkpoint")
        model = api.load_cache(a.root, root)
        api.prepare_(model)
    mtp = api.load_mtp(
        a.root,
        depth=7,
        adaptive=True,
        binary=rust,
        projection_bits=(8, 4),
        wide_suffix=True,
    )
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        capacity=2048,
        draft=mtp,
        retain_prefill=True,
        accelerated=True,
        **cfg,
    ) as runner:
        for key in POLICIES:
            events = {}
            for case, inputs in x.items():
                log = []
                with patch.object(branch, "branch", logic(key, log)):
                    proof = common.mask(r.trace_runner(runner, inputs))
                study.equal(
                    proof, d["proof"][case], "Different tokens, logits, scores or cache"
                )
                rows = short.schedule(runner)
                study.equal(len(log), sum(row[0] for row in rows), "Draft steps")
                events[case] = {"blocks": rows, "probability": log}
            if key == "A":
                study.equal(
                    ev.fingerprint({k: v["blocks"] for k, v in events.items()}),
                    prior["schedule"],
                    "Different baseline",
                )
            d["events"][key] = events
            print(
                "checked",
                key,
                sum(len(v["blocks"]) for v in events.values()),
                flush=True,
            )
            r.save(path.with_suffix(".pending"), d)
        for i, key in enumerate(ORDER):
            timed = []
            with patch.object(branch, "branch", logic(key)):
                for case in list(x)[:: 1 if i < len(POLICIES) else -1]:
                    ids, row = r.stream_runner(runner, x[case], 128)
                    row.update(case=case, output_sha256=ev.fingerprint(ids))
                    common.clock(row, d["proof"][case])
                    study.equal(
                        short.schedule(runner),
                        d["events"][key][case]["blocks"],
                        "Proposal mismatch",
                    )
                    timed.append(row)
            d["timed"].append({"arm": key, "rows": timed})
            print("timed", key, common.rates(timed), flush=True)
            r.save(path.with_suffix(".pending"), d)
    d["verified"] = ev.fingerprint(d)
    r.save(path.with_suffix(".pending"), d)
    path.with_suffix(".pending").rename(path)
    print("verified", d["verified"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common.source.q.args(p)
    for name in ("root", "private", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=common.MODELS)
    p.set_defaults(git=True)
    run(p.parse_args())
