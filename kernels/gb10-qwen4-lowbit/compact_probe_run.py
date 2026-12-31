"""Static vocabulary pilot with paired token, logits and final state checks."""

import hashlib
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accelerated
import compact_mtp_check as check
import compact_mtp_run as target
import dash_run as dash
import evidence as ev
import public_suite
import record as r
import search_check
import study

MODES = {"A": None, "B": 32768, "C": 8192, "D": 16384, "E": 65536}
ORDER = "ABCDEEDCBA"


def events(runner):
    return [
        list(v)
        for v in zip(runner.drafted, runner.checked, runner.accepted, strict=True)
    ]


@torch.inference_mode()
def main(root, priv, out, dest):
    r.setup()
    profile = "channel4"
    reference = ev.read(out / "channel4/channel4/classic.json")["traces"]
    api, rust, att, rms = dash.modules()
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    weights = priv / "channel4.safetensors"
    cache = study.file_hash(weights)
    study.equal(
        cache, ev.read(out / "channel4/channel4/target.json")["cache"], "channel4 cache"
    )
    model = api.load_cache(root, weights)
    api.prepare_(model)
    inputs = r.inputs(tok)
    for i, (tag, kind, text) in enumerate(
        public_suite.standard_inputs(out / "gpuwerk-bench.txt", 1)
    ):
        if i in (0, 4, 8, 10):
            encoded = tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda")
            inputs[kind + "-" + tag] = encoded

    data = {
        "profile": profile,
        "cache": cache,
        "build": {p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        "driver": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "proof": {},
        "proof_events": {},
        "measure": [],
        "proof_digests": [],
        "layout": {},
    }
    for i, mode in enumerate(ORDER):
        prefix = MODES[mode]
        policy = api.load_mtp(
            root,
            depth=7,
            adaptive=True,
            binary=rust,
            projection_bits=(8, 4),
            ko_prefix=prefix,
        )
        current = target.projection(policy, prefix)
        study.equal(current, check.layout(prefix), "Draft geometry")
        data["layout"][mode] = current
        print("start", i, mode, current["rows"], flush=True)
        with api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            capacity=2048,
            accelerated=True,
            draft=policy,
            retain_prefill=True,
            **check.settings(profile, "rust"),
        ) as runner:
            for name, x in inputs.items():
                proof = r.trace_runner(runner, x)
                recorded = events(runner)
                if name in reference:
                    study.equal(proof, reference[name], "original " + name)
                if i == 0:
                    data["proof"][name] = proof
                else:
                    study.equal(proof, data["proof"][name], "target " + name)
                v = dict(proof)
                v["output_sha256"] = hashlib.sha256(
                    json.dumps(v.pop("output")).encode()
                ).hexdigest()
                data["proof_digests"].append(ev.fingerprint(v))
                prev = (
                    data["proof_events"].setdefault(mode, {}).setdefault(name, recorded)
                )
                study.equal(prev, recorded, "repeated schedule " + name)
            print("proof", mode, "matches", flush=True)
            for name, x in inputs.items():
                ids, row = r.stream_runner(runner, x, r.STEPS)
                study.equal(ids, data["proof"][name]["output"], "timed " + name)
                evs = events(runner)
                row.update(mode=mode, prompt=name, rep=i // len(MODES), events=evs)
                print(mode, name, round(row["decode_tok_s"], 2), len(evs), flush=True)
                data["measure"].append(row)
        del runner, policy
        accelerated.release()
        r.save(dest.with_suffix(".pending"), data)
    dest.with_suffix(".pending").rename(dest)
    print("verified", len(data["proof_digests"]))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
