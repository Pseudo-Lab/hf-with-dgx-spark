"""Run all 56 public text prompts. Save answers under the private cache only."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accelerated
import accuracy
import biltiq_check as check
import biltiq_peer as peer
import compact_mtp_run
import context_check as base
import context_run
import dash_run as bench
import evidence as ev
import public_original
import record as r
import retrieval_check
import search_check
import study


def render(a, tok, cases):
    raw = peer.stage(a.source)
    prompts = {}
    meta = []
    for row, item in zip(cases, raw[: len(peer.SUBSET)], strict=True):
        key = row["case"]
        text = item["prompt"]["text"]
        ev.check(
            key == item["case"] and peer.string_hash(text) == row["prompt"],
            "Input changed",
        )
        for profile in peer.PEERS:
            answer = item["outputs"][profile]["answer"]
            n = len(tok.encode(answer, add_special_tokens=False))
            ev.check(
                peer.string_hash(answer) == row[profile]["answer"]["text"]
                and n + 1 == row[profile]["tokens"],
                "External completion accounting",
            )
        x = r.q.encode(tok, text)
        ids = x.input_ids[0].tolist()
        ev.check(len(ids) == row["prompt_tokens"], "Wrong user template")
        prompts[key] = x
        meta.append(
            {
                "case": key,
                "prompt": row["prompt"],
                "prompt_tokens": len(ids),
                "ids": accuracy.digest(ids),
                "limit": peer.limit(key),
            }
        )
    peer.inputs(meta)
    return prompts, meta


def prove(model, runner, tok, prompts, profile, control=None):
    native = profile == base.REFERENCE
    proof = []
    private = []
    for i, (k, x) in enumerate(prompts.items()):
        ids = []
        row = bench.proof(model, runner, x, peer.limit(k), native, confirmed=ids)
        reply = tok.decode(
            ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        row.update(case=k, answer=peer.assess(k, reply))
        if control is not None:
            study.equal(row, control[i], "Changed output or cache on " + k)
        private.append({"case": k, "reply": reply, "ids": ids})
        proof.append(row)
        print("checked", profile, k, row["tokens"], row["eos"], flush=True)
    return proof, private


def single(a, data, model, runner, prompts, tok, control, cases, pending):
    proof, private = prove(model, runner, tok, prompts, a.profile, control)
    check.proofs(proof, cases, control)
    raw = a.private / "biltiq"
    path = raw / (a.profile + ".json")
    if path.exists():
        study.equal(ev.read(path), private, "Unstable regeneration")
    else:
        raw.mkdir(mode=0o700, parents=True, exist_ok=True)
        with path.open("x") as f:
            json.dump(private, f, allow_nan=False)
        path.chmod(0o600)
    check.regrade(raw, a.profile, proof)
    data["proof"] = proof
    r.save(pending, data)
    expected = {x["case"]: x for x in proof}
    native = a.profile == base.REFERENCE
    for order in check.orders(a.profile):
        run = []
        for key in order:
            row = bench.timed(
                runner,
                prompts[key],
                peer.limit(key),
                "reference" if native else "series",
                expected[key],
            )
            row["case"] = key
            x = check.sample(row, expected[key], native)
            print(
                "measured",
                a.profile,
                key,
                x["tokens"],
                round(x["tokens"] / x["total_s"], 2),
                flush=True,
            )
            run.append(row)
        data["runs"].append(run)
        r.save(pending, data)


def accelerated_trial(a, d, packages, prompts, tok, ref, cases, pending):
    api, rust, att, rms = packages
    if a.profile == base.DENSE:
        model = context_run.staged_model(api, a.root)
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
        control = ref["proof"]
    else:
        path = a.private / (a.profile + ".safetensors")
        study.equal(study.file_hash(path), d["cache"], "Quantized cache")
        model = api.load_cache(a.root, path)
        api.prepare_(model)
        with api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            capacity=peer.CAPACITY,
            retain_prefill=True,
        ) as direct:
            study.equal(
                ev.fingerprint(r.runner_stamp(direct, tok)), d["target"], "Direct trace"
            )
            control, _ = prove(model, direct, tok, prompts, "direct")
            d["control"] = control
        del direct
        accelerated.release()
    choice = base.policy(a.profile)
    draft = api.load_mtp(
        a.root, depth=7, adaptive=True, binary=rust, projection_bits=(8, 4), **choice
    )
    layout = compact_mtp_run.projection(draft, choice["ko_prefix"])
    observed = {
        "wide_suffix": draft.wide_suffix,
        "rust_shortlist": draft.rust_shortlist,
        "thresholds": list(draft.thresholds) if draft.thresholds is not None else None,
        "ko_prefix": layout["prefix"],
    }
    study.equal(observed, choice, "Changed draft")
    d["draft"] = {
        "configuration": observed,
        "layout": layout,
        "layers": sum(isinstance(m, rust.DraftVector) for m in draft.network.modules()),
    }
    cfg = base.common.settings(a.profile, "rust")
    d["settings"] = cfg
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        accelerated=True,
        capacity=peer.CAPACITY,
        draft=draft,
        retain_prefill=True,
        **cfg,
    ) as runner:
        runner.enable_suffix(wide=True, series=True)
        d["prefill_bytes"] = runner.prefill_bytes
        study.equal(
            ev.fingerprint(r.runner_stamp(runner, tok)), d["target"], "Target control"
        )
        single(a, d, model, runner, prompts, tok, control, cases, pending)


@torch.inference_mode()
def measure(a):
    r.setup()
    dst = a.folder / (a.profile + ".json")
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Use a fresh folder")
    cases = peer.audit(a.folder)
    study.equal(
        peer.external(a.source), ev.read(a.folder / "public.json"), "Public replies"
    )
    native = a.profile == base.REFERENCE
    _, control, sha = base.identities(a, a.profile)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts, meta = render(a, tok, cases)
    ref = None if native else ev.read(a.folder / (base.REFERENCE + ".json"))
    if not native:
        check.validate(ref, a, base.REFERENCE, cases, None)
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        storage=base.storage(a.profile),
        cache=sha,
        capacity=peer.CAPACITY,
        prompts=meta,
        target=ev.fingerprint(control["traces"]),
        upstream=peer.PUBLIC,
        weights=peer.WEIGHTS,
        reference=None if native else ref["verified"],
        thinking=False,
        draft=None,
        control=None,
        settings=None,
        prefill_bytes=0,
        runs=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    torch.cuda.reset_peak_memory_stats()
    if native:
        model = r.b.load_model(a.root)
        study.equal(r.native_stamp(model, tok), control["traces"], "Native trace")
        single(
            a,
            d,
            model,
            public_original.Original(model),
            prompts,
            tok,
            None,
            cases,
            pending,
        )
    else:
        accelerated_trial(a, d, bench.modules(), prompts, tok, ref, cases, pending)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    counts, _ = check.validate(d, a, a.profile, cases, ref)
    print(a.profile, counts, flush=True)
    pending.rename(dst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "private", "source", "folder"):
        parser.add_argument(key, type=Path)
    parser.add_argument("profile", choices=check.PROFILES)
    base.common.q.args(parser)
    parser.set_defaults(git=True)
    measure(parser.parse_args())
