"""Time only generation. Validate target bits and draft decisions outside timers."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accuracy
import compact_mtp_run as compact
import dash_run
import draft_public_run as public
import draft_tiers_check as check
import evidence as ev
import record as r
import retrieval_check
import search_check
import strata_check as peer
import study


def inputs(tok, path):
    result = {}
    for name, x, sha, ids, n in zip(
        peer.NAMES,
        ev.read(path),
        peer.PROMPTS,
        check.IDS,
        peer.INPUT_LENGTHS,
        strict=True,
    ):
        ev.check(peer.digest(x) == sha, "Different external message")
        item = tok.apply_chat_template(
            [{"role": "user", "content": x}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        prompt = item.input_ids
        ev.check(
            prompt.size() == (1, n) and accuracy.digest(prompt[0].tolist()) == ids,
            "Unexpected tokenization",
        )
        result[name] = prompt.cuda()
    return result


def select(runner):
    p = runner.predictor
    slot = p.tiers
    ev.check(
        slot is not None and len(slot.short[0]) == len(slot.long[0]) == 9,
        "Expected adaptive MTP7",
    )

    def use(arm):
        ev.check(arm in check.ARMS, "Unknown policy")
        runner.predictor = None if arm == "serial" else p
        p.tiers = slot if arm == "B" else None
        p.graphs, p.predictions = slot.short if arm == "small" else slot.long

    return use


def state(runner, prompt):
    n = prompt.size(1) + peer.STEPS - 1
    ev.check(
        runner.length == n and int(runner.position.item()) == n,
        "Unexpected graph length",
    )
    return r.cache_stamp(r.from_runner(runner, n), n)


def schedule(runner, arm, sig):
    p = runner.predictor
    return {
        "verified": sig,
        "events": public.events(runner, "mtp") if p is not None else [],
        "expanded_at": p.tiers.expanded_at if arm == "B" else None,
    }


def proof(tok, runner, prompt, extra):
    ids, values = runner.generate(prompt, peer.STEPS, fixed=True, output_logits=True)
    raw = torch.cat(values).view(peer.STEPS, ev.V).float()
    scores = raw.clone()
    scores[:, list(r.EOS)] = -torch.inf
    ev.check(
        torch.isfinite(raw).all().item() and scores.argmax(-1).tolist() == ids,
        "Changed target argmax",
    )
    first = next(
        (i for i, t in enumerate(raw.argmax(-1).tolist(), 1) if t in r.EOS), None
    )
    trigger = (
        0
        if not extra.isdisjoint(prompt[0].tolist())
        else next((i for i, t in enumerate(ids, 1) if t in extra), None)
    )
    return {
        "tokens": len(ids),
        "output": accuracy.digest(ids),
        "text": peer.digest(
            tok.decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
        ),
        "logits": accuracy.checksum(raw),
        "scores": accuracy.checksum(scores),
        "shape": list(raw.shape),
        "cache": state(runner, prompt),
        "first_extra": trigger,
        "first_unmasked_eos": first,
    }


def timed(runner, arm, name, prompt, block):
    timer = r.b.TokenTimer()
    start = r.clock()
    ids, _ = runner.generate(prompt, peer.STEPS, fixed=True, streamer=timer)
    end = r.clock()
    ev.check(
        len(timer.times) == peer.STEPS + 1 and len(ids) == peer.STEPS, "Missing tokens"
    )
    expected = block["target"]
    record = schedule(runner, arm, ev.fingerprint(expected))
    receipt = state(runner, prompt)
    study.equal(accuracy.digest(ids), expected["output"], "Changed timed IDs")
    study.equal(receipt, expected["cache"], "Changed timed cache")
    study.equal(record, block["checks"][arm], "Changed proposal decisions")
    return {
        "name": name,
        "output": accuracy.digest(ids),
        "schedule": ev.fingerprint(record),
        "cache": ev.fingerprint(receipt),
        "first_ns": timer.times[1] - start,
        "last_ns": timer.times[-1] - start,
        "total_ns": end - start,
    }


def measure(d, runner, prompts, tok, ctrl, extra):
    choose = select(runner)
    d["short"] = {}
    d["blocks"] = {}
    for name, q in prompts.items():
        ids = q[0].tolist()
        d["blocks"][name] = {
            "input": accuracy.digest(ids),
            "length": len(ids),
            "extra": len(extra.intersection(ids)),
            "checks": {},
        }
    for arm in check.ARMS:
        choose(arm)
        trace = r.runner_stamp(runner, tok)
        study.equal(trace, ctrl["traces"], "Different short targets")
        d["short"][arm] = ev.fingerprint(trace)
        for name, q in prompts.items():
            block = d["blocks"][name]
            outcome = proof(tok, runner, q, extra)
            study.equal(
                outcome, block.setdefault("target", outcome), "Different public proof"
            )
            block["checks"][arm] = schedule(runner, arm, ev.fingerprint(outcome))
        print("verified", arm, flush=True)
    check.plans(d["blocks"])
    d["timed"] = []
    for arm in peer.PATTERN:
        choose(arm)
        runner.generate(prompts["code"], 32, fixed=True)
        rows = [
            timed(runner, arm, name, prompts[name], d["blocks"][name])
            for name in check.PLAN
        ]
        d["timed"].append({"arm": arm, "warmup": 32, "rows": rows})
        print("timed", arm, [round(x["total_ns"] / 1e6, 1) for x in rows], flush=True)
    choose("B")


@torch.inference_mode()
def run(a):
    a.folder.mkdir(exist_ok=True, parents=True)
    profile = a.profile
    dst = a.folder / (profile + ".json")
    tmp = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not tmp.exists(), "Use a fresh destination")
    r.setup()
    _, ctrl, _, sha = check.references(a.inputs, profile, True)
    ref, _ = peer.verify(a.inputs / "strata")
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    d.update(
        profile=profile,
        source=ev.fingerprint(ref),
        control=ev.fingerprint(ctrl),
        cache=sha,
        policy=check.POLICY,
        options=check.options(profile),
        config=check.settings(profile),
        capacity=2048,
        mixed=profile == "expert4",
        orders=peer.PATTERN,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts = inputs(tok, a.prompts)
    api, rust, att, rms = dash_run.modules()
    torch.cuda.reset_peak_memory_stats()
    if profile == "lossless-plus":
        m = api.load_lossless(a.root, **d["options"])
        api.prepare_(m, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        path = (a.private / "expert-cache" if d["mixed"] else a.private) / (
            profile + ".safetensors"
        )
        study.equal(study.file_hash(path), sha, "Private checkpoint")
        m = api.load_cache(a.root, path)
        api.prepare_(m)
    draft = api.load_mtp(
        a.root,
        binary=rust,
        **{**check.POLICY, "projection_bits": tuple(check.POLICY["projection_bits"])},
    )
    head = draft.head
    large = compact.projection(draft, 65536)
    large["draft_bytes"] -= head.narrow.nbytes
    small = compact.projection(replace(draft, head=head.narrow), 32768)
    d["layout"] = {
        "small": small,
        "large": large,
        "extra": len(head.extra),
        "total_bytes": draft.nbytes,
    }
    study.equal(d["layout"], check.layout(), "Unexpected binary projections")
    print("loaded", profile, draft.nbytes, flush=True)
    with (
        api.mixed_decode(d["mixed"]),
        api.decoder(
            m,
            att,
            rms=rms,
            router=True,
            capacity=d["capacity"],
            accelerated=True,
            draft=draft,
            retain_prefill=True,
            **d["config"],
        ) as runner,
    ):
        slot = runner.predictor.tiers
        d["capture"] = [len(slot.short[0]), len(slot.long[0])]
        measure(d, runner, prompts, tok, ctrl, head.extra)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["checked_cache"] = study.file_hash(path) if sha else None
    d["verified"] = ev.fingerprint(d)
    r.save(tmp, d)
    result = check.audit(d, a.inputs, profile, True)
    tmp.rename(dst)
    print(
        "completed",
        profile,
        [x["median_gain_pct"] for x in result["timings"].values()],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "private", "inputs", "prompts", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    run(p.parse_args())
