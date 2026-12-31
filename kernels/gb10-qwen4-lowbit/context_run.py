"""GB10 cold prompts from the pinned prose and code corpus. Output hashes only."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, BatchEncoding

import accelerated
import accuracy
import compact_mtp_run
import context_check as check
import context_trials as peer
import dash_run as bench
import evidence as ev
import public_original
import record as r
import retrieval_check
import search_check
import study


def staged_model(api, root):
    """Fetch the BF16 n-gram rows through host copies on the pinned build."""
    from importlib import import_module

    module = import_module(api.__name__ + ".mapped_grams")
    model = api.load_lossless(root, dense="extended", rust_pack=True, mapped_grams=True)
    table = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    ev.check(
        type(table) is module._Rows and not table.training,
        "Expected host-staged BF16 rows",
    )
    return model


def render(a, tok):
    meta = []
    prompts = {}
    for i in peer.MEASURED:
        ids, desc = peer.render(tok, a.inputs, i)
        meta.append(desc)
        if i in check.BANDS[a.band]:
            source = torch.tensor([ids], device="cuda", dtype=torch.long)
            prompts[i] = BatchEncoding(
                {"input_ids": source, "attention_mask": torch.ones_like(source)}
            )
    check.inputs(meta)
    return prompts, meta


def single(model, runner, prompts, a, baseline=None):
    native = a.profile == check.REFERENCE
    method = "reference" if native else "series"
    proofs = []
    for i, prompt in prompts.items():
        entry = bench.proof(model, runner, prompt, peer.LIMIT, native)
        check.verify_output(entry, i)
        if baseline is not None:
            study.equal(
                entry,
                baseline[len(proofs)],
                "Final state or generation changed at request " + str(i),
            )
        proofs.append(entry)
        print("checked", a.profile, i, entry["tokens"], entry["eos"], flush=True)
    expected = dict(zip(prompts, proofs, strict=True))
    runs = []
    for order in check.plan(a.band, a.profile):
        samples = []
        for i in order:
            row = bench.timed(runner, prompts[i], peer.LIMIT, method, expected[i])
            row.update(index=i, width=1)
            rates = check.sample(row, expected[i], i, method)
            print(
                "single",
                a.profile,
                i,
                row["tokens"],
                round(rates["wall_tps"], 3),
                flush=True,
            )
            samples.append(row)
        runs.append(samples)
    return proofs, runs


def checked_cache(slot, length):
    ev.check(
        slot.length == length == int(slot.position.item()), "Invalid slot position"
    )
    return r.cache_stamp(r.from_runner(slot, length), length)


def batch(worker, prompts, proof, profile):
    """Generate the same text on four independent, cold cache lanes."""
    checked = [[] for _ in range(4)]
    requests = {}
    gold = dict(zip(prompts, proof, strict=True))
    for i, prompt in prompts.items():
        lanes = [prompt.input_ids.clone() for _ in range(4)]
        requests[i] = lanes
        ids, raw = worker.generate(lanes, peer.LIMIT, output_logits=True)
        for slot, x, logits, destination in zip(
            worker.slots, ids, raw, checked, strict=True
        ):
            count = len(x)
            scores = torch.cat(logits).view(count, ev.V).float()
            ev.check(
                torch.isfinite(scores).all() and scores.argmax(-1).tolist() == x,
                "Non-greedy batch",
            )
            entry = {
                "tokens": count,
                "eos": x[-1] in accuracy.EOS,
                "output": accuracy.digest(x),
                "logits": accuracy.checksum(scores),
                "cache": checked_cache(slot, peer.LENGTHS[i] + count - 1),
            }
            study.equal(entry, gold[i], "Batch proof changed")
            destination.append(entry)
        print("checked four", i, flush=True)
        del ids, raw, logits, scores
    runs = []
    for order in check.plan("short", profile):
        samples = []
        for i in order:
            start = r.clock()
            ids, _ = worker.generate(requests[i], peer.LIMIT)
            end = r.clock()
            expected = gold[i]
            count = expected["tokens"]
            ev.check(
                len(worker.arrivals) == count and len(ids) == 4, "Wrong batch width"
            )
            for slot, x in zip(worker.slots, ids, strict=True):
                study.equal(
                    accuracy.digest(x), expected["output"], "Wrong timed tokens"
                )
                study.equal(
                    checked_cache(slot, peer.LENGTHS[i] + count - 1),
                    expected["cache"],
                    "Wrong timed batch cache",
                )
            row = {
                "index": i,
                "width": 4,
                "tokens": count,
                "output": expected["output"],
                "cache": ev.fingerprint(expected["cache"]),
                "events": [],
                "first_ns": worker.arrivals[0] - start,
                "last_ns": worker.arrivals[-1] - start,
                "total_ns": end - start,
            }
            rates = check.sample(row, expected, i, "batch")
            print("four", profile, i, count, round(rates["wall_tps"], 3), flush=True)
            samples.append(row)
        runs.append(samples)
    return {
        "proof": checked,
        "runs": runs,
        "prefill_bytes": worker.runner.prefill_bytes,
        "group": worker.prefill_group,
        "width": worker.width,
        "draft": worker.runner.predictor,
    }


def generate(a, d, model, packages, prompts, control, tok):
    api, rust, att, rms = packages
    choice = check.policy(a.profile)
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
    study.equal(observed, choice, "Draft selection")
    d["draft"] = {
        "configuration": observed,
        "layout": layout,
        "layers": sum(isinstance(m, rust.DraftVector) for m in draft.network.modules()),
    }
    cfg = check.common.settings(a.profile, "rust")
    d["settings"] = cfg
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        accelerated=True,
        capacity=d["capacity"],
        draft=draft,
        retain_prefill=True,
        **cfg,
    ) as runner:
        runner.enable_suffix(wide=True, series=True)
        d["prefill_bytes"] = runner.prefill_bytes
        stamp = r.runner_stamp(runner, tok)
        study.equal(ev.fingerprint(stamp), d["target"], "Target control")
        d["proof"], d["runs"] = single(model, runner, prompts, a, control)


def four(a, d, model, packages, prompts):
    api, _, att, rms = packages
    cfg = check.common.settings(a.profile, "rust")
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        accelerated=True,
        capacity=d["capacity"],
        retain_prefill=True,
        **cfg,
    ) as runner:
        worker = runner.batch(4).set_prefill_group(4)
        d["four"] = batch(worker, prompts, d["proof"], a.profile)
        d["four"]["settings"] = cfg


def direct(a, d, model, packages, prompts, tok):
    """Direct packed decoding, no MTP, no alternate projection or DeltaNet tables."""
    api, _, att, rms = packages
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        accelerated=True,
        capacity=d["capacity"],
        retain_prefill=True,
    ) as runner:
        study.equal(
            ev.fingerprint(r.runner_stamp(runner, tok)), d["target"], "Direct trace"
        )
        proof = []
        for i, x in prompts.items():
            entry = bench.proof(model, runner, x, peer.LIMIT, False)
            check.verify_output(entry, i)
            proof.append(entry)
            print("direct", a.profile, i, entry["tokens"], flush=True)
        return proof


@torch.inference_mode()
def measure(a):
    r.setup()
    a.git = True
    target = a.folder / check.name(a.band, a.profile)
    pending = target.with_suffix(".pending")
    ev.check(not target.exists() and not pending.exists(), "Use a fresh folder")
    native = a.profile == check.REFERENCE
    peer_data = peer.audit(ev.read(a.folder / "tensorfold.json"))
    _, ctrl, sha = check.identities(a, a.profile)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts, meta = render(a, tok)
    ref = None if native else ev.read(a.folder / check.name(a.band, check.REFERENCE))
    if not native:
        check.validate(ref, a, check.REFERENCE, a.band, peer_data, None)
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        storage=check.storage(a.profile),
        band=a.band,
        capacity=check.capacity(a.band),
        cache=sha,
        target=ev.fingerprint(ctrl["traces"]),
        upstream=peer.digest(peer_data),
        baseline=None if native else ref["verified"],
        generation_limit=peer.LIMIT,
        prompts=meta,
        thinking=False,
        control=None,
        draft=None,
        settings=None,
        prefill_bytes=0,
        four=None,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    torch.cuda.reset_peak_memory_stats()
    if native:
        model = r.b.load_model(a.root)
        study.equal(r.native_stamp(model, tok), ctrl["traces"], "Native trace")
        d["proof"], d["runs"] = single(
            model, public_original.Original(model), prompts, a
        )
    else:
        packages = bench.modules()
        api = packages[0]
        if a.profile == check.DENSE:
            model = staged_model(api, a.root)
            api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
            control = ref["proof"]
        else:
            path = a.private / (a.profile + ".safetensors")
            study.equal(study.file_hash(path), sha, "Quantized cache")
            model = api.load_cache(a.root, path)
            api.prepare_(model)
            control = d["control"] = direct(a, d, model, packages, prompts, tok)
            accelerated.release()
        generate(a, d, model, packages, prompts, control, tok)
        accelerated.release()
        if a.band == "short":
            r.save(pending, d)
            four(a, d, model, packages, prompts)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    result = check.validate(d, a, a.profile, a.band, peer_data, ref)
    print(a.profile, a.band, result["proof"], flush=True)
    pending.rename(target)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "private", "inputs", "folder"):
        p.add_argument(arg, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    p.add_argument("--band", choices=check.BANDS, default="short")
    check.common.q.args(p)
    measure(p.parse_args())
