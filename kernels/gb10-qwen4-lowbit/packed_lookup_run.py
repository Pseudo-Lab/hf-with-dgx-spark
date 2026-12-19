"""Compare edits on the very same packed Qwen4 checkpoint, including full logits."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run as dash
import evidence as ev
import lookup_run as lookup
import lookup_tasks as tasks
import packed_lookup_check as check
import record as r
import retrieval_check
import search_check
import study


def proofs(model, runner, tok, prompts, *, classic=False):
    rows = {}
    small = {}
    cases = tasks.expanded()
    for key, source in prompts.items():
        ids = []
        proof = dash.proof(
            model, runner, source, cases[key].limit, False, confirmed=ids
        )
        rows[key] = dict(
            proof, ids=ids, decoded=tok.decode(ids, skip_special_tokens=True)
        )
        if classic:
            small[key] = dash.proof(model, runner, source, check.PREFIX, False)
        print("proof", key, len(ids), flush=True)
    return rows, small


def edits(data, model, runner, prompts, control, tok):
    cases = tasks.expanded()
    data.update(proof={}, runs=[])
    for method in dict.fromkeys(check.PLAN):
        lookup.select(runner, method)
        rows, _ = proofs(model, runner, tok, prompts)
        study.equal(
            rows, control["proof"]["reference"], method + " IDs, logits and cache"
        )
        data["proof"][method] = ev.fingerprint(rows)
    for i, method in enumerate(check.PLAN):
        lookup.select(runner, method)
        samples = {}
        for key in prompts if 2 * i < len(check.PLAN) else reversed(prompts):
            row = dash.timed(
                runner,
                prompts[key],
                cases[key].limit,
                "mtp" if method == "mtp" else "series",
                control["proof"]["reference"][key],
            )
            row["spans"] = [list(s) for s in runner.prompt_spans]
            samples[key] = row
            print(
                method,
                key,
                round(check.lookup.dash.rate(row), 2),
                len(row["spans"]),
                flush=True,
            )
        data["runs"].append({"method": method, "samples": samples})


def batch(data, runner, prompts, control):
    group = runner.batch(check.WIDTH)
    data.update(
        proof=[],
        parts=list(group.part_sizes),
        width=group.width,
        positions=check.PREFIX,
    )
    for order in check.orders():
        xs = [prompts[k].input_ids for k in order]
        outputs, logits = group.generate(xs, check.PREFIX, output_logits=True)
        stamps = []
        for k, x, ids, scores, slot in zip(
            order, xs, outputs, logits, group.slots, strict=True
        ):
            n = x.size(1) + check.PREFIX - 1
            ev.check(slot.length == n == int(slot.position.item()), "Wrong slot length")
            raw = torch.cat(scores).view(check.PREFIX, ev.V).float()
            ev.check(
                torch.isfinite(raw).all() and raw.argmax(-1).tolist() == ids,
                "Invalid grouped logits",
            )
            record = {
                "tokens": len(ids),
                "output": accuracy.digest(ids),
                "eos": ids[-1] in ev.EOS,
                "logits": accuracy.checksum(raw),
                "cache": r.cache_stamp(r.from_runner(slot, n), n),
            }
            study.equal(record, control["prefix"][k], "Independent slot " + k)
            stamps.append(ev.fingerprint(record))
        data["proof"].append(stamps)
        print("batch", len(stamps), "verified", flush=True)


@torch.inference_mode()
def run(a):
    r.setup()
    refs = check.sources(a, a.profile)
    path = a.private / (a.profile + ".safetensors")
    folder = a.folder / a.profile
    folder.mkdir(exist_ok=True, parents=True)
    dest = folder / (a.mode + ".json")
    ev.check(not dest.exists(), "Select a new output directory")
    classic = a.mode == "classic"
    edit = a.mode == "edits"
    ring = a.profile == check.micro.PEER
    if not classic:
        control = ev.read(folder / "classic.json")
        check.classic(control, refs, a.git, a.profile)
    ev.check(study.file_hash(path) == refs[3], "Compressed file changed")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts = {k: r.q.encode(tok, v.prompt) for k, v in tasks.expanded().items()}
    data = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    data.update(
        profile=a.profile,
        mode=a.mode,
        control=refs[2]["verified"],
        reference=refs[1]["verified"],
        cache=refs[3],
        inputs={k: x.input_ids[0].tolist() for k, x in prompts.items()},
        capacity=check.CAP,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    check.lookup.inputs(data["inputs"], expanded=True)
    api, rust, att, rms = dash.modules()
    model = api.load_cache(a.root, path)
    options = {}
    if classic:
        api.interleave_(model)
    else:
        api.prepare_(model, rust_w3=ring)
        data.update(classic=control["verified"])
        options.update(
            accelerated=True, retain_prefill=True, rust_gate_kv=ring, rust_delta=True
        )
    if edit:
        draft = api.load_mtp(
            a.root,
            depth=7,
            adaptive=True,
            binary=rust,
            projection_bits=(8, 4),
            wide_suffix=True,
            double_suffix=True,
            quad_suffix=True,
            octet_suffix=True,
        )
        data.update(
            depth=7,
            bits=[8, 4],
            draft_bytes=draft.nbytes,
            packed_layers=sum(
                isinstance(m, rust.DraftVector) for m in draft.network.modules()
            ),
        )
        options.update(draft=draft, rust_ple=True, rust_int8=True)
    print("prepared", a.profile, a.mode, flush=True)
    torch.cuda.reset_peak_memory_stats()
    with api.decoder(
        model, att, rms=rms, router=True, capacity=check.CAP, **options
    ) as runner:
        traces = r.runner_stamp(runner, tok)
        study.equal(traces, refs[2]["traces"], "Earlier packed traces")
        data["traces"] = ev.fingerprint(traces)
        if classic:
            full, prefix = proofs(model, runner, tok, prompts, classic=True)
            data.update(proof={"reference": full}, prefix=prefix)
        else:
            ev.check(runner.head is None, "Expected unscreened packed logits")
            data.update(
                prefill_bytes=runner.prefill_bytes,
                gate_kv_bytes=runner.gate_kv_bytes,
                delta_bytes=runner.delta_bytes,
            )
            if edit:
                data.update(signed_bytes=runner.signed_bytes, rust_ple=runner.rust_ple)
                edits(data, model, runner, prompts, control, tok)
            else:
                batch(data, runner, prompts, control)
        data["peak"] = torch.cuda.max_memory_allocated()
    data["verified"] = ev.fingerprint(data)
    r.save(dest.with_suffix(".pending"), data)
    if classic:
        check.classic(data, refs, a.git, a.profile)
    else:
        (check.compare if edit else check.batch)(data, refs, control, a.git, a.profile)
    dest.with_suffix(".pending").rename(dest)
    print("verified", data["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.inputs(p)
    for field in ("root", "private", "folder"):
        p.add_argument(field, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    p.add_argument("mode", choices=("classic", "batch", "edits"))
    p.set_defaults(git=True)
    run(p.parse_args())
