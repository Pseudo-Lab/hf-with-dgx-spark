"""Run fixed-length serial Qwen4 on edited prompts with and without exact expert-row reuse."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoTokenizer, BatchEncoding

import accuracy
import dash_run as dash
import evidence as ev
import expert_rows_check as check
import record as r
import retrieval_check
import search_check
import study


def prompts(stream, n, start):
    """The two long anchors come from disjoint spans. The new one is unseen in tuning."""
    ids = stream[start : start + n]
    result = {"anchor": ids}
    for off in (1, 16):
        alt = stream[71000 : 71000 + off]
        if alt[0] == ids[-off]:
            alt[0] = (alt[0] + 1) % 248320
        result["tail" + str(off)] = ids[:-off] + alt
    result.update(
        shorter=ids[:-7], unrelated=stream[173000 : 173000 + n], same=ids.copy()
    )
    return result


def generate(runner, x, log, name):
    timer = r.b.TokenTimer()
    torch.cuda.reset_peak_memory_stats()
    start = r.clock()
    ids, raw = runner.generate(
        x, check.STEPS, fixed=True, streamer=timer, output_logits=True
    )
    end = r.clock()
    peak = torch.cuda.max_memory_allocated()
    ev.check(
        len(timer.times) == check.STEPS + 1
        and len(raw) == len(ids) == check.STEPS
        and start <= timer.times[0] < timer.times[1] <= timer.times[-1] <= end,
        "Changed streaming trace",
    )
    logits = torch.cat(raw).reshape(check.STEPS, ev.V).float()
    ev.check(bool(torch.isfinite(logits).all()), "Nonfinite logits")
    scores = logits.clone()
    scores[:, list(accuracy.EOS)] = -torch.inf
    ev.check(scores.argmax(-1).tolist() == ids, "Changed greedy token")
    length = x.size(1) + check.STEPS - 1
    ev.check(
        runner.length == length and int(runner.position.item()) == length,
        "Changed final length",
    )
    proof = {
        "ids": r.digest(ids),
        "logits": r.checksum(logits),
        "scores": r.checksum(scores),
        "shape": list(logits.shape),
        "cache": r.cache_stamp(r.from_runner(runner, length), length),
    }
    return {
        "case": name,
        "first_ns": timer.times[1] - start,
        "total_ns": end - start,
        "peak": peak,
        "proof": proof,
        "reuse": None if log is None else log[-1]._asdict(),
    }


def measure(runner, key, stream, save):
    n, start = map(int, key.split("-"))
    items = prompts(stream, n, start)
    inputs = check.fmt_ids(items)
    ev.check(ev.fingerprint(inputs) == check.INPUTS[key], "Unexpected corpus slice")
    x = {
        k: torch.tensor([v], device="cuda", dtype=torch.int64) for k, v in items.items()
    }
    print("warm", key, flush=True)
    # Warm up both shapes and the private compaction path outside the timed
    # sessions. No anchor survives the context. The two Bs start separately.
    runner._front(x["shorter"])
    with runner.reuse_expert_rows(compact=True):
        runner._front(x["anchor"])
        runner._front(x["tail1"])
    data = {"inputs": inputs, "passes": []}
    proofs = {}
    for i, arm in enumerate(check.ORDER):
        rows = []
        with (
            runner.reuse_expert_rows(compact=True) if arm == "B" else nullcontext()
        ) as log:
            for name in check.order(i):
                row = generate(runner, x[name], log, name)
                check.timing(row, name, arm, n)
                ev.check(
                    proofs.setdefault(name, row["proof"]) == row["proof"],
                    f"Changed outputs {key} {i} {name}",
                )
                rows.append(row)
                if log is not None:
                    ev.check(len(log) == len(rows), "Unexpected expert cache users")
                print(
                    key,
                    i,
                    arm,
                    name,
                    round(row["first_ns"] / 1e6, 2),
                    round(row["total_ns"] / 1e6, 2),
                    flush=True,
                )
        ev.check(runner._expert_rows is None, "Leaked rows")
        data["passes"].append({"arm": arm, "records": rows})
        save(data)
    result = check.family(key, data)
    print("anchor + edits", key, result["edits"], flush=True)
    return data


def originals(model, stream, d, pending):
    # Independent Transformers generation. No decoder patches, packed
    # parameters, cache sharing, or manual EOS suppression on this path.
    for key, expected in check.INPUTS.items():
        n, start = map(int, key.split("-"))
        items = prompts(stream, n, start)
        inputs = check.fmt_ids(items)
        ev.check(ev.fingerprint(inputs) == expected, "Unexpected native input")
        proofs = {}
        for name in check.CASES[:-1]:
            x = torch.tensor([items[name]], device="cuda", dtype=torch.int64)
            source = BatchEncoding(
                {"input_ids": x, "attention_mask": torch.ones_like(x)}
            )
            ids, raw, scores, cache = r.native(
                model, source, check.STEPS, fixed=True, inspect=True
            )
            ev.check(
                scores.argmax(-1).tolist() == ids and bool(torch.isfinite(raw).all()),
                "Bad native outputs",
            )
            length = x.size(1) + check.STEPS - 1
            proofs[name] = {
                "ids": r.digest(ids),
                "logits": r.checksum(raw),
                "scores": r.checksum(scores),
                "shape": list(raw.shape),
                "cache": r.cache_stamp(r.cached(cache), length),
            }
            check.proof(proofs[name], x.size(1))
            del raw, scores, cache
            print(key, name, "native", flush=True)
        d["families"][key] = {"inputs": inputs, "proofs": proofs}
        r.save(pending, d)
        torch.cuda.empty_cache()


@torch.inference_mode()
def run(a):
    r.setup()
    dest = a.folder / (a.profile + ".json")
    pending = dest.with_suffix(".pending")
    ev.check(not pending.exists() and not dest.exists(), "Choose a fresh output")
    native = a.profile == "reference"
    refs = check.common.references(a, "lossless-plus" if native else a.profile)
    d = r.environment([retrieval_check.source(name) for name in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        control=ev.fingerprint(refs[0] if native else refs[1]),
        model_cache=refs[3],
        steps=check.STEPS,
        settings={} if native else check.settings(a.profile),
        corpus=accuracy.WIKI_SHA,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        families={},
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    stream = accuracy.corpus(tok)
    if native:
        model = r.b.load_model(a.root)
        study.equal(r.native_stamp(model, tok), refs[0]["traces"], "Native traces")
        originals(model, stream, d, pending)
        d["verified"] = ev.fingerprint(d)
        check.original(d, refs, True)
        r.save(pending, d)
        pending.rename(dest)
        return
    api, _, att, rms = dash.modules()
    if a.profile == "lossless-plus":
        model = api.load_lossless(a.root, dense="extended")
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        path = a.private / (a.profile + ".safetensors")
        study.equal(study.file_hash(path), refs[3], "Packed checkpoint")
        model = api.load_cache(a.root, path)
        api.prepare_(model)
    with api.decoder(model, att, rms=rms, **d["settings"]) as runner:
        for k in check.INPUTS:

            def save(data, key=k):
                d["families"][key] = data
                r.save(pending, d)

            measure(runner, k, stream, save)
            torch.cuda.empty_cache()
    d["verified"] = ev.fingerprint(d)
    check.audit(d, refs, a.profile, True)
    r.save(pending, d)
    pending.rename(dest)
    print("verified", a.profile, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.common.q.args(p)
    for name in ("root", "private", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=("reference", *check.PROFILES))
    p.set_defaults(git=True)
    run(p.parse_args())
