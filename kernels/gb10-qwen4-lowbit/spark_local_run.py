"""Use the code inputs locally without a server or any third-party benchmark code."""

import argparse
from contextlib import nullcontext
from pathlib import Path

import torch
from transformers import AutoTokenizer

import dash_run as dash
import evidence as ev
import gpuwerk32_run as other
import record as r
import retrieval_check
import search_check
import spark_local_check as check
import study


def prepare(a, refs):
    if a.profile == check.fidelity.REF:
        return r.b.load_model(a.root), nullcontext(None)
    api, _, att, rms = dash.modules()
    if a.profile == check.fidelity.EXACT:
        model = api.load_lossless(
            a.root, dense="extended", rust_pack=True, mapped_grams=True
        )
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        path = a.private / (a.profile + ".safetensors")
        study.equal(study.file_hash(path), refs[3], "Different packed weights")
        model = api.load_cache(a.root, path)
        api.prepare_(model, rust_w3=a.profile == "ring-mid")
    return model, api.decoder(model, att, rms=rms, **check.settings(a.profile))


def timed_one(runner, source, expected):
    result = dash.timed(runner, source, check.LIMIT, "reference", expected)
    n = result["tokens"]
    return {
        "events": [
            {
                "tokens": n,
                "slot": 0,
                "output": result["output"],
                "start_ns": 0,
                "first_ns": result["first_ns"],
                "last_ns": result["last_ns"],
                "first_step": 0,
                "last_step": n - 1,
            }
        ],
        "ns": result["total_ns"],
        "steps": n - 1,
    }


def serial(folder, profile, meta, work, model, runner, key):
    partial = folder / (profile + ".serial")
    tmp = partial.with_suffix(".writing")
    rows = []
    if partial.exists():
        saved = ev.read(partial)
        ev.check(
            saved["session"] == key
            and saved["digest"] == ev.fingerprint(saved["rows"])
            and len(saved["rows"]) <= len(work),
            "Different partial proofs",
        )
        rows = saved["rows"]
        for i, row in enumerate(rows):
            check.proof(meta[i], row)
    for i in range(len(rows), len(work)):
        row = dash.proof(model, runner, work[i], check.LIMIT, runner is None)
        check.proof(meta[i], row)
        rows.append(row)
        r.save(tmp, {"session": key, "digest": ev.fingerprint(rows), "rows": rows})
        tmp.replace(partial)
        if (i + 1) % 5 == 0:
            print("serial", profile, i + 1, sum(v["tokens"] for v in rows), flush=True)
    return rows


def measure(model, runner, work, rows):
    # First retain the logits and final caches outside the timing loop.
    # Discard full scores before starting any timed requests.
    result = []
    for n in check.LEVELS:
        worker = runner.batch(n).set_prefill_group(n) if n > 1 else None
        trials = []
        for width, t, i in check.waves():
            if n != width:
                continue
            if n == 1:
                out = [dash.proof(model, runner, work[i][0], check.LIMIT, False)]
                slots = [[0, 0, out[0]["tokens"] - 1]]
            else:
                out, slots = other.proof(
                    worker, [v.input_ids for v in work[i]], check.LIMIT
                )
            study.equal(out, rows[i], "Changed logits or cache at " + str((n, t)))
            trials.append(
                (i, {"width": n, "round": t, "group": n, "proof": out, "steps": slots})
            )
        for i, item in trials:
            timed = (
                timed_one(runner, work[i][0], rows[i][0])
                if n == 1
                else other.timed(worker, [v.input_ids for v in work[i]], check.LIMIT)
            )
            check.times(timed, rows[i])
            item["timed"] = timed
            result.append(item)
            print("batch", n, item["round"], timed["ns"], flush=True)
        del worker
    return result


@torch.inference_mode()
def run(a):
    r.setup()
    name = a.profile
    native = name == check.fidelity.REF
    dest = a.folder / (name + ".json")
    ev.check(not dest.exists(), "Choose a fresh directory")
    a.folder.mkdir(exist_ok=True, parents=True)
    refs = check.fidelity.reference(a, name)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    meta, inputs = check.encode(tok, a.repo)
    check.manifest(meta)
    if a.probe:
        ev.check(not native, "Probe the accelerated runner")
        model, decoder = prepare(a, refs)
        with decoder as runner:
            short = inputs[-8:]
            gold = [dash.proof(model, runner, v.to("cuda"), 8, False) for v in short]
            for n in (2, 4, 8):
                group = runner.batch(n).set_prefill_group(n)
                prepared = [v.input_ids for v in short[:n]]
                full, _ = other.proof(group, prepared, 8)
                study.equal(full, gold[:n], "Probe")
                check.times(other.timed(group, prepared, 8), gold[:n])
                print("probe", name, n, flush=True)
                del group
        return
    work = [v.to("cuda") for v in inputs]
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    ctrl = refs[0 if native else 1]["traces"]
    d.update(
        inputs=meta,
        profile=name,
        checkpoint=refs[3],
        control=ev.fingerprint(ctrl),
        prompts=check.s.PROMPTS,
        comparison=check.s.DEFAULT,
        rig=check.s.RIG,
        settings=check.settings(name),
        limit=check.LIMIT,
        effort="low",
        greedy=True,
        draft=False,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    model, decoder = prepare(a, refs)
    with decoder as runner:
        if not native:
            ev.check(
                runner.head is None and runner.predictor is None,
                "Need full output and no draft",
            )
        stamp = r.native_stamp(model, tok) if native else r.runner_stamp(runner, tok)
        study.equal(stamp, ctrl, "Serial verification traces")
        d["serial"] = serial(
            a.folder, name, meta, work, model, runner, ev.fingerprint(d)
        )
        if name == check.fidelity.EXACT:
            check.compare(d, ev.read(a.folder / "reference.json"))
        d["rounds"] = [] if native else measure(model, runner, work, d["serial"])
    d["verified"] = ev.fingerprint(d)
    print("verified", name, check.audit(d, name, refs, True), flush=True)
    pending = dest.with_suffix(".pending")
    r.save(pending, d)
    pending.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("private", type=Path)
    p.add_argument("repo", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    check.queue.args(p)
    p.add_argument("--probe", action="store_true")
    p.set_defaults(git=True)
    run(p.parse_args())
