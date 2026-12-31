"""Time single-user Qwen4 greedy requests on localhost, with a separate full-bit audit."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, BatchEncoding

import accelerated
import context_run
import dash_run
import public_original
import raw_http_run as raw
import receipt_http_check as check
import record as r
import retrieval_check
import search_check
import spark_loopback
import study
from receipt_http_check import ev, http, inputs, src


def request(tok, runner, text):
    torch.cuda.synchronize()
    with spark_loopback.Session([text], 1, check.LIMIT) as session:
        session.launch()
        (message,) = session.take(0)
        ev.check(message["role"] == "user", "Unexpected role")
        ids = inputs.generate_ids(tok, message["content"])
        x = raw.gpu(ids)
        decode = raw.Decode(tok, [len(ids)])
        tokens = spark_loopback.deliver(
            session, 0, lambda sink: raw.send(runner, None, [x], sink), decode
        )
        stamp = session.join()
    torch.cuda.synchronize()
    ev.check(
        tokens == decode.tokens and decode.finished == {0}, "Missing stream output"
    )
    stamp["clients"][0].update(
        input=ev.fingerprint(ids),
        output=ev.fingerprint(tokens[0]),
        decoded=inputs.digest(decode.text[0].encode()),
    )
    return stamp


def exercise(model, runner, tok, texts, d, arm, expected=None):
    audit = {}
    for k, text in texts.items():
        data = raw.gpu(inputs.generate_ids(tok, text))
        obj = BatchEncoding(
            {"input_ids": data, "attention_mask": torch.ones_like(data)}
        )
        audit[k] = dash_run.proof(model, runner, obj, check.LIMIT, arm == "native")
        http.inspect_proof(audit[k], data.numel())
    if expected:
        study.equal(audit, expected, "Different output, logits or cache")
    print("proof", arm, [q["tokens"] for q in audit.values()], flush=True)
    for item in d["inputs"]:
        k = item["name"]
        warm = request(tok, runner, texts[k])
        http.observe(warm["clients"][0], item, audit[k], warm["wall"])
    # Neither the HTTP response code nor model runtime is given a reference.
    runs = [
        [request(tok, runner, texts[k]) | {"name": k} for k in group]
        for group in check.SCHEDULE
    ]
    result = check.deliveries(runs, d["inputs"], audit)
    print(arm, result["all"], flush=True)
    d["measurements"][arm] = {"proof": audit, "runs": runs}


def accelerated_arm(a, packages, model, tok, texts, d, arm, expected):
    api, binary, att, rms = packages
    cfg = d["config"]
    proposer = raw.draft(a, api, binary, cfg) if arm == "mtp7" else None
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        accelerated=True,
        capacity=cfg["capacity"],
        draft=proposer,
        retain_prefill=True,
        **cfg["settings"],
    ) as runner:
        if proposer is not None:
            runner.enable_suffix(wide=True, series=True)
        ev.check(
            ev.fingerprint(r.runner_stamp(runner, tok)) == d["traces"],
            "Changed target startup",
        )
        exercise(model, runner, tok, texts, d, arm, expected)


@torch.inference_mode()
def run(a):
    r.setup()
    profile = a.profile
    dest = a.folder / (profile + ".json")
    pending = dest.with_suffix(".pending")
    ev.check(not pending.exists() and not dest.exists(), "Use fresh files")
    external = src.load(a.folder)
    _, target, cache = check.controls(a.inputs, True, profile)
    folder = a.root / "tokenizer-compat"
    tok = AutoTokenizer.from_pretrained(folder, local_files_only=True)
    corpus, metadata = inputs.manifest(a.public, tok, folder / "tokenizer.json")
    check.meta(metadata, external)
    texts = dict(zip(src.IDS, corpus, strict=True))
    ref = None
    if profile == http.DENSE:
        ref = ev.read(a.folder / (http.NATIVE + ".json"))
        check.check(ref, a.inputs, True, http.NATIVE, external)
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCE)])
    d.update(
        profile=profile,
        cache=cache,
        traces=ev.fingerprint(target["traces"]),
        config=check.config(profile),
        limit=check.LIMIT,
        tokenizer=inputs.localai_inputs.TOKENIZER,
        inputs=metadata,
        baseline=ref["verified"] if ref else None,
        receipt=src.PIN,
        measurements={},
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    torch.cuda.reset_peak_memory_stats()
    if profile == http.NATIVE:
        model = r.b.load_model(a.root)
        study.equal(r.native_stamp(model, tok), target["traces"], "Native startup")
        exercise(model, public_original.Original(model), tok, texts, d, "native")
    else:
        packages = dash_run.modules()
        api = packages[0]
        if profile == http.DENSE:
            model = context_run.staged_model(api, a.root)
            api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
            expected = ref["measurements"]["native"]["proof"]
        else:
            path = a.private / (profile + ".safetensors")
            ev.check(study.file_hash(path) == cache, "Different W3 cache")
            model = api.load_cache(a.root, path)
            api.prepare_(model, rust_w3=True)
            expected = None
        for arm in ("direct", "mtp7"):
            accelerated_arm(a, packages, model, tok, texts, d, arm, expected)
            accelerated.release()
            expected = d["measurements"][arm]["proof"]
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    check.check(ev.read(pending), a.inputs, True, profile, external, ref)
    pending.rename(dest)
    print("verified", d["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "public", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=http.PROFILES)
    run(p.parse_args())
