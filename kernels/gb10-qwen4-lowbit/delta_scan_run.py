"""Compare the ordered Rust and Triton DeltaNet scans within one resident Qwen4."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, BatchEncoding

import accuracy
import dash_run as dash
import delta_scan_check as check
import evidence as ev
import expert_rows_run as rows
import record as r
import retrieval_check
import search_check
import study


def source(stream, key):
    start, digest = check.INPUTS[key]
    ids = stream[start : start + int(key)]
    ev.check(
        len(ids) == int(key) and ev.fingerprint(ids) == digest,
        "Different WikiText input",
    )
    return torch.tensor([ids], device="cuda", dtype=torch.int64)


def original(model, x, key):
    source = BatchEncoding({"input_ids": x, "attention_mask": torch.ones_like(x)})
    ids, raw, scores, cache = r.native(
        model, source, check.rows.STEPS, fixed=True, inspect=True
    )
    ev.check(
        scores.argmax(-1).tolist() == ids and bool(torch.isfinite(raw).all()),
        "Bad native outputs",
    )
    length = x.size(1) + check.rows.STEPS - 1
    proof = {
        "ids": r.digest(ids),
        "logits": r.checksum(raw),
        "scores": r.checksum(scores),
        "shape": list(raw.shape),
        "cache": r.cache_stamp(r.cached(cache), length),
    }

    check.rows.proof(proof, int(key))
    print("native", key, flush=True)
    return {"input": check.INPUTS[key], "proof": proof}


def measure(runner, att, x, key):
    for use in (False, True):
        with att.rust_scan(use) as calls:
            runner._front(x)
        ev.check(calls == ({"delta_scan": 30} if use else {}), "Unexpected warmup path")
    records = []
    for arm in check.ORDER:
        with att.rust_scan(arm == "B") as calls:
            row = rows.generate(runner, x, None, key)
        row.update(arm=arm, calls=dict(calls))
        ev.check(
            calls == ({"delta_scan": 30} if arm == "B" else {}), "Missing scan launches"
        )
        if records:
            ev.check(row["proof"] == records[0]["proof"], "Generation changed")
        records.append(row)
        print(
            key,
            arm,
            round(row["first_ns"] / 1e6, 3),
            round(row["total_ns"] / 1e6, 3),
            flush=True,
        )
    check.trial(int(key), records)
    return {"input": check.INPUTS[key], "runs": records}


def synthetic(n):
    c = (n + 63) // 64
    gen = torch.Generator(device="cuda").manual_seed(741 + n)

    def random(*shape):
        return torch.randn(
            1, 32, *shape, device="cuda", dtype=torch.float32, generator=gen
        )

    q, k = (random(c, 64, 128) * 0.016 for _ in range(2))
    a = random(c, 128, 64).transpose(-1, -2) * 0.016
    v = random(c, 128, 64).transpose(-1, -2) * 0.25
    g = random(c, 64, 64) * 0.016
    return q, k, a, v, g, random(c).sigmoid(), random(128, 128), n


def micro(att, n):
    stream = torch.cuda.Stream()
    scan = att.chunk_scan
    width = check.width(n)
    data = {
        "length": n,
        "order": check.MICRO,
        "batch": width,
        "digests": {},
        "elapsed_ms": [],
    }
    graphs = {}
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        args = synthetic(n)
        ev.check(scan.eligible(*args), "Unsupported synthetic input")
        direct = att.integration.prefill._loop(*args)
        data["elements"] = [x.numel() for x in direct]
        data["digests"]["loop"] = list(map(r.checksum, direct))
        for k, name in (("A", "triton"), ("B", "rust")):
            with att.rust_scan(k == "B"):
                for _ in range(2):
                    scan.dispatch(*args)
            graph = torch.cuda.CUDAGraph()
            with (
                att.rust_scan(k == "B") as seen,
                torch.cuda.graph(graph, stream=stream),
            ):
                for _ in range(width):
                    actual = scan.dispatch(*args)
            if k == "B":
                data["calls"] = dict(seen)
            graph.replay()
            for ref, y in zip(direct, actual, strict=True):
                ev.check(torch.equal(r.bits(ref), r.bits(y)), "Different scan output")
            data["digests"][name] = list(map(r.checksum, actual))
            graphs[k] = (graph, actual)
        for k in check.MICRO:
            first = torch.cuda.Event(enable_timing=True)
            last = torch.cuda.Event(enable_timing=True)
            first.record()
            graphs[k][0].replay()
            last.record()
            last.synchronize()
            data["elapsed_ms"].append(first.elapsed_time(last))
    torch.cuda.current_stream().wait_stream(stream)
    result = check.operator(n, data)
    print("micro", n, result["ratio"], result["wins"], flush=True)
    return data


@torch.inference_mode()
def run(a):
    r.setup()
    dest = a.folder / (a.profile + ".json")
    pending = dest.with_suffix(".pending")
    ev.check(not pending.exists() and not dest.exists(), "Choose a fresh output")
    native = a.profile == "reference"
    refs = check.COMMON.references(a, "lossless-plus" if native else a.profile)
    d = r.environment([retrieval_check.source(name) for name in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        control=ev.fingerprint(refs[0] if native else refs[1]),
        model_cache=refs[3],
        steps=check.rows.STEPS,
        settings={} if native else check.rows.settings(a.profile),
        corpus=accuracy.WIKI_SHA,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        cases={},
        micro={},
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    stream = accuracy.corpus(tok)
    if native:
        model = r.b.load_model(a.root)
        study.equal(r.native_stamp(model, tok), refs[0]["traces"], "Native traces")
        for key in check.INPUTS:
            d["cases"][key] = original(model, source(stream, key), key)
            r.save(pending, d)
            torch.cuda.empty_cache()
        d["verified"] = ev.fingerprint(d)
        check.audit(d, refs, a.profile, True)
        r.save(pending, d)
        pending.rename(dest)
        return
    api, _, att, rms = dash.modules()
    if a.profile == "channel4":
        for k in check.INPUTS:
            d["micro"][k] = micro(att, int(k))
            torch.cuda.empty_cache()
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
            d["cases"][k] = measure(runner, att, source(stream, k), k)
            r.save(pending, d)
            torch.cuda.empty_cache()
    d["verified"] = ev.fingerprint(d)
    check.audit(d, refs, a.profile, True)
    r.save(pending, d)
    pending.rename(dest)
    print("verified", a.profile, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.COMMON.q.args(p)
    for name in ("root", "private", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=("reference", *check.PROFILES))
    p.set_defaults(git=True)
    run(p.parse_args())
