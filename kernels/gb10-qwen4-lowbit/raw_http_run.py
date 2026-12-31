"""Full-model loopback measurement. Only committed tokens go to the HTTP stream."""

import argparse
import time
from pathlib import Path
from queue import SimpleQueue

import torch
from transformers import AutoTokenizer, BatchEncoding

import accelerated
import accuracy
import compact_mtp_run
import context_run
import dash_run as bench
import evidence as ev
import localai_check as peer
import localai_inputs as inputs
import localai_loopback as wire
import logit_stream
import raw_http_check as check
import record as r
import retrieval_check
import search_check
import spark_loopback
import study
from spark_http_run import Decode


def gpu(ids):
    return torch.tensor([ids], device="cuda", dtype=torch.long)


def serial(model, runner, work, band, *, native=False):
    # Repeated identical files at different concurrency share *only* the
    # independent control proof, never a live request or timed prefix.
    seen = {}
    result = {}
    for cell in check.members(band):
        for name in check.names(cell):
            result[name] = []
            for _, ids in work[name]:
                key = accuracy.digest(ids)
                if key not in seen:
                    data = gpu(ids)
                    obj = BatchEncoding(
                        {"input_ids": data, "attention_mask": torch.ones_like(data)}
                    )
                    evidence = bench.proof(model, runner, obj, inputs.LIMIT, native)
                    check.inspect_proof(evidence, len(ids))
                    seen[key] = evidence
                result[name].append(seen[key])
            print("serial", name, len(seen), flush=True)
    return result


def capture(model, runner, worker, rows):
    prompts = [gpu(ids) for _, ids in rows]
    if worker is None:
        (x,) = prompts
        obj = BatchEncoding({"input_ids": x, "attention_mask": torch.ones_like(x)})
        return [bench.proof(model, runner, obj, inputs.LIMIT, False)]
    sink = SimpleQueue()
    proof, events = logit_stream.proof(
        worker, prompts, inputs.LIMIT, token_stream=sink, emit_groups=True
    )
    streams = [[] for _ in prompts]
    while not sink.empty():
        i, t, last = sink.get_nowait()
        ev.check(
            type(i) is int and 0 <= i < len(prompts) and type(t) is int,
            "Unexpected committed token",
        )
        streams[i].append(t)
        ev.check(
            last is (len(streams[i]) == proof[i]["tokens"]), "Wrong token boundary"
        )
    for ids, q in zip(streams, proof, strict=True):
        ev.check(
            len(ids) == q["tokens"] and accuracy.digest(ids) == q["output"],
            "Different streamed proof",
        )
    study.equal(
        events,
        [[i, 0, q["tokens"] - 1] for i, q in enumerate(proof)],
        "Changed routing",
    )
    return proof


def send(runner, worker, ids, sink):
    if worker is None:
        (x,) = ids
        streamer = wire.Stream(sink, x.numel(), inputs.LIMIT, ev.EOS)
        seq, saved = runner.generate(x, inputs.LIMIT, streamer=streamer)
        ev.check(
            not saved and streamer.ended and seq == streamer.tokens,
            "Missing serial token",
        )
        return [seq]
    seq, saved = worker.generate_queue(
        ids, inputs.LIMIT, token_stream=sink, emit_groups=True
    )
    ev.check(not any(saved), "Timed logit recording")
    return seq


def request(tok, runner, worker, texts):
    # The target, HTTP handlers and text decoder never receive expected outputs.
    torch.cuda.synchronize()
    with wire.Burst(texts) as s:
        s.launch()
        raw = s.take(0)
        ids = [gpu(inputs.encode(tok.backend_tokenizer, t)) for t in raw]
        decode = Decode(tok, [x.numel() for x in ids])
        tokens = spark_loopback.deliver(
            s, 0, lambda sink: send(runner, worker, ids, sink), decode
        )
        run = s.join()
    torch.cuda.synchronize()
    ev.check(
        tokens == decode.tokens and len(decode.finished) == len(texts),
        "Incomplete generation",
    )
    for i, (client, seq, x) in enumerate(zip(run["clients"], tokens, ids, strict=True)):
        client.update(
            output=accuracy.digest(seq),
            input=accuracy.digest(x.flatten().tolist()),
            decoded=peer.sha(decode.text[i].encode()),
        )
    return run


def draft(a, api, rust, cfg):
    policy = cfg["draft"]
    if not policy:
        return None
    model = api.load_mtp(
        a.root,
        depth=cfg["depth"],
        adaptive=True,
        binary=rust,
        projection_bits=tuple(cfg["bits"]),
        **policy,
    )
    shape = compact_mtp_run.projection(model, policy["ko_prefix"])
    study.equal(shape, check.ctx.common.layout(None), "Unexpected MTP layout")
    ev.check(
        model.wide_suffix
        and model.rust_shortlist
        and model.thresholds is None
        and sum(isinstance(m, rust.DraftVector) for m in model.network.modules()) == 4,
        "Unexpected MTP policy",
    )
    return model


def exercise(a, d, work, expected, model, packages, tok):
    api, rust, att, rms = packages
    cfg = d["config"]
    proposer = draft(a, api, rust, cfg)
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
        if cfg["series"]:
            runner.enable_suffix(wide=True, series=True)
        d["prefill_bytes"] = runner.prefill_bytes
        ev.check(
            ev.fingerprint(r.runner_stamp(runner, tok)) == d["traces"],
            "Unexpected target trace",
        )
        workers = {}
        for cell in check.members(a.band):
            width = cell[0]
            if width not in workers:
                workers[width] = (
                    None
                    if width == 1
                    else runner.batch(width).set_prefill_group(cfg["group"])
                )
            d["graphs"].append(width)
            for name in check.names(cell):
                q = capture(model, runner, workers[width], work[name])
                study.equal(
                    q,
                    expected[name],
                    "Raw generation or final cache changed for " + name,
                )
                d["proof"][name] = q
                print("proof", name, max(z["tokens"] for z in q), flush=True)
        for arm, name in check.schedule(a.band):
            texts = [text for text, _ in work[name]]
            run = request(tok, runner, workers[len(texts)], texts)
            summary = check.burst(run, d["inputs"][name], d["proof"][name])
            d["runs"].append(run | {"name": name, "round": arm})
            print(
                "http",
                a.profile,
                arm,
                name,
                summary["tokens"],
                round(summary["aggregate_tps"], 3),
                round(summary["ttft_ms"], 1),
                flush=True,
            )
            time.sleep(0.2)


@torch.inference_mode()
def run(a):
    r.setup()
    a.git = True
    profile = a.profile
    a.folder.mkdir(exist_ok=True, parents=True)
    dest = a.folder / check.record_name(profile, a.band)
    pending = dest.with_suffix(".pending")
    ev.check(not pending.exists() and not dest.exists(), "Choose a fresh measurement")
    _, ctrl, cache = check.identity(a, profile)
    release = ev.read(a.release)
    work, meta = inputs.materialize(
        a.root / "tokenizer-compat/tokenizer.json", a.prompts, release
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    for items in work.values():
        for text, ids in items:
            ev.check(
                inputs.encode(tok.backend_tokenizer, text) == ids,
                "Wrong runtime tokenization",
            )
    ref = None
    if profile == check.DENSE:
        ref = ev.read(a.folder / check.record_name(check.NATIVE, a.band))
        check.validate(ref, a, check.NATIVE, a.band, release)
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCE)])
    d.update(
        profile=profile,
        band=a.band,
        release=peer.DIGEST,
        tokenizer=inputs.TOKENIZER,
        inputs=meta,
        cache=cache,
        traces=ev.fingerprint(ctrl["traces"]),
        config=check.config(profile, a.band),
        limit=inputs.LIMIT,
        baseline=ref["verified"] if ref else None,
        direct=None,
        proof={},
        graphs=[],
        runs=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    torch.cuda.reset_peak_memory_stats()
    if profile == check.NATIVE:
        model = r.b.load_model(a.root)
        study.equal(r.native_stamp(model, tok), ctrl["traces"], "Native startup trace")
        d["proof"] = serial(model, None, work, a.band, native=True)
    else:
        packages = bench.modules()
        api, _, att, rms = packages
        if profile == check.DENSE:
            model = context_run.staged_model(api, a.root)
            api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
            expected = ref["proof"]
        else:
            path = a.private / (profile + ".safetensors")
            ev.check(study.file_hash(path) == cache, "Wrong W3 weights")
            model = api.load_cache(a.root, path)
            api.prepare_(model, rust_w3=True)
            with api.decoder(
                model,
                att,
                rms=rms,
                router=True,
                accelerated=True,
                capacity=d["config"]["capacity"],
                retain_prefill=True,
            ) as runner:
                study.equal(
                    r.runner_stamp(runner, tok), ctrl["traces"], "Direct W3 startup"
                )
                d["direct"] = serial(model, runner, work, a.band)
            del runner
            accelerated.release()
            expected = d["direct"]
        exercise(a, d, work, expected, model, packages, tok)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(
        check.validate(ev.read(pending), a, profile, a.band, release, ref), flush=True
    )
    pending.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "private", "prompts", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    p.add_argument("--band", required=True, choices=check.BANDS)
    check.options(p)
    run(p.parse_args())
