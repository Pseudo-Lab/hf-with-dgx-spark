"""Time locally served GPUwerk-style HTTP requests and verify every delivered stream."""

import argparse
import hashlib
from pathlib import Path
from queue import SimpleQueue

import torch
from tokenizers.decoders import DecodeStream
from transformers import AutoTokenizer

import accuracy
import dash_run as dash
import evidence as ev
import gpuwerk32_check as workload
import gpuwerk32_run as replay
import logit_stream
import record as r
import retrieval_check
import search_check
import spark_http_check as check
import spark_loopback as loop
import study
import vocab32_run as run32


class Decode:
    def __init__(self, tokenizer, lengths):
        self.backend = tokenizer.backend_tokenizer
        self.lengths = lengths
        self.streams = [DecodeStream(skip_special_tokens=True) for _ in lengths]
        self.tokens = [[] for _ in lengths]
        self.text = ["" for _ in lengths]
        self.finished = set()

    def __call__(self, i, token, last):
        ev.check(i not in self.finished, "Late token")
        self.tokens[i].append(token)
        text = self.streams[i].step(self.backend, token)
        chunks = []
        if text:
            chunks.append(text)
            self.text[i] += text
        if not last:
            return chunks, None
        self.finished.add(i)
        # Handle a final incomplete byte sequence from a length cut. Never
        # retract text the client has already seen.
        whole = self.backend.decode(self.tokens[i], skip_special_tokens=True)
        ev.check(whole.startswith(self.text[i]), "Unstable incremental text")
        chunks.append(whole[len(self.text[i]) :])
        self.text[i] = whole
        finish = "stop" if token in ev.EOS else "length"
        return chunks, (self.lengths[i], len(self.tokens[i]), finish)


def proof(worker, api, prompts, expected, *, joined=False, chunks=False):
    sink = SimpleQueue()
    with api.front.observe() as calls:
        rows, schedule = logit_stream.proof(
            worker, prompts, check.LIMIT, token_stream=sink, emit_groups=True
        )
    run32.clean(worker)
    ids = [[] for _ in prompts]
    last = [None] * len(prompts)
    while not sink.empty():
        i, t, done = sink.get_nowait()
        ev.check(last[i] is None and type(done) is bool, "Late or invalid streamed ID")
        ids[i].append(t)
        if done:
            last[i] = len(ids[i])
    for i, (z, p) in enumerate(zip(ids, expected, strict=True)):
        check.emitted(i, z, p)
    item = {
        "results": rows,
        "schedule": schedule,
        "heads": calls.count("shared_prompt_head"),
        "plans": calls.count("prompt_plan"),
        "stream": [accuracy.digest(z) for z in ids],
        "last": last,
    }
    if joined:
        item["shared"] = {name: calls.count(name) for name in check.prompts(chunks)}
        check.verify_prompts(item["shared"], chunks)
    check.study.wide32.proof(expected, item)
    return item


def send(worker, ids, stream):
    result, rows = worker.generate_queue(
        ids, check.LIMIT, token_stream=stream, emit_groups=True
    )
    torch.cuda.synchronize()
    run32.clean(worker)
    ev.check(not any(rows), "Unexpected retained logits")
    return result


def http(worker, tok, texts, meta, gold):
    recordings = []
    with loop.Session(texts, check.WIDTH, check.LIMIT) as s:
        s.launch()
        for start in (0, check.WIDTH):
            messages = s.take(start)
            # Render and transfer prompts inside the HTTP wall time.
            ids = [
                tok.apply_chat_template(
                    [x],
                    tokenize=True,
                    return_dict=True,
                    add_generation_prompt=True,
                    return_tensors="pt",
                ).input_ids.to("cuda")
                for x in messages
            ]
            decode = Decode(tok, [x.numel() for x in ids])
            emitted = loop.deliver(
                s, start, lambda q, inputs=ids: send(worker, inputs, q), decode
            )
            recordings.append((ids, emitted, decode))
        run = s.join()

    # No expected output is provided to the decoder or HTTP handlers.
    # Audit only after all responses have arrived and the timer has stopped.
    for start, (prompt, tokens, decode) in zip(
        (0, check.WIDTH), recordings, strict=True
    ):
        ev.check(
            tokens == decode.tokens and len(decode.finished) == check.WIDTH,
            "Partial response",
        )
        for i, (x, seq) in enumerate(zip(prompt, tokens, strict=True)):
            pos = start + i
            check.emitted(pos, seq, gold[pos])
            row = run["clients"][pos]
            row.update(
                output=accuracy.digest(seq),
                input=accuracy.digest(x.flatten().tolist()),
                decoded=hashlib.sha256(decode.text[i].encode()).hexdigest(),
            )
    check.transport(run, meta, gold)
    return run


def exercise(api, runner, tok, all_text, work, meta, wide, d):
    if d["winner"] in check.SHARED:
        import generate
        import rust_qsa_run

        short = d["winner"] in check.CHUNKED
        rust = d["winner"] in (check.JOINED[1], check.CHUNKED[1])
        worker, graph = rust_qsa_run.capture(api, runner, rust, pack_exponents=True)
        graph["join"] = 8
        worker = generate.w3_prefill(worker, graph["join"], chunks=short)
        ev.check(
            worker._prompt_projections.cuts
            and worker._prompt_projections.chunks is short
            and not worker._prompt_projections.exact
            and worker.prefill_group == 8,
            "Missing W3 prompt sharing",
        )
        d["graph"] = graph
        check.joined_graph(graph, rust)
    elif d["winner"] == check.FUSED:
        import row_norm_run

        worker, d["graph"] = row_norm_run.capture(api, runner, True)
        check.fused_graph(d["graph"])
    else:
        vector, tiles = check.study.switches(d["winner"])
        worker, d["graph"] = run32.capture(
            api,
            runner,
            check.study.wide32.settings("p8-wide"),
            vector=vector,
            tiles=tiles,
            record_routes=True,
        )
        check.study.validate_gather(d["graph"]["gather_grid"], tiles)
    print("selected", d["winner"], flush=True)
    prompts = [x.input_ids for x in work]
    gold = [v for g in wide["runs"] for v in g["serial"]]
    for i in range(0, check.N, check.WIDTH):
        span = slice(i, i + check.WIDTH)
        d["proofs"].append(
            proof(
                worker,
                api,
                prompts[span],
                gold[span],
                joined=d["winner"] in check.SHARED,
                chunks=d["winner"] in check.CHUNKED,
            )
        )
        print("proof", i + check.WIDTH, flush=True)
    for kind, num in check.ORDER:
        start = (num - 1) * check.WIDTH * 2
        if kind == "direct":
            groups = []
            for i in (start, start + check.WIDTH):
                span = slice(i, i + check.WIDTH)
                row = replay.timed(worker, prompts[span], check.LIMIT, sync=True)
                run32.clean(worker)
                check.study.wide32.timing(gold[span], row)
                groups.append(row)
            output = {"groups": groups}
            elapsed = sum(x["ns"] for x in groups)
        else:
            span = slice(start, start + check.WIDTH * 2)
            output = http(worker, tok, all_text[span], meta[span], gold[span])
            elapsed = output["wall"]
        d["runs"].append(output | {"kind": kind, "run": num})
        print("timed", kind, num, elapsed, flush=True)


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    dest = a.folder / "result.json"
    pending = dest.with_suffix(".pending")
    ev.check(not dest.exists() and not pending.exists(), "Use a fresh directory")
    source = check.inputs(a)
    refs, wide, sweep, chosen = source
    path = a.private / (workload.PROFILE + ".safetensors")
    ev.check(study.file_hash(path) == refs[3], "Wrong W3 cache")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    work, meta = replay.render(tok, a.suite, cuda=True)
    study.equal(meta, wide["inputs"], "Different public requests")
    texts = [p[3] for p in workload.requests(a.suite)]
    settings = check.study.wide32.preset.ab.local.settings(workload.PROFILE)
    d = r.named_environment(
        {n: retrieval_check.source(n) for n in sorted(check.sources(chosen))}
    )
    d.update(
        references=[wide["verified"], sweep["verified"]],
        cache=refs[3],
        settings=settings,
        winner=chosen,
        proofs=[],
        runs=[],
        transport={
            "host": "loopback",
            "clients": 32,
            "requests": 64,
            "limit": 512,
            "group": 8,
            "emit": True,
        },
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    api, _, att, rms = dash.modules()
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    with api.decoder(model, att, rms=rms, **settings) as runner:
        ev.check(
            runner.head is None and runner.predictor is None, "No draft or screening"
        )
        stamp = r.runner_stamp(runner, tok)
        study.equal(stamp, refs[1]["traces"], "Serial control mismatch")
        d["traces"] = ev.fingerprint(stamp)
        exercise(api, runner, tok, texts, work, meta, wide, d)
        d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(check.audit(ev.read(pending), source, True), flush=True)
    pending.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for k in ("root", "private", "suite", "folder"):
        p.add_argument(k, type=Path)
    p.set_defaults(git=True)
    run(p.parse_args())
