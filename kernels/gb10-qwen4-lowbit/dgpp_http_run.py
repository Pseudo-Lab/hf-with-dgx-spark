"""Measure eight loopback SSE streams and the same first user message alone."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path

import accuracy
import dgpp_http_check as check
import dgpp_slots_run as previous
import evidence as ev
import record as r
import retrieval_check
import search_check
import spark_loopback as loop
import study
import torch
from spark_http_run import Decode


class Single:
    def __init__(self, queue, length):
        self.queue = queue
        self.length = length
        self.count = -1
        self.done = False

    def put(self, row):
        if self.count == -1:
            ev.check(tuple(row.shape) == (1, self.length), "Wrong prompt")
            self.count = 0
            return
        self.count += 1
        ev.check(
            row.numel() == 1 and self.count <= check.N and not self.done,
            "Unexpected stream event",
        )
        self.queue.put((0, row.item(), self.count == check.N))

    def end(self):
        ev.check(self.count == check.N and not self.done, "Partial generation")
        self.done = True


def request(worker, runner, tok, strings, idx):
    keys = check.keys(idx)
    n = len(keys)
    with loop.Session([strings[k] for k in keys], n, check.N) as server:
        server.launch()
        messages = server.take(0)
        prompts = [
            tok.apply_chat_template(
                [msg],
                enable_thinking=False,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
            ).input_ids.to("cuda")
            for msg in messages
        ]
        decode = Decode(tok, [x.numel() for x in prompts])

        def send(q):
            if n == 1:
                stream = Single(q, prompts[0].numel())
                seq, parts = runner.generate(
                    prompts[0], check.N, fixed=True, streamer=stream
                )
                ev.check(stream.done and not parts, "Unexpected single output")
                seqs = [seq]
            else:
                seqs, parts = worker.generate_queue(
                    prompts, check.N, token_stream=q, emit_groups=True
                )
                ev.check(not any(parts), "Unexpected logit work")
            torch.cuda.synchronize()
            return seqs

        emitted = loop.deliver(server, 0, send, decode)
        run = server.join()

    ev.check(emitted == decode.tokens and len(decode.finished) == n, "Missing tokens")
    run.update(order=idx, slots=keys)
    if n > 1:
        run["commits"] = ["".join(map(str, row)) for row in worker.commits]
    for j, (client, seq, prompt) in enumerate(
        zip(run["clients"], emitted, prompts, strict=True)
    ):
        ev.check(
            len(seq) == check.N and not set(seq).intersection(ev.EOS), "Early stop"
        )
        client.update(
            input=ev.fingerprint(prompt.flatten().tolist()),
            output=accuracy.digest(seq),
            decoded=hashlib.sha256(decode.text[j].encode()).hexdigest(),
            full=ev.fingerprint(
                tok.decode(
                    seq, skip_special_tokens=False, clean_up_tokenization_spaces=False
                )
            ),
        )
    return run


def capture(worker, runner, tok, x, strings, d, old):
    common = previous.common
    solo = common.solo(
        runner, tok, check.slots.TARGET, x[check.slots.TARGET], spec=check.slots
    )
    ev.check(
        ev.fingerprint(solo) == ev.fingerprint(old["serial"][check.slots.TARGET]),
        "C1 MTP3 changed the serial trace",
    )
    d["c1"] = ev.fingerprint(solo)
    for j in (0, 1):
        replay = common.replay(worker, tok, x, check.keys(j), spec=check.slots)
        ev.check(
            ev.fingerprint(replay) == ev.fingerprint(old["runs"][j]),
            "C8 proof mismatch",
        )
        d["checked"].append(ev.fingerprint(replay))
    # Validate both HTTP paths before the alternating measurements.
    for idx in check.WARM + check.ORDER:
        sample = request(worker, runner, tok, strings, idx)
        stats = check.response(sample, idx, old)
        print(
            "HTTP",
            len(d["requests"]),
            idx,
            round(stats["tps"], 2),
            round(stats["first_ms"], 2),
            flush=True,
        )
        d["requests"].append(sample)


@torch.inference_mode()
def run(a, *, suite=check, collect=capture, before_draft=None):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    dest = a.folder / (a.profile + ".json")
    ev.check(not dest.exists(), "Use fresh output")
    old = suite.reference(a.inputs, a.profile, True)
    cfg = old["config"]
    tok, x = previous.prompts(a, cfg)
    strings = dict(
        zip(check.slots.REQUESTS, check.slots.peer.prompts(a.peer), strict=True)
    )
    d = r.environment([retrieval_check.source(k) for k in sorted(suite.SOURCE)])
    d.update(
        profile=a.profile,
        parent=old["verified"],
        config=cfg,
        checked=[],
        requests=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    api, binary, att, rms = previous.dash_run.modules()
    if a.profile == check.slots.DENSE:
        model = previous.context_run.staged_model(api, a.root)
        api.prepare_(model, rust_vector_experts=True, rust_vector_attn=True)
    else:
        path = a.private / (a.profile + ".safetensors")
        ev.check(study.file_hash(path) == old["weights"], "Different W3 cache")
        model = api.load_cache(a.root, path)
        api.prepare_(model, rust_w3=True)
    if before_draft is not None:
        before_draft(api, att, rms, model, tok, x, strings, d, old)
    draft = api.load_mtp(
        a.root,
        depth=cfg["depth"],
        adaptive=False,
        binary=binary,
        projection_bits=tuple(cfg["bits"]),
    )
    with (
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            capacity=cfg["capacity"],
            retain_prefill=True,
            draft=draft,
            **cfg["settings"],
        ) as runner,
        previous.common.nonstop(runner),
    ):
        ev.check(runner.head is None, "No logit screening")
        with api.front.observe(graph_only=True) as hits:
            worker = runner.concurrent_mtp(
                check.slots.WIDTH,
                shared_qo=cfg["shared_qo"],
                shared_routes=cfg["shared_routes"],
                bf16_tiles=cfg["bf16_tiles"],
                fixed=True,
            )
        d["graph"] = {
            "windows": worker.windows,
            "resident": runner.prefill_bytes,
            "calls": dict(Counter(hits)),
        }
        ev.check(d["graph"] == old["graph"], "Changed graph capture")
        collect(worker, runner, tok, x, strings, d, old)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    print(suite.audit(d, old, True), flush=True)
    r.save(dest, d)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "folder", "peer"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--profile", choices=check.PROFILES, required=True)
    run(ap.parse_args())
