"""Send one array at a time to the actual CLI. Keep only digests and timings."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from select import select
from time import monotonic, perf_counter_ns

import cohort_lines_check as c
import evidence as ev
import generate_cohort as cli
import record as rec
import retrieval_check
import search_check
import study
from transformers import AutoTokenizer

check = ev.check


def prepare(a, old):
    path = a.root / "tokenizer-compat"
    for k, name in (
        ("tokenizer", "tokenizer.json"),
        ("template", "chat_template.jinja"),
    ):
        check(study.file_hash(path / name) == old["config"][k], "Wrong tokenizer")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    slots = c.http.slots
    prompts = (
        dict(zip(slots.REQUESTS, slots.peer.prompts(a.peer), strict=True)) | c.EXTRA
    )
    if a.packed:
        prompts.update({k: v[0] for k, v in c.KOREAN.items()})
    for k, x in prompts.items():
        ids = tok.apply_chat_template(
            [{"role": "user", "content": x}],
            enable_thinking=False,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )["input_ids"]
        check(
            (len(ids), ev.fingerprint(ids))
            == tuple((c.MIXED if k in c.MIXED else c.INPUTS)[k]),
            "Chat tokens changed",
        )
    return tok, prompts


def receive(proc):
    end = monotonic() + 600
    out = bytearray()
    while out.count(b"\n") < 8:
        if not select([proc.stdout], [], [], max(0, end - monotonic()))[0]:
            raise TimeoutError("Worker did not flush its response")
        part = os.read(proc.stdout.fileno(), 65536)
        check(
            part and len(out) + len(part) <= 4 * 1024 * 1024,
            "Missing or oversized response",
        )
        out.extend(part)
    check(out.count(b"\n") == 8 and out.endswith(b"\n"), "Unmatched response")
    return out.split(b"\n")[:-1]


def decode(tok, raw, i, keys):
    answers = []
    for j, (line, k) in enumerate(zip(raw, keys, strict=True)):
        r = json.loads(line)
        values = r["ids"]
        n = len(values)
        ev.tokens(values, n)
        text = tok.decode(values, skip_special_tokens=True)
        check(
            r["batch"] == i
            and r["index"] == j
            and r["tokens"] == n
            and n > 0
            and r["text"] == text
            and not set(cli.EOS).intersection(values[:-1])
            and r["finish"] == ("stop" if values[-1] in cli.EOS else "length"),
            "Invalid JSONL reply",
        )
        answers.append(
            {
                "prompt_tokens": r["prompt_tokens"],
                "input": (c.MIXED if k in c.MIXED else c.INPUTS)[k][1],
                "tokens": n,
                "finish": r["finish"],
                "output": ev.fingerprint(values),
                "printed": ev.fingerprint(text),
                "text": ev.fingerprint(
                    tok.decode(
                        values,
                        skip_special_tokens=False,
                        clean_up_tokenization_spaces=False,
                    )
                ),
            }
        )
    return answers


def collect(cmd, prompts, log, packed):
    replies = []
    start = perf_counter_ns()
    with subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, cwd=ev.HERE
    ) as p:
        try:
            for i in range(len(c.PLAN)):
                keys = c.keys(i, packed)
                buf = (json.dumps([prompts[k] for k in keys]) + "\n").encode()
                t = perf_counter_ns() if i else start
                p.stdin.write(buf)
                p.stdin.flush()
                lines = receive(p)
                elapsed = perf_counter_ns() - t
                replies.append((keys, lines, elapsed))
                print("received", i, round(elapsed / 1e9, 3), flush=True)
            p.stdin.close()
            check(
                p.wait(timeout=120) == 0 and not p.stdout.read(), "Dirty CLI shutdown"
            )
        except BaseException:
            if p.poll() is None:
                p.kill()
            p.wait()
            log.seek(0)
            print(log.read().decode(errors="replace")[-1700:], file=sys.stderr)
            raise
    elapsed = perf_counter_ns() - start
    log.seek(0)
    summaries = [
        json.loads(x) for x in log if x.startswith(b"{") and b'"aggregate_tps"' in x
    ]
    return replies, summaries, elapsed


def run(a):
    rec.setup()
    k = a.profile
    a.folder.mkdir(exist_ok=True, parents=True)
    stem = k + ("-" + str(a.packed) if a.packed else "")
    dest = a.folder / (stem + ".json")
    check(not dest.exists(), "Use a new output file")
    extra = None
    if a.packed:
        old, *extra = c.controls(a.inputs, k, True)
    else:
        old = c.http.reference(a.inputs, k, True)
    sources = c.PACKED_SOURCE if a.packed else c.SOURCE
    d = rec.environment([retrieval_check.source(z) for z in sorted(sources)])
    if a.packed:
        d["mixed_parents"] = extra[-1]
    d.update(
        profile=k,
        options=c.options(k, a.packed),
        parent=old["verified"],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        weights=ev.REVISION,
        batches=[],
    )
    tok, prompts = prepare(a, old)
    cmd = [
        sys.executable,
        "-Bu",
        "generate_cohort.py",
        str(a.root.resolve()),
        *d["options"],
    ]
    if k != c.DENSE:
        cache = a.private / (k + ".safetensors")
        d["weights"] = study.file_hash(cache)
        check(d["weights"] == old["weights"], "Wrong W3 cache")
        cmd.append(str(cache.resolve()))
    with tempfile.TemporaryFile() as log:
        replies, summaries, d["process_ns"] = collect(cmd, prompts, log, a.packed)
    for i, ((keys, raw, ns), s) in enumerate(zip(replies, summaries, strict=True)):
        d["batches"].append(
            {
                "summary": s,
                "keys": keys,
                "wall_ns": ns,
                "answers": decode(tok, raw, i, keys),
            }
        )
    d["verified"] = ev.fingerprint(d)
    print(c.audit(d, old, True, packed=a.packed, extra=extra))
    with dest.open("x") as f:
        json.dump(d, f, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "private", "inputs", "folder", "peer"):
        p.add_argument(key, type=Path)
    p.add_argument("--profile", required=True, choices=c.http.PROFILES)
    p.add_argument("--packed", type=int, choices=(4, 8), default=0)
    run(p.parse_args())
