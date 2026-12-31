"""A loopback llama.cpp comparison with the exact Qwen4 chat prompt token IDs."""

import argparse
import hashlib
import json
import math
import os
import secrets
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import grading
import public_suite

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gb10-rmsnorm-gated"))
import quality as q
from transformers import AutoTokenizer

CPP = "84bfd4ac407f18f337ba0ec67afac53b8b383d81"
GGML = "3491e7cd686ae33d406931faf76db98fc6cb9c06"
DFLASH = "90c21e219ee542ceaf02bb5e55adaf34688e7c56"


def sha(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def encode(tok, prompt):
    return tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        enable_thinking=False,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )["input_ids"]


def identity(a):
    manifest = HERE / "fixtures/gguf.json"
    pinned = json.loads(manifest.read_text())
    ver = subprocess.check_output(
        [str(a.server), "--version"], stderr=subprocess.STDOUT, text=True
    )
    if CPP[:7] not in ver:
        raise ValueError("Rebuild the pinned llama.cpp version")
    suffix = "-00001-of-00003.gguf"
    if not a.model.name.endswith(suffix):
        raise ValueError("Expected the first of three GGUF shards")
    paths = [
        a.model.with_name(a.model.name[: -len(suffix)] + f"-{i:05d}-of-00003.gguf")
        for i in (1, 2, 3)
    ]
    if a.draft:
        paths.append(a.draft)
    for path in paths:
        expected = pinned[path.name]
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != expected["sha256"] or path.stat().st_size != expected["bytes"]:
            raise ValueError(f"GGUF digest changed for {path.name}")
        print("checked", path.name, flush=True)
    return {
        "inputs": [p.name for p in paths],
        "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "programs": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                Path(public_suite.__file__),
                Path(grading.__file__),
                Path(q.__file__),
                Path(q.b.__file__),
            ]
        },
        "server_version": [
            s for s in ver.splitlines() if s.startswith(("version:", "built with "))
        ],
        "server_sha256": hashlib.sha256(a.server.read_bytes()).hexdigest(),
        "model": q.b.MODEL,
        "revision": q.b.REVISION,
        "device": subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
        ).strip(),
    }


class Client:
    def __init__(self, addr, key):
        self.key = key
        self.addr = addr
        self.opener = build_opener(ProxyHandler({}))

    def call(self, route, args=None, timeout=600):
        data = None if args is None else json.dumps(args).encode()
        request = Request(
            self.addr + route,
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer " + self.key,
            },
        )
        return self.opener.open(request, timeout=timeout)

    def generate(self, ids, count, *, fixed=True):
        body = {
            "prompt": ids,
            "n_predict": count,
            "return_tokens": True,
            "cache_prompt": False,
            "ignore_eos": fixed,
            "temperature": 0.0,
            "seed": 741,
            "stream": False,
        }
        # Non-streaming returns *every* ID. Streaming SSE events in this build
        # can suppress incomplete UTF-8 fragments and omit their individual IDs.
        start = perf_counter_ns()
        with self.call("/completion", body) as res:
            final = json.load(res)
            tokens = final["tokens"]
        end = perf_counter_ns()
        if not final or final["truncated"] or final["tokens_evaluated"] != len(ids):
            raise RuntimeError("Missing final event or prompt truncation")
        t = final["timings"]
        if t["cache_n"] or t["prompt_n"] != len(ids):
            raise RuntimeError(f"Prompt mismatch: {len(ids)} {t}")
        record = {
            "output": tokens,
            "timings": t,
            "stop": final["stop_type"],
            "total_ms": (end - start) / 1e6,
        }
        if fixed and (len(tokens) != count or t["predicted_n"] != count):
            raise RuntimeError(
                f"Expected {count} generated tokens, got {len(tokens)}, {t}"
            )
        if (
            fixed
            and count > 1
            and not math.isclose(
                (count - 1) * 1000 / t["predicted_ms"],
                t["predicted_per_second"],
                rel_tol=1e-7,
            )
        ):
            raise RuntimeError("Unexpected server decode interval")
        record["prompt_ms"] = t["prompt_ms"]
        record["decode_tok_s"] = t["predicted_per_second"]
        return record


@contextmanager
def server(options, log):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    client = Client(f"http://127.0.0.1:{port}", secrets.token_urlsafe(32))
    with log.open("w") as target:
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("LLAMA_ARG_", "HF_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"))
        }
        env["LLAMA_API_KEY"] = client.key
        proc = subprocess.Popen(
            [*options, "--host", "127.0.0.1", "--port", str(port)],
            stdout=target,
            stderr=subprocess.STDOUT,
            env=env,
        )
        try:
            deadline = time.monotonic() + 360
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with client.call("/health", timeout=3) as r:
                        ready = json.load(r).get("status") == "ok"
                except (TimeoutError, HTTPError, URLError):
                    ready = False
                if ready:
                    yield client
                    return
                time.sleep(0.25)
            raise RuntimeError(f"llama-server did not start. See {log}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def command(a):
    opts = [
        str(a.server),
        "-m",
        str(a.model),
        "-ngl",
        "999",
        "-fa",
        "on",
        "-np",
        "1",
        "-c",
        "8192",
        "-b",
        "2048",
        "-ub",
        str(a.ubatch),
        "-cram",
        "0",
        "-t",
        "6",
        "-tb",
        "10",
        "-fit",
        "off",
        "--alias",
        "krew-qwen4",
        "--no-ui",
        "--no-mmproj",
        "-lzm",
        a.lazy,
    ]
    if a.draft:
        opts.extend(
            [
                "--spec-type",
                "draft-" + a.spec,
                "-md",
                str(a.draft),
                "--spec-draft-n-max",
                str(a.depth),
                "--spec-draft-ngl",
                "999",
                "--spec-draft-p-min",
                str(a.p_min),
            ]
        )
    return opts


def run(a, tok, client):
    inputs = {k: encode(tok, p) for k, p in q.b.PROMPTS.items()}
    cases = {}
    for name, ids in inputs.items():
        with client.call(
            "/tokenize",
            {
                "content": tok.decode(ids, skip_special_tokens=False),
                "add_special": False,
                "parse_special": True,
            },
        ) as f:
            matched = json.load(f)["tokens"] == ids
        if not matched or len(ids) != {"short": 49, "code": 847}[name]:
            raise ValueError("Unexpected KREW prompt encoding")
        cases[name] = {
            "prompt_tokens": len(ids),
            "ids_sha256": sha(ids),
            "tokenizer_roundtrip": matched,
            "samples": [],
        }
        print("input", name, len(ids), matched, flush=True)
    for i in range(-1, a.repeats):
        for name in list(inputs)[:: 1 if i % 2 == 0 else -1]:
            result = client.generate(inputs[name], a.tokens)
            print(
                name,
                i,
                result["output"][:5],
                round(result["prompt_ms"], 2),
                round(result["decode_tok_s"], 2),
                result["timings"],
                flush=True,
            )
            if i >= 0:
                cases[name]["samples"].append(result)
    return cases


def quality(client, tok, limit):
    letters = [tok.encode(c, add_special_tokens=False) for c in q.LETTERS]
    if any(len(xs) != 1 for xs in letters):
        raise ValueError("Expected one ID for each option")
    choices = dict(zip([xs[0] for xs in letters], q.LETTERS))
    result = {"kmmlu": [], "checks": [], "answers": []}
    for i, (subject, idx, prompt, gold) in enumerate(q.questions()):
        if i >= limit:
            break
        ids = encode(tok, prompt)
        response = client.generate(ids, 32, fixed=False)
        output = response["output"]
        token = output[0]
        answer = choices.get(token, "other")
        letter = grading.leading(tok.decode(output, skip_special_tokens=True))
        result["answers"].append(
            {
                "subject": subject,
                "row": idx,
                "output": output,
                "letter": letter,
                "correct": letter == gold,
                "eos": output[-1] in (248044, 248046),
            }
        )
        result["kmmlu"].append(
            {
                "subject": subject,
                "row": idx,
                "ids_sha256": sha(ids),
                "token_id": token,
                "token": answer,
                "correct": answer == gold,
            }
        )
        if (i + 1) % 50 == 0:
            print("choices", i + 1, flush=True)
    for i, (name, prompt, expected) in enumerate(q.exercises()):
        if i >= limit:
            break
        ids = encode(tok, prompt)
        response = client.generate(ids, 48, fixed=False)
        output = response["output"]
        text = tok.decode(output, skip_special_tokens=True)
        eos = response["stop"] == "eos" and output[-1] in (248044, 248046)
        result["checks"].append(
            {
                "task": name,
                "ids_sha256": sha(ids),
                "output": output,
                "eos": eos,
                "stop": response["stop"],
                "correct": eos and q.exact_array(text, expected),
            }
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--spec", choices=("mtp", "dflash2"))
    parser.add_argument("--depth", type=int, default=3)
    parser.add_argument("--p-min", type=float, default=0.0)
    parser.add_argument("--ubatch", type=int, default=512)
    parser.add_argument("--lazy", choices=("on", "off", "auto"), default="auto")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--quality", type=int, default=0)
    parser.add_argument("--public-suite", type=Path)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    a = parser.parse_args()
    if bool(a.spec) != bool(a.draft):
        parser.error("Specify both --spec and --draft")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    provenance = identity(a)
    opts = command(a)
    with server(opts, a.log) as client:
        cases = run(a, tok, client)
        record = {
            "flags": [Path(x).name if x.startswith("/") else x for x in opts],
            "cases": cases,
            "llama_cpp": CPP,
            "provenance": provenance,
            "ggml_org": GGML,
            "output_tokens": a.tokens,
        }

        def save():
            a.out.write_text(
                json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            )

        save()
        if a.quality:
            record["quality"] = quality(client, tok, a.quality)
            save()
        if a.public_suite:
            record["public"] = public_suite.run_suite(
                client.call, "krew-qwen4", a.public_suite, a.runs
            )
            save()


if __name__ == "__main__":
    main()
