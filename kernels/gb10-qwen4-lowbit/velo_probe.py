"""Isolated, single-request checks of veloGB10 v0.8.6. Standard library only.

Do not include server logs, inputs, text responses or token strings in a PR.
The stream exposes one decoded string per Tok event, not the token ID.
"""

import argparse
import contextlib
import hashlib
import json
import os
import subprocess
import time
import urllib.request
from pathlib import Path

BUILD = "gb10_inference v0.8.6 (veloGB10) — commit 03c7d030, kernel build 0861605f6e0412ec, source build 33fee37642ea3567"
EXE_SHA = "a43412abc07707e94e9d6830fa52fa0a955db8b9bff289625c400401b8141f71"
EXECUTABLE = Path("/app/gb10_inference")
ROOT = "http://127.0.0.1:9000"
VARIANTS = {
    "bf16": ("original", "none"),
    "bf16-mtp": ("original", "mtp"),
    "bf16-warp": ("original", "dwarp"),
    "v335-warp": ("VeloQ1-3.35bpw", "dwarp"),
    "v226-warp": ("VeloQ1-2.26bpw", "dwarp"),
}
REVISION = {
    "original": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
    "VeloQ1-3.35bpw": "c35810c81c36c8658f866e549a5edd89aeb95476",
    "VeloQ1-2.26bpw": "1141744448979d972d2bb8de22a61e45884641d9",
    "DotH-DWarp-v2-NVFP4": "0bbd8044c0b10c7120feaacda4921dde04cdf2cb",
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def config(name):
    trunk, pred = VARIANTS[name]
    args = [
        "--no-update-check",
        "--server",
        "--model-name",
        "qwen4-gb10",
        "--port",
        "9000",
        "--model-dir",
        "/weights/" + trunk,
        "--max-batch",
        "1",
        "--max-seq-len",
        "8192",
        "--prefix-cache",
        "off",
    ]
    files = [trunk]
    if trunk == "original":
        args += ["--ple-offload", "ssd", "--dense-dtype", "bf16", "--kv-cache", "bf16"]
    else:
        args += ["--dense-dtype", "auto", "--kv-cache", "k8v4"]
    if pred == "dwarp":
        files.append("DotH-DWarp-v2-NVFP4")
        args += ["--spec-source", "dwarp", "--draft-dir", "/weights/" + files[-1]]
    else:
        args += ["--mtp", "on" if pred == "mtp" else "off"]
    return {
        "version": BUILD,
        "binary": EXE_SHA,
        "flags": args,
        "weights": {f: REVISION[f] for f in files},
    }


@contextlib.contextmanager
def service(settings, log):
    if (
        sha(EXECUTABLE) != EXE_SHA
        or subprocess.check_output([str(EXECUTABLE), "--version"], text=True).strip()
        != BUILD
    ):
        raise RuntimeError("Unexpected runtime build")
    with log.open("wb") as stream:
        child = subprocess.Popen(
            [str(EXECUTABLE), *settings["flags"]],
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        try:
            start = time.monotonic()
            while child.poll() is None and time.monotonic() - start < 450:
                try:
                    with urllib.request.urlopen(
                        ROOT + "/health", timeout=5
                    ) as response:
                        if response.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(0.5)
            else:
                raise RuntimeError(f"Server failed to become healthy ({child.poll()})")
            print("ready", round(time.monotonic() - start, 2), flush=True)
            yield
        finally:
            if child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait()


def request(row, *, streaming, fixed=False):
    ids = row["ids"]
    if fingerprint(ids) != row["ids_sha256"]:
        raise ValueError("Prompt changed")
    n = row["n"]
    spec = {
        "model": "qwen4-gb10",
        "prompt": ids,
        "max_tokens": n,
        "temperature": 0,
        "top_p": 1,
        "min_tokens": n if fixed else 0,
        "ignore_eos": fixed,
        "stream": streaming,
        "seed": 741,
    }
    if streaming:
        spec["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        ROOT + "/v1/completions",
        data=json.dumps(spec).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter_ns()
    tokens = []
    reason = usage = None
    with urllib.request.urlopen(req, timeout=480) as response:
        if streaming:
            done = False
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                raw = line[5:].strip()
                if raw == b"[DONE]":
                    done = True
                    break
                msg = json.loads(raw)
                if "error" in msg:
                    raise RuntimeError("Server stream error")
                usage = msg.get("usage") or usage
                for value in msg.get("choices", []):
                    if value.get("finish_reason") is not None:
                        reason = value["finish_reason"]
                    else:
                        latest = time.perf_counter_ns()
                        if not tokens:
                            first = latest
                        tokens.append(value["text"])
            if not done:
                raise ValueError("Missing end of stream")
        else:
            data = json.load(response)
            usage = data["usage"]
            reason = data["choices"][0]["finish_reason"]
            text = data["choices"][0]["text"]
    end = time.perf_counter_ns()
    if (
        not usage
        or usage["prompt_tokens"] != len(ids)
        or (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) != 0
    ):
        raise ValueError(f"Prompt accounting mismatch: {usage}")
    count = usage["completion_tokens"]
    if not (
        (1 <= count <= n or (count == 0 and reason == "stop" and not streaming))
        and reason in ("stop", "length")
        and (not fixed or count == n)
        and (count == n or reason == "stop")
    ):
        raise RuntimeError(f"Generation ended unexpectedly {count}/{n} {reason}")
    result = {k: v for k, v in row.items() if k not in ("ids", "n")}
    result.update(
        prompt_tokens=len(ids),
        output_tokens=count,
        stop=reason,
        total_ms=(end - t0) * 1e-6,
    )
    if streaming:
        if len(tokens) != count or count < 2 or latest <= first:
            raise ValueError("Invalid streaming count")
        result.update(
            ttft_ms=(first - t0) * 1e-6,
            decode_tok_s=(count - 1) * 1e9 / (latest - first),
            pieces_sha256=fingerprint(tokens),
            pieces=tokens,
        )
    else:
        result.update(text_sha256=fingerprint(text), text=text)
    return result


def measure(name, inputs, destination, smoke):
    settings = config(name)
    data = {
        "variant": name,
        "config": settings,
        "workload": fingerprint(inputs),
        "smoke": smoke,
        "runner_sha256": sha(Path(__file__)),
        "cases": {},
        "complete_text": {},
        "quality": {},
    }
    with service(settings, destination.with_suffix(".log")):
        for k, row in inputs["cases"].items():
            data["cases"][k] = []
            for attempt in range(-1, 1 if smoke else 3):
                obs = request(row, streaming=True, fixed=True)
                if attempt >= 0:
                    data["cases"][k].append(obs)
                print("fixed", k, attempt, round(obs["decode_tok_s"], 2), flush=True)
        # UTF-8 byte fragments can become replacement characters in SSE.
        # Issue separate untimed requests for whole-text comparisons.
        for k, row in inputs["cases"].items():
            data["complete_text"][k] = request(row, streaming=False, fixed=True)
        for section in ("kmmlu", "checks"):
            answers = []
            for row in inputs[section][: (2 if smoke else None)]:
                answers.append(request(row, streaming=False))
                if len(answers) % 50 == 0:
                    print(section, len(answers), flush=True)
            data["quality"][section] = answers
        samples = []
        for row in inputs["public"]["samples"][: (1 if smoke else None)]:
            obs = request(row, streaming=True)
            print(
                "public",
                row["tag"],
                obs["output_tokens"],
                round(obs["decode_tok_s"], 2),
                flush=True,
            )
            samples.append(obs)
        data["public"] = {**inputs["public"], "samples": samples}
        quick = {}
        for k, row in inputs["quick"]["cases"].items():
            quick[k] = []
            for j in range(1 if smoke else 3):
                obs = request(row, streaming=True)
                quick[k].append(obs)
                print(
                    "quick",
                    k,
                    j,
                    obs["output_tokens"],
                    round(obs["decode_tok_s"], 2),
                    flush=True,
                )
        data["quick"] = {**inputs["quick"], "cases": quick}
    destination.write_text(json.dumps(data, allow_nan=False))
    print("completed", name, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("name", choices=VARIANTS)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    os.umask(0o077)
    suffix = "-smoke" if args.smoke else ""
    measure(
        args.name,
        json.loads(Path("/inputs.json").read_text()),
        Path("/out") / (args.name + suffix + ".json"),
        args.smoke,
    )
