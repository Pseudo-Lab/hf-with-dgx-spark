"""Compare against the public GPUwerk prompts without executing third-party code."""

import ast
import hashlib
import json
import time

SOURCE = "https://gpuwerk.com/assets/benchmarks/gb10-2026-12-06/bench.py.txt"
BENCH_SHA = "4a5dd2e7cd0340728092e3ec5fa438eed8c16f46bc4cb6a9e28c2537d3133cbb"


def prompts(source):
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != BENCH_SHA:
        raise ValueError("Public benchmark prompt file changed")
    for stmt in ast.parse(data).body:
        if (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == "PROMPTS"
        ):
            result = ast.literal_eval(stmt.value)
            if len(result) == 12 and all(isinstance(s, str) for _, s in result):
                return result
    raise ValueError("Expected 12 public prompts")


def request(call, model, content, limit):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": limit,
        "temperature": 0,
        "cache_prompt": False,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    timing = None
    first = None
    usage = None
    stop = None
    last = None
    start = time.perf_counter_ns()
    digest = hashlib.sha256()
    with call("/v1/chat/completions", body) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            msg = line[5:].strip()
            if not msg or msg == b"[DONE]":
                continue
            event = json.loads(msg)
            if "error" in event:
                raise RuntimeError(event["error"])
            timing = event.get("timings") or timing
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                stop = choice.get("finish_reason") or stop
                values = choice["delta"]
                chunks = [
                    values.get(k) for k in ("reasoning_content", "reasoning", "content")
                ]
                if any(chunks):
                    last = time.perf_counter_ns()
                    first = first or last
                    for chunk in chunks:
                        if chunk:
                            digest.update(chunk.encode())
    end = time.perf_counter_ns()
    if not usage or not first or last <= first or not stop:
        raise RuntimeError("Incomplete streamed response")
    if timing and timing.get("cache_n"):
        raise ValueError("Detected re-used prompt tokens")
    count = usage["completion_tokens"]
    if not 2 <= count <= limit:
        raise RuntimeError(f"Unexpected output length {count}")
    return {
        "prompt_tokens": usage["prompt_tokens"],
        "output_tokens": count,
        "ttft_ms": (first - start) / 1e6,
        "decode_tok_s": (count - 1) * 1e9 / (last - first),
        "total_ms": (end - start) / 1e6,
        "stop": stop,
        "text_sha256": digest.hexdigest(),
        "cache_n": timing.get("cache_n") if timing else None,
    }


def standard_inputs(source, runs):
    values = prompts(source)
    for repeat in range(1, runs + 1):
        for i, (kind, prompt) in enumerate(values):
            tag = f"c1r{repeat}n{i}"
            yield tag, kind, f"[request krew-{tag}]\n{prompt}"


def ids_sha(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def server_prompt(call, model, text):
    body = {"model": model, "messages": [{"role": "user", "content": text}]}
    with call("/apply-template", body) as response:
        content = json.load(response)["prompt"]
    opts = {"content": content, "add_special": False, "parse_special": True}
    with call("/tokenize", opts) as response:
        return json.load(response)["tokens"]


def run_suite(call, model, source, runs=2):
    inputs = list(standard_inputs(source, runs))
    # Audit the rendered prompt IDs outside the timing interval.
    tokens = {tag: server_prompt(call, model, text) for tag, _, text in inputs}
    for i in (1, 2):
        request(call, model, f"[request krew-w{i}]\nCount from one to fifty.", 128)
    result = []
    for tag, kind, text in inputs:
        row = request(call, model, text, 512)
        if row["prompt_tokens"] != len(tokens[tag]):
            raise ValueError("Prompt length changed after applying the template")
        row.update(
            tag=tag,
            kind=kind,
            input_sha256=hashlib.sha256(text.encode()).hexdigest(),
            ids_sha256=ids_sha(tokens[tag]),
        )
        result.append(row)
        print(
            tag,
            kind,
            row["output_tokens"],
            round(row["decode_tok_s"], 2),
            flush=True,
        )
    return {"source": SOURCE, "sha256": BENCH_SHA, "samples": result}
