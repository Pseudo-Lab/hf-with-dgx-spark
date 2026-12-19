"""Run the separate fixed set in a pinned external engine. Keep raw IDs private.

Hibana and vLLM require only this script, engines.py and the offline
integer input file. The launcher supplies the same parameters as the
one-stream benchmarks. Answers are graded separately in the original
environment, which has the source data and the pinned tokenizer.
"""

import argparse
import hashlib
import json
import time
from contextlib import contextmanager
from pathlib import Path

import engines


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source():
    return {Path(f).name: sha(f) for f in (__file__, engines.__file__)}


def prepare(root):
    import community as c
    import evidence as ev
    import holdout

    tok = c.AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    inputs = []
    for kind, _, _, prompt, _ in holdout.questions(c.q):
        ids = c.encode(tok, prompt)
        limit = holdout.LIMITS[kind]
        ev.check(0 < len(ids) <= 2049 - limit, "Context overflow")
        inputs.append({"ids": ids, "ids_sha256": engines.digest(ids), "n": limit})
    ev.check(
        len(inputs) == 450
        and ev.fingerprint([x["ids_sha256"] for x in inputs]) == holdout.INPUT_SHA,
        "Unpaired prompts",
    )
    return inputs


@contextmanager
def call(a):
    if a.mode == "gguf":
        import community as c

        if a.draft and a.draft.name != "mtp-q8-head-q2.gguf":
            raise ValueError("Expected the measured MTP output projection")
        a.spec = "mtp" if a.draft else None
        a.depth = 3 if a.draft else 0
        a.p_min = 0.3 if a.draft else 0.0
        a.lazy = "off"
        a.ubatch = 2048
        source = c.identity(a)
        flags = c.command(a)
        setup = {
            "provenance": source,
            "flags": [Path(k).name if k.startswith("/") else k for k in flags],
        }
        with c.server(flags, a.log) as client:
            yield (
                ("gguf-head" if a.draft else "gguf-q4"),
                setup,
                lambda ids, n: client.generate(ids, n, fixed=False),
            )
        return
    fast = a.mode == "hibana-fast"
    if fast:
        engines.fast_profile(a.experts, a.recipe, a.depth)
    fn, settings = (
        engines.hibana(a.depth, a.draft, fast=fast)
        if a.mode in ("hibana", "hibana-fast")
        else engines.vllm_engine(a.depth, a.root, a.draft)
    )
    import torch

    if torch.cuda.get_device_name(0) != "NVIDIA GB10":
        raise RuntimeError("Expected the same GB10")
    yield (
        f"{settings['engine']}-{settings['depth']}",
        settings,
        lambda ids, n: fn(ids, n, False),
    )


def check(pair, row):
    ids = row["output"]
    if not (
        pair["ids_sha256"] == row["ids_sha256"] == engines.digest(pair["ids"])
        and 0 < len(ids) <= pair["n"]
        and all(type(x) is int and 0 <= x < 248320 for x in ids)
        and (len(ids) == pair["n"] or ids[-1] in engines.STOPS)
        and not set(ids[:-1]).intersection(engines.STOPS)
    ):
        raise ValueError("Unpaired input or truncated output")


def save(path, data):
    temporary = path.with_suffix(".part")
    engines.write(temporary, data)
    temporary.chmod(0o600)
    temporary.replace(path)


def generate(inputs, path, mode, settings, operation):
    if len(inputs) != 450:
        raise ValueError("Need all evaluation inputs")
    data = {
        "engine": mode,
        "setup": settings,
        "workload": engines.digest(inputs),
        "drivers": source(),
    }
    samples = []
    if path.exists():
        old = json.loads(path.read_text())
        if any(old[k] != v for k, v in data.items()):
            raise ValueError("Settings changed")
        samples = old["samples"]
        for i, row in enumerate(samples):
            check(inputs[i], row)
    data["samples"] = samples
    start = time.monotonic()
    for i, row in enumerate(inputs):
        if i < len(samples):
            continue
        result = operation(row["ids"], row["n"])
        item = {
            "ids_sha256": row["ids_sha256"],
            "output": result["output"],
            "total_ms": result["total_ms"],
        }
        check(row, item)
        samples.append(item)
        if (i + 1) % 10 == 0:
            save(path, data)
            print(mode, i + 1, round(time.monotonic() - start, 2), flush=True)
    print("completed", mode, len(samples))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("prepare", "gguf", "hibana", "hibana-fast", "vllm"))
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--depth", type=int, default=0)
    for key in (
        "input",
        "root",
        "server",
        "model",
        "draft",
        "log",
        "experts",
        "recipe",
    ):
        p.add_argument("--" + key, type=Path)
    args = p.parse_args()
    if args.mode == "prepare":
        save(args.out, prepare(args.root))
    else:
        workload = json.loads(args.input.read_text())
        with call(args) as setup:
            generate(workload, args.out, *setup)
