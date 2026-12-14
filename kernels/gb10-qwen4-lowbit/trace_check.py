"""Check complete KMMLU and WikiText logit traces on a CPU-only machine."""

import argparse
import json
from pathlib import Path

import evidence as ev
import summarize


def environment(data, ref):
    for k in (
        "model",
        "revision",
        "gpu",
        "sm",
        "driver",
        "cuda",
        "torch",
        "torch_git",
        "transformers",
        "nvidia-cublas",
        "kernels",
        "triton",
        "seed",
        "python",
        "pyarrow",
    ):
        ev.check(data[k] == ref[k], f"Unpaired environment at {k}")
    ev.check(
        data["revision"] == ev.REVISION and data["gpu"] == "NVIDIA GB10",
        "Wrong model or GPU",
    )


def answers(rows, first, natural):
    ev.check(len(rows) == len(first) == len(natural) == 250, "Missing KMMLU rows")
    for a, b, c in zip(rows, first, natural, strict=True):
        key = (a["subject"], a["row"])
        ev.check(
            key == (b["subject"], b["row"]) == (c["subject"], c["row"]), "KMMLU order"
        )
        ev.sha(a["logits_sha256"])
        ev.sha(a["ids_sha256"])
        ev.check(a["ids_sha256"] == b["ids_sha256"], "Mismatched question")
        n = a["tokens"]
        ev.check(type(n) is int and 1 <= n <= 32, "Invalid length")
        ev.tokens(c["output"], n)
        ev.check(
            a["output_sha256"] == ev.fingerprint(c["output"]), "KMMLU output changed"
        )
        ev.check(c["output"][0] == b["token_id"], "First answer ID changed")
        if n == 1:
            ev.check(a["logits_sha256"] == b["logits_sha256"], "First logit changed")
    tokens = sum(a["tokens"] for a in rows)
    return {
        "cases": len(rows),
        "tokens": tokens,
        "logits": tokens * ev.V,
        "digest": ev.fingerprint(rows),
    }


def wiki(rows, score):
    ev.check(len(rows) == len(score["blocks"]) == 146, "Missing corpus blocks")
    for i, (a, b) in enumerate(zip(rows, score["blocks"], strict=True)):
        ev.check(a["block"] == b["block"] == i, "Wrong block order")
        ev.check(
            a["tokens"] == b["targets"] + 1 == min(2048, 297193 - i * 2048),
            "Wrong block size",
        )
        ev.sha(a["input_sha256"])
        ev.sha(a["bf16_sha256"])
    total = sum(a["tokens"] for a in rows)
    ev.check(total == score["total_tokens"] == 297193, "Missing positions")
    return {
        "blocks": len(rows),
        "tokens": total,
        "logits": ev.V * total,
        "digest": ev.fingerprint(rows),
    }


def collect(folder, records, check):
    base = ev.read(records / "reference.json")
    ev.validate(base, base)
    natural = ev.read(records / "lossless-plus-answers.json")
    ev.continuations(natural, ev.read(records / "lossless-plus.json"), natural)
    ans = ev.read(folder / "answer-traces/reference.json")
    blocks = ev.read(folder / "wiki-traces/reference.json")
    common = {"accuracy.py", "record.py", "benchmark_model.py"}
    for item, files in (
        (ans, common | {"answer_trace.py", "grading.py", "quality.py"}),
        (blocks, common | {"wiki_trace.py"}),
    ):
        environment(item, base)
        ev.check(item["profile"] == "reference", "Not native Transformers")
        ev.check(item["sources"].keys() == files, "Wrong source set")
        for name, expected in item["sources"].items():
            ev.sha(expected)
            if check:
                path = summarize.SOURCES.get(name, ev.HERE) / name
                ev.check(
                    summarize.digest(path.read_bytes()) == expected, f"Modified {name}"
                )
    first = base["quality"]["kmmlu"]
    ev.check(
        ans["prompts_sha256"] == ev.fingerprint(first)
        and ans["continuations_sha256"] == ev.fingerprint(natural["answers"]),
        "Unpaired answers",
    )
    ev.check(
        blocks["dtype"] == "torch.bfloat16"
        and blocks["corpus_sha256"] == ev.fingerprint(base["wiki"]),
        "Corpus mismatch",
    )
    stats = answers(ans["traces"], first, natural["answers"])
    w = wiki(blocks["blocks"], base["wiki"])
    ev.check(
        (stats["digest"], w["digest"]) == (ans["verified"], blocks["verified"]),
        "Unverified traces",
    )
    return {"answers": stats, "wiki": w}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=ev.OUT.parent)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--sources", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    report = a.folder / "trace-summary.json"
    result = collect(a.folder, a.records, a.sources)
    if a.write:
        report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(result == ev.read(report), "Stale trace summary")
    print(result)
