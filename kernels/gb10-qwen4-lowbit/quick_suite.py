"""Two fixed greedy text tasks from the Spark quick benchmark.

Only take literal prompts from the hash-checked source. Do not import it or run
its deployment, network, evaluation or image-generation code.
"""

import ast
import hashlib
from statistics import median

import evidence as ev

SOURCE = "https://github.com/prestonlogan/Qwen4-35B-Single-DGX-Spark/blob/5509c884b65fa7b12868db143a758c9ba4d4b0eb/bench/bench_quick.py"
DIGEST = "2e5ea0783fbc3ea40ecb60b2ae4703405a4c68e1088acb3532433b7fcea90fb0"
INPUTS = {
    "prose": (
        53,
        "6992337559b0a5eb8067cf333572894100f72ea20984289f335fd853df1ca440",
        "a26d2c0907b7306852e81e756f1b8812d77131fb40e98d5067b18cdfe4cad8a6",
    ),
    "code": (
        63,
        "ccd1510253d4bcb74ae7cc4ec599fe98d24944017b31f3f7f12a0c91ffad4293",
        "29afa51dbe2c3c51d3a987f85d9cd0120911ba52aeb3bf82e0faabe243c2fba9",
    ),
}


def prompts(path):
    raw = path.read_bytes()
    ev.check(hashlib.sha256(raw).hexdigest() == DIGEST, "Different quick benchmark")
    names = {k.upper() + "_PROMPT": k for k in INPUTS}
    values = {}
    for node in ast.parse(raw).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            key = names.get(node.targets[0].id)
            if key is not None:
                text = ast.literal_eval(node.value)
                ev.check(
                    hashlib.sha256(text.encode()).hexdigest() == INPUTS[key][-1],
                    "Prompt changed",
                )
                values[key] = text
    ev.check(values.keys() == INPUTS.keys(), "Missing quick inputs")
    return values


def check_time(row, *, vllm=False):
    """Reject impossible totals. Only the pinned vLLM splits clock domains."""
    t, p, speed = (row[k] for k in ("total_ms", "ttft_ms", "decode_tok_s"))
    ev.check(all(ev.finite(v) and v > 0 for v in (t, p, speed)), "Invalid time")
    decode = (row["output_tokens"] - 1) * 1000 / speed
    # vLLM measures TTFT at the front end and the decode interval in
    # EngineCore. The return of the first token can overlap that interval.
    # Keep both raw times. Bound the overlap, never subtract it from total.
    ev.check(
        max(p, decode) <= t and p + decode <= t + (2.0 if vllm else 1e-3),
        "Inconsistent request time",
    )


def validate(row, key, *, vllm=False):
    ev.check(
        (row["prompt_tokens"], row["ids_sha256"], row["input_sha256"]) == INPUTS[key],
        "Changed quick input",
    )
    ev.check(
        1 < row["output_tokens"] <= 512
        and (
            row["stop"] == "stop"
            or row["stop"] == "length"
            and row["output_tokens"] == 512
        ),
        "Bad quick length",
    )
    ev.sha(row["output_sha256"])
    check_time(row, vllm=vllm)
    return (row["output_tokens"], row["output_sha256"], row["stop"])


def run(runner, tok, path, depth, coverage):
    import public_local

    values = prompts(path)
    result = {"source": SOURCE, "sha256": DIGEST, "cases": {}}
    for key in INPUTS:
        rows = []
        for i in range(3):
            row = public_local.measure(runner, tok, values[key], 512)
            row.update(coverage(runner, depth, row["output_tokens"]))
            validate(row, key)
            print(
                "quick",
                key,
                i,
                row["output_tokens"],
                round(row["decode_tok_s"], 2),
                flush=True,
            )
            rows.append(row)
        result["cases"][key] = rows
    return result


def compare(data, baseline):
    ev.check(
        data["source"] == SOURCE
        and data["sha256"] == DIGEST
        and data["cases"].keys() == INPUTS.keys(),
        "Quick protocol",
    )
    for kind, rows in data["cases"].items():
        gold = validate(baseline["cases"][kind][0], kind)
        ev.check(
            len(rows) == 3 and all(validate(row, kind) == gold for row in rows),
            "Changed quick output",
        )


def check(data, baseline, depth, coverage):
    compare(data, baseline)
    results = {}
    for kind, rows in data["cases"].items():
        results[kind] = {
            "output_tokens": rows[0]["output_tokens"],
            "coverage": coverage(rows, depth),
            "decode_tok_s": ev.describe(rows, "decode_tok_s"),
            "ttft_ms": ev.describe(rows, "ttft_ms"),
            "e2e_tok_s": median(
                1000 * row["output_tokens"] / row["total_ms"] for row in rows
            ),
        }
    return results
