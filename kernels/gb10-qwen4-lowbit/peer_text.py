"""Pin text cases without evaluating the external program or publishing its prompts."""

import ast
import json
from hashlib import sha256
from pathlib import Path

import evidence as ev
import public_suite as suite

REV = "51ecba35b7f521d29585d5756b57ac28a8382994"
ROOT = (
    "https://github.com/UniRound-Tec/Qwen4-35B-A3B-EXLR8-K4-TensorFold-DGX-Spark/blob/"
    + REV
    + "/"
)
BENCH = "benchmark_decode.py.txt"
EVIDENCE = {
    "bench_before_boost.json": "2d94cc10d846b21b029a39fd7159ab10fa7aa9b08f9a2b757b23a3fb809d02e2",
    "bench_final_boost.json": "b88703710b6e3248640a70238e2e12723c95727c6cc7e487da612d523b973ba9",
    "bench_decode_after_prefill_nobulk.json": "b4322822d22cd4a0ffab9e8427a1e43a5af7b9a9cb12056ef4c348e74722cf51",
}
SCRIPT = "85b9f8e59f42f7639f54d8fed695b3d310cd34880278505c2d8cad5c40a3f319"
CASES = ("BARE_K0", "EN_TECH", "ZH_TECH", "CODE", "GSM8K")
# Recorded sessions contain only tags, not UNIX timestamps. Pin substitutions
# on our side. Only compare hashes of matched inputs among our own runs.
STAMPS = ("1796428800", "1796432400", "1796436000")


def read(source, name, digest):
    data = (Path(source) / name).read_bytes()
    ev.check(sha256(data).hexdigest() == digest, "Different external source")
    return data


def terms(folder):
    tree = ast.parse(read(folder, BENCH, SCRIPT))
    (fn,) = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "build_cases"
    ]
    assignment, ret = fn.body
    values = assignment.value.values[1].values
    prefix, interpolation, suffix = values
    ev.check(interpolation.value.id == "nonce", "Unexpected system prompt")
    result = {}
    for name, case in zip(CASES, ret.value.elts[:5], strict=True):
        label, payload = case.elts
        m = {
            node.value: v for node, v in zip(payload.keys, payload.values, strict=True)
        }
        ev.check(
            name == label.value
            and m["temperature"].value == 0
            and m["draft"].value == (name != "BARE_K0"),
            "Protocol mismatch",
        )
        flag = ast.literal_eval(m["chat_template_kwargs"])["enable_thinking"]
        n = m["max_tokens"].value
        ev.check(
            (flag, n) == ((True, 512) if name == "GSM8K" else (False, 192)),
            "Generation limit",
        )
        system, user = m["messages"].elts
        ev.check(system.id == "sys_msg", "Changed system message")
        result[name] = (ast.literal_eval(user), flag, n)
    ev.check(result["BARE_K0"] == result["EN_TECH"], "Not matched")
    return prefix.value, suffix.value, result


def inputs(folder, tok):
    prefix, suffix, data = terms(folder)
    for j, (name, digest) in enumerate(EVIDENCE.items()):
        record = json.loads(read(folder, name, digest))
        nonce = record["tag"] + "-" + STAMPS[j]
        system = {"role": "system", "content": prefix + nonce + suffix}
        for task in CASES[1:]:
            user, flag, limit = data[task]
            prompt = tok.apply_chat_template(
                [system, user],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=flag,
                return_dict=False,
            )
            desc = {
                "name": str(j) + "-" + task,
                "task": task,
                "category": "TEXT",
                "nonce": nonce,
                "thinking": flag,
                "max_tokens": limit,
                "prompt_tokens": len(prompt),
                "ids_sha256": suite.ids_sha(prompt),
            }
            yield None, prompt, desc


def external(folder):
    result = []
    for f, digest in EVIDENCE.items():
        record = json.loads(read(folder, f, digest))
        rows = record["results"][:5]
        ev.check([r["name"] for r in rows] == list(CASES), "Missing text workloads")
        ev.check(
            rows[0]["token_ids"] == rows[1]["token_ids"],
            "External English control changed",
        )
        for r in rows:
            tokens = r["token_ids"]
            n = r["completion_tokens"]
            ev.tokens(tokens, n)
            ev.check(
                r["cached"] == 0 and r["accepted"] + r["rounds"] == n - 1,
                "Different protocol",
            )
            ev.check(
                abs((n - 1) / r["decode_s"] - r["server_decode_tps"]) < 0.03,
                "Decode timing",
            )
            ev.check(
                r["rounds"] >= 1 and r["drafted"] >= r["accepted"], "Draft accounting"
            )
            result.append(
                {
                    "tag": record["tag"],
                    "task": r["name"],
                    "prompt_tokens": r["prompt_tokens"],
                    "output_tokens": n,
                    "output_sha256": suite.ids_sha(tokens),
                    "stop": "stop" if tokens[-1] in ev.EOS else "length",
                    "tps": r["server_decode_tps"],
                    "accepted": r["accepted"],
                    "rounds": r["rounds"],
                    "ms_round": 1000 * r["decode_s"] / r["rounds"],
                    "path": ROOT + "evidence/" + f,
                }
            )
    return result
