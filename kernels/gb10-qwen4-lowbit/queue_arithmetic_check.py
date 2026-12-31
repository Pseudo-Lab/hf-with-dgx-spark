"""Trace a deterministic Korean addition miss across the model, quantizer and FIFO."""

import argparse
import hashlib
import json
from pathlib import Path

import evidence as ev
import queue32_example as example
import retrieval_check
import search_check
import spark_local_check as code
import vocab32_check as head

OUT = code.OUT.parent / "queue-arithmetic"
REF = code.fidelity.REF
EXACT = code.fidelity.EXACT
W3 = "ring-mid"
CLI_COMMIT = "5b6472f5653f92807275379f5b986e02311da481"
PROFILES = (REF, EXACT, "channel4", W3)
N = example.N
LENGTH = 42
INPUTS = "9dcc90e5126ded84955150e6b971b586dab4196b3172f8620e695b9513687627"
SOURCES = (
    code.SOURCES
    | head.SOURCES
    | {"queue32_example.py", "queue_arithmetic_check.py", "queue_arithmetic_run.py"}
)
VARIANTS = {
    "triton": ("base", None, False),
    "combined": ("both", "p4w16", False),
    "wide": ("both", "p8w16", True),
}


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def digits(text):
    return [15 + int(c) for c in text]


def validate_prompts(prompts):
    ev.check(
        ev.fingerprint(prompts) == INPUTS
        and len(prompts) == N
        and all(len(x) == LENGTH for x in prompts),
        "Changed prompt or chat template",
    )


def answer(i, entry):
    return check_sum(i + 10 + 19, entry)


def check_sum(expected_value, entry, *, length=LENGTH):
    proof = entry["proof"]
    ids = entry["ids"]
    ev.check(
        0 < len(ids) == proof["tokens"] <= example.LIMIT
        and all(type(t) is int and 0 <= t < ev.V for t in ids)
        and proof["output"] == digest(ids)
        and not any(t in ev.EOS for t in ids[:-1])
        and proof["eos"] is (ids[-1] in ev.EOS)
        and (proof["eos"] or len(ids) == example.LIMIT),
        "Invalid greedy sequence",
    )
    ev.sha(proof["logits"])
    ev.cache_size(proof["cache"], length + len(ids) - 1)
    target = str(expected_value)
    expected = digits(target)
    ev.check(
        len(entry["digits"]) == 10 and all(ev.finite(x) for x in entry["digits"]),
        "Missing digit logits",
    )
    token, score = ids[0], entry["first"]
    ev.check(
        ev.finite(score)
        and max(entry["digits"]) <= score
        and (
            not 15 <= token <= 24
            or (
                entry["digits"][token - 15] == score
                and entry["digits"].index(score) == token - 15
            )
        ),
        "Inconsistent first digit",
    )
    return ids[:-1] == expected and proof["eos"]


def schedule(rows):
    free = [0] * 32
    waiting = []
    result = []
    for row in rows:
        if not waiting:
            waiting = [i for i, t in enumerate(free) if t == min(free)]
        j = waiting.pop(0)
        start = free[j]
        free[j] += row["tokens"] - 1
        result.append([j, start, free[j]])
    return result


def queue(tag, values, rows):
    order = rows[::-1] if tag.endswith("-reverse") else rows
    ev.check(
        values["results"] == order and values["schedule"] == schedule(order),
        "FIFO changed the answer, state, logits or slot order",
    )
    ev.check(values["variant"] == list(VARIANTS[tag.split("-")[0]]), "Wrong graph")


def capture_cli(folder):
    # Keep only the public synthetic prompt outputs and execution settings.
    result = {"commit": CLI_COMMIT}
    keep = {
        "refill",
        "request_index",
        "batch_size",
        "slot",
        "first_step",
        "last_step",
        "batch_tokens",
        "generated_ids",
        "prompt_tokens",
        "engine",
        "profile",
        "thinking",
        "draft",
        "screen_head",
        "skip_idle_experts",
        "rust_gate_kv",
        "text",
        "rust_delta",
        "rust_w3",
        "expert_tile",
        "attn_tile",
        "rust_mixer",
        "prefill_group",
        "w3_queue32",
        "batch_state",
    }
    for name in ("serial", "explicit", "preset", "reverse"):
        result[name] = [
            {k: v for k, v in r.items() if k in keep}
            for r in ev.read(folder / (name + ".json"))
        ]
    return result


def check_cli(rows, traces):
    ev.check(rows["commit"] == CLI_COMMIT, "Different CLI build")
    ref = example.audit(rows["explicit"], False)
    ev.check(example.audit(rows["preset"], True) == ref, "Different CLI presets")
    reverse = example.audit(rows["reverse"], True)[::-1]
    serial = rows["serial"]
    ev.check(len(serial) == N, "Missing serial CLI output")
    for a, b, c, t in zip(ref, reverse, serial, traces, strict=True):
        ev.check(
            a[:3] == b[:3] == [c["prompt_tokens"], c["generated_ids"], c["text"]]
            and a[0] == LENGTH
            and a[1] == t["ids"]
            and a[2] == t["text"]
            and c["profile"] == "user-cache"
            and c["engine"] == "stream"
            and c["thinking"] is False
            and c["draft"] is None
            and c["screen_head"] is False
            and c.get("batch_size") is None
            and c.get("slot") is None
            and all(c[k] is True for k in ("rust_gate_kv", "rust_w3", "rust_delta")),
            "CLI result changed",
        )
    return hashlib.sha256(
        json.dumps(ref, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def cases(d, name, refs, git):
    native = name == REF
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["profile"] == name
        and d["control"] == ev.fingerprint(refs[0 if native else 1]["traces"])
        and d["settings"] == code.settings(name)
        and d["checkpoint"] == (None if native else refs[3])
        and d["limit"] == example.LIMIT
        and len(d["serial"]) == N
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Changed runtime or wrong weights",
    )
    validate_prompts(d["inputs"])
    misses = []
    count = 0
    for i, entry in enumerate(d["serial"]):
        if not answer(i, entry):
            misses.append(i + 10)
        count += len(entry["ids"])
    if name == W3:
        gold = [x["proof"] for x in d["serial"]]
        ev.check(
            set(d["queue"]) == {k + s for k in VARIANTS for s in ("", "-reverse")},
            "Missing FIFO trial",
        )
        for tag, values in d["queue"].items():
            queue(tag, values, gold)
    else:
        ev.check(not d["queue"], "Wrong precision for FIFO")
    return {
        "correct": N - len(misses),
        "misses": misses,
        "tokens": count,
        "logits": count * ev.V,
    }


def audit(a):
    data = {name: ev.read(a.folder / (name + ".json")) for name in PROFILES}
    table = {
        name: cases(d, name, code.fidelity.reference(a, name), a.git)
        for name, d in data.items()
    }
    ev.check(
        data[REF]["serial"] == data[EXACT]["serial"],
        "Lossless runner differs from native",
    )
    ev.check(
        len({ev.fingerprint(d["build"]) for d in data.values()}) == 1, "Build mismatch"
    )
    gold = data[REF]["serial"]
    for name, d in data.items():
        pairs = list(zip(gold, d["serial"], strict=True))
        scores = d["serial"][33]["digits"]
        table[name].update(
            changed=[
                j + 10
                for j, (ref, current) in enumerate(pairs)
                if ref["ids"] != current["ids"]
            ],
            first_changed=sum(a["ids"][0] != b["ids"][0] for a, b in pairs),
            same_logits=sum(
                a["proof"]["logits"] == b["proof"]["logits"] for a, b in pairs
            ),
            answer_43=d["serial"][33]["text"],
            six_minus_one=scores[6] - scores[1],
        )
    table["cli"] = check_cli(ev.read(a.folder / "cli.json"), data[W3]["serial"])
    return table


def main():
    p = argparse.ArgumentParser(description=__doc__)
    code.queue.args(p)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--write", action="store_true")
    p.add_argument("--capture-cli", type=Path)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    if a.capture_cli:
        target = a.folder / "cli.json"
        ev.check(not target.exists(), "Use a fresh path for the CLI receipt")
        payload = capture_cli(a.capture_cli)
        check_cli(payload, ev.read(a.folder / (W3 + ".json"))["serial"])
        target.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    result = audit(a)
    path = a.folder / "summary.json"
    if a.write:
        path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    ev.check(ev.read(path) == result, "Stale arithmetic summary")
    print(result)


if __name__ == "__main__":
    main()
