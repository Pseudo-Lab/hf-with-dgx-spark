"""Run two exact 128-request BF16 CLI groups and a partial tail on the addition panel."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import addition as task
import addition_check as panel
import evidence as ev
import retrieval_check
import search_check

SOURCES = panel.SOURCES | {
    "addition_check.py",
    "bf16_batch_example.py",
    "gb10_memory.py",
    "generate.py",
}
ORDER = tuple(range(panel.N)) + (11, 27, 123, 163, 244)
OUT = panel.OUT.parent / "bf16-batch.json"
FLAGS = (
    "--bf16-batch128",
    "--mapped-grams",
    "--reserve-gib",
    "20",
    "--jsonl",
    "--max-new-tokens",
    "32",
)


def controls(a):
    name = panel.prior.REF
    data = ev.read(a.addition / (name + ".json"))
    refs = panel.prior.code.fidelity.reference(a, name)
    panel.audit_one(data, name, refs, a.git)
    return data


def inputs():
    prompts = [task.prompt(*pair) for pair in task.questions()]
    return [prompts[i] for i in ORDER]


def limits(row):
    b = row["cuda_budget"]
    value = {
        k: b[k]
        for k in (
            "reserve_bytes",
            "limit_bytes",
            "peak_reserved_bytes",
            "peak_allocated_bytes",
        )
    }
    ev.check(
        all(type(t) is int and t > 0 for t in value.values())
        and b["reserve_bytes"] == 20 * (1 << 30)
        and b["peak_allocated_bytes"] <= b["peak_reserved_bytes"] <= b["limit_bytes"],
        "Allocator limit changed",
    )
    return value


def match(j, row, expected):
    full = j < panel.N
    ev.check(
        row["request_index"] == j
        and row["batch_index"] == j // 128
        and row["slot"] == j % 128
        and row["batch_size"] == (128 if full else 5)
        and row["bf16_batch128"] is full
        and row["rust_vocab32"] is full
        and row["batch_state"] == ("p8w16" if full else "triton")
        and row["prefill_group"] == 8
        and row["expert_tile"] == (32 if full else 8)
        and row["attn_tile"] == (32 if full else 16)
        and row["rust_mixer"] is full
        and row["engine"] == "stream"
        and row["profile"] == "lossless-plus"
        and row["thinking"] is False
        and row["screen_head"] is False
        and row["draft"] is None
        and row["skip_idle_experts"] is False
        and all(
            row[k] is True
            for k in (
                "rust_gate_kv",
                "rust_attn_proj",
                "rust_experts",
                "rust_delta",
                "rust_qkv",
            )
        ),
        "Unexpected CLI schedule or decoder",
    )
    ev.check(
        row["prompt_tokens"] == panel.prior.LENGTH
        and row["generated_ids"] == expected["ids"]
        and row["text"] == expected["text"]
        and row["eos"] is expected["proof"]["eos"],
        "Generated ID, EOS or text mismatch",
    )


def verify(d, source, git):
    retrieval_check.provenance(d, source, SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        d["source"] == source["verified"]
        and d["flags"] == list(FLAGS)
        and d["questions"] == ev.fingerprint(inputs())
        and d["order"] == list(ORDER)
        and len({z["kernel"]["commit"] for z in d["build"].values()}) == 1,
        "Changed inputs or flags",
    )
    counts = []
    for j, (i, row) in enumerate(zip(ORDER, d["results"], strict=True)):
        match(j, row, source["serial"][i])
        b = limits(row)
        if not j % 128:
            counts.append([row["batch_size"], 0, b])
        ev.check(counts[-1][-1] == b, "Inconsistent allocator report")
        counts[-1][1] += len(row["generated_ids"])
    return counts


def capture(a, source):
    import record as r
    import study

    r.setup()
    d = r.environment([retrieval_check.source(k) for k in sorted(SOURCES)])
    d.update(
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        flags=list(FLAGS),
        order=list(ORDER),
        questions=ev.fingerprint(inputs()),
        source=source["verified"],
    )
    cmd = [
        sys.executable,
        "-B",
        str(ev.HERE / "generate.py"),
        str(a.capture),
        *FLAGS,
        *inputs(),
    ]
    raw = subprocess.run(
        cmd, stdout=subprocess.PIPE, text=True, check=True, cwd=ev.HERE
    )
    rows = [json.loads(line) for line in raw.stdout.splitlines() if line]
    for row in rows:
        row["cuda_budget"] = limits(row)
        for key in tuple(row):
            if key.endswith(("_seconds", "_tok_s")):
                del row[key]
    d["results"] = rows
    d["verified"] = ev.fingerprint(d)
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    panel.OPTIONS(p)
    p.add_argument("--addition", type=Path, default=panel.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--capture", type=Path, metavar="CHECKPOINT")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.capture and (not a.output or a.output.exists()):
        p.error("For a new capture select an unused --output file")
    source = controls(a)
    d = capture(a, source) if a.capture else ev.read(a.output or OUT)
    print(verify(d, source, a.git))
    if a.capture:
        with a.output.open("x") as f:
            json.dump(d, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")


if __name__ == "__main__":
    main()
