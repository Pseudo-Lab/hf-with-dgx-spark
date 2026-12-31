"""Check that the public W3 queue preset reproduces explicit CLI settings.

Run in the same Python environment as generate.py. The caller selects a
trusted local checkpoint and its ring-mid cache. This is a smoke test, not
a throughput or task-accuracy benchmark.
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

N = 36
LIMIT = 32
QUESTIONS = [
    f"{i} 더하기 19의 값을 아라비아 숫자로만 답해 주세요." for i in range(10, 10 + N)
]
BASE = [
    "--batch-size",
    "32",
    "--refill",
    "--prefill-group",
    "8",
    "--expert-tile",
    "32",
    "--attn-tile",
    "32",
    "--rust-w3",
    "--rust-gate-kv",
    "--rust-delta",
    "--rust-mixer",
    "--skip-idle-experts",
    "--retain-prefill",
]
TUNED = ["--w3-queue32", "both", "--batch-state", "p4w16"]
SHARED = ["--reserve-gib", "20", "--jsonl", "--max-new-tokens", str(LIMIT)]


def run(root, cache, flags):
    cli = Path(__file__).resolve().with_name("generate.py")
    proc = subprocess.run(
        [
            sys.executable,
            "-B",
            str(cli),
            str(root),
            "--cached",
            str(cache),
            *SHARED,
            *flags,
            *QUESTIONS,
        ],
        stdout=subprocess.PIPE,
        text=True,
        check=True,
        env=dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1"),
    )
    return [json.loads(s) for s in proc.stdout.splitlines() if s.strip()]


def audit(rows, variant):
    if len(rows) != N:
        raise ValueError("Missing an answer")
    end = [0] * 32
    available = []
    result = []
    total = sum(len(r["generated_ids"]) for r in rows)
    for i, r in enumerate(rows):
        if not available:
            available = [k for k, t in enumerate(end) if t == min(end)]
        expected = available.pop(0)
        slot = r["slot"]
        ids = r["generated_ids"]
        if not (
            r["request_index"] == i
            and r["batch_size"] == 32
            and type(slot) is int
            and slot == expected
            and r["first_step"] == end[slot]
            and type(r["first_step"]) is int
            and type(r["prompt_tokens"]) is int
            and 0 < r["prompt_tokens"] <= 2048 - LIMIT
            and r["thinking"] is False
            and isinstance(r["text"], str)
            and not any(v in (248044, 248046) for v in ids[:-1])
            and r["last_step"] == r["first_step"] + len(ids) - 1
            and 0 < len(ids) <= LIMIT
            and all(type(v) is int and 0 <= v < 248320 for v in ids)
            and (len(ids) == LIMIT or ids[-1] in (248044, 248046))
            and r["batch_tokens"] == total
            and r["prefill_group"] == 8
            and r["expert_tile"] == r["attn_tile"] == 32
            and r["engine"] == "stream"
            and r["draft"] is None
            and r["profile"] == "user-cache"
            and r["screen_head"] is False
            and all(
                r[k] is True
                for k in (
                    "rust_delta",
                    "rust_gate_kv",
                    "rust_w3",
                    "skip_idle_experts",
                    "rust_mixer",
                    "refill",
                )
            )
            and r.get("w3_queue32") == ("both" if variant else None)
            and r.get("batch_state") == ("p4w16" if variant else None)
        ):
            raise ValueError(f"Wrong CLI result for request {i}")
        end[slot] = r["last_step"]
        result.append(
            [r["prompt_tokens"], ids, r["text"], slot, r["first_step"], r["last_step"]]
        )
    return result


def verify(first, second):
    ref = audit(first, False)
    if ref != audit(second, True):
        raise ValueError(
            "Different output, decoded text, prompt length or slot timeline"
        )
    data = json.dumps(ref, ensure_ascii=False, separators=(",", ":")).encode()
    print(
        json.dumps(
            {
                "requests": N,
                "tokens": sum(len(row[1]) for row in ref),
                "ended": sum(row[1][-1] in (248044, 248046) for row in ref),
                "output_sha256": hashlib.sha256(data).hexdigest(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("cache", type=Path)
    a = p.parse_args()
    verify(run(a.checkpoint, a.cache, BASE), run(a.checkpoint, a.cache, TUNED))
