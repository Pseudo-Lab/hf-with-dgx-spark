"""Compare Qwen4 target selection while holding proposals and accepted IDs fixed."""

from pathlib import Path

import edit_plan as plan

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ENGINE = "33cc96cb58446b5dddbb2b39a71687fc4d17727e"
REFERENCE = "b4284b4939bf6b1f35a502703a17df4e85ca98b5"
MODES = ("float32", "bfloat16", "rust")
STUDY = ("pick-plan.md", "pick_plan.py", "run_pick.py", "test_pick.py")
check = plan.check


def order(proof=False):
    if proof:
        return [(i, m) for m in MODES for i in range(len(plan.pairs()))]
    # Each app in a given step starts with a different mode. Reverse all 36.
    front = []
    for i in range(len(plan.pairs())):
        j = (i + i // 3) % 3
        front.extend((i, m) for m in MODES[j:] + MODES[:j])
    return front + front[::-1]


def evidence(old, profile, examples, weights):
    check(
        old["finished"]
        and old["commit"] == REFERENCE
        and old["arm"] == profile
        and old["flags"] == plan.FLAGS[profile]
        and old["cache_sha256"] == weights
        and old["inputs"] == [plan.dimensions(x) for x in examples],
        "Wrong prior weights, program, prompts or policy",
    )
    traces = []
    for (i, rule), row in zip(plan.proof_order(), old["proofs"], strict=True):
        check(row["index"] == i and row["rule"] == rule, "Wrong proof order")
        if rule == "code":
            check(row["proof"] == examples[i]["gold"], "Old proof mismatch")
            traces.append(plan.digest(row["history"]))
    check(len(traces) == len(examples) == 12, "Twelve tasks required")
    return traces


def check_count(mode, trace, count):
    check(mode in MODES and len(trace) > 0, "Bad mode or missing target blocks")
    check(
        type(count) is int and count == (0 if mode == "float32" else len(trace)),
        "Missing or unexpected selector call",
    )


def check_window(t):
    a, b, c, d, e = [
        t[k] for k in ("first_ns", "last_ns", "total_ns", "outer_ns", "raw_ns")
    ]
    check(
        all(type(x) is int for x in (a, b, c, d, e))
        and 0 < a <= b <= c <= d
        and e >= d * 0.999
        and abs(d - e) <= 0.005 * d + 2000000,
        "Timing boundaries",
    )


class Direct:
    """Include eager PyTorch BF16 argmax on exactly the registered block outputs."""

    def __init__(self, bank):
        self.entries = bank.entries
        self.hits = 0

    def lookup(self, x):
        if id(x) not in self.entries:
            return None
        self.hits += 1
        return x[:, -1].argmax(-1, keepdim=True)
