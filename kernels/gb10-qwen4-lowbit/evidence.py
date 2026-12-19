"""Offline integrity checks and paired statistics. Requires only Python's stdlib."""

import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import median

import budgets
from plans import EXACT, PARTIAL

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "reports/qwen4-gb10/gb10-01/lowbit"
PREVIOUS = OUT.parent / "quality/kmmlu.jsonl"
CASES = {
    "short": (49, "394f5c2f394aebb9ceddeb7cbf4e18550ab961377c87a8250edb14f7be73d15b"),
    "code": (847, "0a4aebb9c885bb8a4a775dfe3c6dc75ad240b481777eaf04ea95aa8b59041ee9"),
}
EXACT = ("reference", *EXACT)
EOS = (248044, 248046)
V = 248320
SUBJECTS = (
    "Computer-Science",
    "Information-Technology",
    "Education",
    "korean-history",
    "math",
)
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(s):
    check(isinstance(s, str) and re.fullmatch("[0-9a-f]{64}", s), "Invalid SHA256")


def finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def tokens(values, n):
    check(
        len(values) == n and all(type(k) is int and 0 <= k < V for k in values),
        "Invalid output IDs",
    )


def trace(t, name):
    tokens(t["output"], 128)
    check(
        not set(EOS).intersection(t["output"]), "Unmasked EOS in fixed-length control"
    )
    check(
        t["shape"] == [128, V] and t["dtype"] == "torch.float32",
        "Invalid generation shape",
    )
    for prop in ("raw_sha256", "scores_sha256"):
        sha(t[prop])
    return cache_size(t["cache"], CASES[name][0] + 127)


def cache_size(cache, n):
    state = {
        "conv": (32, 1056770),
        "recurrent": (30, 15728640),
        "length": (30, 30),
        "keys": (10, 10 * 512 * n),
        "values": (10, 10 * 512 * n),
        "groups": (10, 10 * 128 * ((n + 3) // 4)),
        "tail": (10, 10240),
    }
    check(cache.keys() == state.keys(), "Incomplete cache")
    for k, (count, size) in state.items():
        entry = cache[k]
        check((entry["tensors"], entry["elements"]) == (count, size), "Cache extent")
        sha(entry["sha256"])
    return sum(s[1] for s in state.values())


def describe(rows, key):
    values = [row[key] for row in rows]
    check(values and all(finite(v) and v > 0 for v in values), "Nonpositive timing")
    return {"median": median(values), "min": min(values), "max": max(values)}


def timing(t, forced=False):
    check(
        t["forced"] is forced and t["cases"].keys() == CASES.keys(),
        "Unexpected timing cases",
    )
    check(0 < t["allocated"] <= t["peak"] <= t["reserved"], "CUDA memory counters")
    counts = (128,) if forced else (32, 128)
    result = {}
    for name, case in t["cases"].items():
        check(
            (case["prompt_tokens"], case["ids_sha256"]) == CASES[name],
            "Timed a different prompt",
        )
        samples = case["samples"]
        expect = Counter((r, n) for n in counts for r in range(3))
        check(
            Counter((s["run"], s["output_tokens"]) for s in samples) == expect,
            "Missing timing sample",
        )
        by_count = {}
        for n in counts:
            subset = [row for row in samples if row["output_tokens"] == n]
            by_count[str(n)] = {
                k: describe(subset, k) for k in ("ttft_ms", "decode_tok_s", "total_ms")
            }
            for row in subset:
                delta = (
                    row["total_ms"]
                    - row["ttft_ms"]
                    - 1000 * (n - 1) / row["decode_tok_s"]
                )
                check(-1e-5 <= delta < 100, "Inconsistent streaming clock")
        result[name] = by_count
    return result


def transitions(ref, alt, key="correct"):
    # Exact two-sided McNemar test. Descriptive only across multiple profiles.
    gain = sum(not x[key] and y[key] for x, y in zip(ref, alt, strict=True))
    lost = sum(x[key] and not y[key] for x, y in zip(ref, alt, strict=True))
    n = gain + lost
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(min(gain, lost) + 1)) / (2**n))
    return {
        "correct": sum(x[key] for x in alt),
        "wrong_to_correct": gain,
        "correct_to_wrong": lost,
        "mcnemar_p": p,
    }


def quality(d, base, *, external=False):
    test = d["kmmlu"]
    tasks = d["checks"]
    check(len(test) == 250 and len(tasks) == 32, "Missing held-out answers")
    check(
        Counter(x["subject"] for x in test) == Counter({s: 50 for s in SUBJECTS}),
        "Subject count",
    )
    check(len({(x["subject"], x["row"]) for x in test}) == 250, "Duplicate question")
    prev = [json.loads(line) for line in PREVIOUS.read_text().splitlines()]
    same = 0
    for i, (r, v, p) in enumerate(zip(base["kmmlu"], test, prev, strict=True)):
        check((v["subject"], v["row"]) == (p["subject"], p["row"]), f"KMMLU row {i}")
        check(
            all(r[k] == t for k, t in p["baseline"].items()),
            "Historical control changed",
        )
        code = v["token_id"]
        tokens([code], 1)
        check(
            v["token"] == ("ABCD"[code - 32] if 32 <= code < 36 else "other"),
            "Wrong option token",
        )
        check(v["token"] != "other" or not v["correct"], "Invalid free-form success")
        check(v["ids_sha256"] == r["ids_sha256"], "Paired KMMLU prompts")
        if code == r["token_id"]:
            same += 1
            check(v["correct"] == r["correct"], "Grading changed for identical token")
        if not external:
            check(type(v["choice_correct"]) is bool, "Invalid option flag")
            scores = v["scores"]
            check(
                len(scores) == 4 and all(finite(x) for x in scores),
                "Invalid option logits",
            )
            check(v["choice"] == "ABCD"[scores.index(max(scores))], "Option argmax")
            if v["token"] in "ABCD":
                check(v["choice"] == v["token"], "Greedy choice disagrees with scores")
            if v["choice"] == v["token"]:
                check(v["choice_correct"] == v["correct"], "Option score disagreement")
            if v["choice"] == r["choice"]:
                check(
                    v["choice_correct"] == r["choice_correct"],
                    "Inconsistent option grading",
                )
    checks = 0
    for x, y in zip(base["checks"], tasks, strict=True):
        check(
            x["task"] == y["task"] and x["ids_sha256"] == y["ids_sha256"],
            "Paired JSON prompts",
        )
        n = len(y["output"])
        tokens(y["output"], n)
        check(
            0 < n <= 48 and y["eos"] is (y["output"][-1] in EOS),
            "Invalid JSON termination",
        )
        check(y["eos"] or not y["correct"], "Unfinished JSON marked correct")
        if x["output"] == y["output"]:
            checks += 1
            check(x["correct"] == y["correct"], "Grading changed for identical output")
    for item in test + tasks:
        check(type(item["correct"]) is bool, "Invalid correctness flag")
        sha(item["ids_sha256"])
        if not external:
            sha(item["logits_sha256"])
    out = {
        "kmmlu": {
            **transitions(base["kmmlu"], test),
            "same_first": same,
            "other": sum(x["token"] == "other" for x in test),
            "by_subject": {
                s: sum(x["correct"] for x in test if x["subject"] == s)
                for s in SUBJECTS
            },
        },
        "json": {
            **transitions(base["checks"], tasks),
            "identical": checks,
            "terminated": sum(x["eos"] for x in tasks),
        },
    }
    if not external:
        out["choice"] = {
            **transitions(base["kmmlu"], test, "choice_correct"),
            "same": sum(
                r["choice"] == v["choice"]
                for r, v in zip(base["kmmlu"], test, strict=True)
            ),
        }
    return out


def continuations(data, control, baseline):
    check(
        data["profile"] == control["profile"] and data["build"] == control["build"],
        "Continuation model mismatch",
    )
    for k in ("revision", "torch_git", "driver", "transformers", "seed", "gpu", "sm"):
        check(data[k] == control[k], f"Continuation environment changed at {k}")
    return continuation_rows(
        data["answers"], control["quality"]["kmmlu"], baseline["answers"]
    )


def continuation_rows(rows, prompts, ref):
    check(len(rows) == len(ref) == len(prompts) == 250, "Continuation extent")
    for x, y, first in zip(ref, rows, prompts, strict=True):
        check(
            all(x[k] == y[k] == first[k] for k in ("subject", "row")),
            "Paired continuation order",
        )
        ids = y["output"]
        tokens(ids, len(ids))
        check(1 <= len(ids) <= 32 and ids[0] == first["token_id"], "First step changed")
        check(
            y["eos"] is (ids[-1] in EOS)
            and not set(EOS).intersection(ids[:-1])
            and (y["eos"] or len(ids) == 32),
            "Continuation termination",
        )
        check(
            y["letter"] in ("A", "B", "C", "D", "other")
            and type(y["correct"]) is bool
            and not (y["letter"] == "other" and y["correct"]),
            "Invalid continuation label",
        )
        if x["letter"] == y["letter"]:
            check(x["correct"] == y["correct"], "Continuation grading changed")
        if "choice" in first and y["letter"] == first["choice"]:
            check(first["choice_correct"] == y["correct"], "Continuation option grade")
    # A descriptive split, since selecting only questions that both systems
    # answered explicitly is itself an outcome of the experiment.
    paired = [
        (x, y)
        for x, y in zip(ref, rows, strict=True)
        if x["letter"] != "other" and y["letter"] != "other"
    ]
    parsed_ref = [x for x, _ in paired]
    parsed_alt = [y for _, y in paired]
    return {
        **transitions(ref, rows),
        "both_parsed": {
            "count": len(paired),
            "baseline_correct": sum(x["correct"] for x in parsed_ref),
            **transitions(parsed_ref, parsed_alt),
        },
        "same": sum(x["letter"] == y["letter"] for x, y in zip(ref, rows, strict=True)),
        "other": sum(y["letter"] == "other" for y in rows),
        "terminated": sum(y["eos"] for y in rows),
        "recovered_after_nonletter": sum(
            x["token"] == "other" and y["correct"]
            for x, y in zip(prompts, rows, strict=True)
        ),
        "tokens": sum(len(y["output"]) for y in rows),
    }


def distribution(w, *, exact):
    check(
        (w["dataset"], w["file"], w["revision"])
        == (
            "Salesforce/wikitext",
            "wikitext-2-raw-v1/test-00000-of-00001.parquet",
            "b08601e04326c79dfdd32d625aee71d232d685c3",
        ),
        "Corpus provenance",
    )
    check(
        w["split_sha256"]
        == "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
        and w["ids_sha256"]
        == "969dfa9537b083b15024961b9a8516a6d12215737eeba164ca1f706d792da8b8",
        "Corpus digest",
    )
    blocks = w["blocks"]
    check(
        (len(blocks), w["total_tokens"], w["block_size"]) == (146, 297193, 2048),
        "Corpus extent",
    )
    for i, row in enumerate(blocks):
        count = 2047 if i < 145 else 232
        check((row["block"], row["targets"]) == (i, count), "Block boundary")
        check(
            all(
                type(row[k]) is int and 0 <= row[k] <= count
                for k in ("correct", "agree")
            ),
            "Corpus grading",
        )
        check(finite(row["nll_sum"]) and row["nll_sum"] > 0, "Corpus loss")
        if exact:
            check(row["agree"] == count, "Original top-1 disagreement")
        if not i % 16:
            sha(row["logits_sha256"])
            total, peak = row["kl_sum"], row["kl_max"]
            check(
                row["kl_positions"] == 128
                and finite(total)
                and finite(peak)
                and 0 <= peak <= total + 1e-10
                and total <= 128 * peak + 1e-10,
                "Distribution sample",
            )
            if exact:
                check(peak == total == 0.0, "Original distribution changed")
        else:
            check(
                row["logits_sha256"] is None and "kl_positions" not in row,
                "Unexpected distribution sample",
            )
    n = sum(row["targets"] for row in blocks)
    kl = sum(row.get("kl_positions", 0) for row in blocks)
    check((n, kl) == (297047, 1280), "Missing targets")
    nll = math.fsum(row["nll_sum"] for row in blocks) / n
    return {
        "targets": n,
        "nll": nll,
        "ppl": math.exp(nll),
        "accuracy": sum(row["correct"] for row in blocks) / n,
        "agreement": sum(row["agree"] for row in blocks) / n,
        "kl_positions": kl,
        "mean_kl": math.fsum(row.get("kl_sum", 0) for row in blocks) / kl,
    }


def validate_weights(d):
    name = d["profile"]
    if name in EXACT[:2]:
        check(d["model_bytes"] == 2 * budgets.PARAMETERS + 280, "Original byte count")
        return
    t = d["weights"]
    by_part = t["checked"]
    check(
        t["different_elements"] == 0
        and sum(by_part.values()) == budgets.PARAMETERS + 35,
        "Unverified input parameters or buffers",
    )
    check(
        by_part["experts"] == budgets.EXPERTS and by_part["ple"] == budgets.PLE,
        "Partial weight validation",
    )
    if name in ("lossless", "lossless-plus"):
        e = d["encoding"]
        check(
            e["values"] == budgets.EXPERTS + budgets.PLE + by_part["dense"],
            "Encoded count",
        )
        check(
            e["literal_values"] % 128 == 0 and 0 <= e["literal_values"] <= e["values"],
            "Invalid literal blocks",
        )
        check(
            e["bytes"]
            == e["values"] * 3 // 2 + e["values"] // 32 + e["literal_values"],
            "Lossless size",
        )
        check(
            e["bytes"] + by_part["unchanged_and_buffers"] * 2 + 210 == d["model_bytes"],
            "Lossless payload",
        )
    else:
        s = d["options"]
        p = s["bits"]
        check(
            len(p) == 40
            and all(len(v) == 2 and all(c in (2, 3, 4) for c in v) for v in p),
            "Invalid plan",
        )
        budget = budgets.storage(
            p,
            s["group"],
            s["compact"],
            s["ple_bits"],
            s["dense"],
            trellis=s.get("trellis", False),
        )
        if name == "refit-w3":
            check(
                p == [[3, 3]] * 40
                and s.get("fit_pairs") is True
                and s.get("cyclic") is True
                and s.get("closed_search") is True
                and s.get("signed_scales") is True
                and s.get("weighted") is True
                and budget
                == budgets.storage([[3, 3]] * 40, 128, True, 3, "hybrid", trellis=True),
                "Changed W3 refit",
            )
        else:
            check("fit_pairs" not in s, "Unexpected pair table refit")
        check(("h16_mask" in s) == (name in PARTIAL), "Unexpected partial layout")
        if name in ("parity-h16", "polish-h16") or name in PARTIAL:
            check(
                p == [[3, 3]] * 40
                and s.get("sign_code") == "h16"
                and s.get("polish") is (True if name == "polish-h16" else None)
                and s.get("closed_search") is True
                and s.get("cyclic") is True
                and s.get("signed_scales") is True
                and budget
                == budgets.storage([[3, 3]] * 40, 128, True, 3, "hybrid", trellis=True),
                "Unexpected H16 base",
            )
            units = 120
            if name in PARTIAL:
                mask = s["h16_mask"]
                check(
                    type(mask) is list
                    and len(mask) == 40
                    and all(type(m) is int and 0 <= m <= 3 for m in mask)
                    and sum(mask) == 52,
                    "Invalid 3.75 bpw plan",
                )
                units = sum(mask)
            budget = budgets.parity_storage(3, 0, units)
            check(
                max(budget["resident_model_bpw"], budget["resident_expert_bpw"]) <= 4.0,
                "Exceeded four-bit budget with shared constants",
            )
        else:
            check("sign_code" not in s and "polish" not in s, "Unexpected residuals")
        check(
            d["storage"] == budget and budget["model_bytes"] + 280 == d["model_bytes"],
            "Incorrect bits per weight",
        )
        check(
            by_part["dense"] == budgets.linear_budget(s["dense"])[0],
            "Projection coverage",
        )
        if name != "w4":
            check(
                max(budget["model_bpw"], budget["expert_bpw"]) <= 4.0,
                "Exceeded four-bit budget",
            )


def validate(d, base):
    name = d["profile"]
    exact = name in EXACT
    for k in (
        "model",
        "revision",
        "torch",
        "torch_git",
        "gpu",
        "sm",
        "driver",
        "cuda",
        "kernels",
        "transformers",
        "triton",
        "nvidia-cublas",
        "safetensors",
        "seed",
        "pyarrow",
        "python",
        "arch",
    ):
        check(d[k] == base[k], f"Different environment at {k}")
    check(
        d["model"] == "Qwen/Qwen4-35B-A3B"
        and d["revision"] == REVISION
        and d["gpu"] == "NVIDIA GB10"
        and d["sm"] == [12, 1]
        and d["torch"] == "2.14.1+cu130"
        and d["seed"] == 741,
        "Unexpected model or stack",
    )
    if name != "reference":
        for v in d["build"].values():
            for p in ("kernel", "kernel-builder"):
                check(
                    v[p]["dirty"] is False
                    and re.fullmatch("[a-f0-9]{40}", v[p]["commit"]),
                    "Uncommitted kernel",
                )
        check(
            d["reference"] == ("original" if exact else "eager-restored"),
            "Reference type",
        )
        for k in ("quality", "traces", "wiki"):
            if exact:
                check(d[k] == base[k], f"{k} changed from original")
            check(
                fingerprint(d[k]) == d["verified"][k], f"Independent {k} check failed"
            )
    validate_weights(d)
    check(d["traces"].keys() == CASES.keys(), "Missing trace")
    cached = sum(trace(d["traces"][k], k) for k in CASES)
    check(cached == 45736000, "Cache elements")
    steps = 256 + 250 + sum(len(t["output"]) for t in d["quality"]["checks"])
    stats = {
        "bytes": d["model_bytes"],
        "model_bpw": (d["model_bytes"] - 280) * 8 / budgets.PARAMETERS,
        "logits": steps * V,
        "cache_values": cached,
        "quality": quality(d["quality"], base["quality"]),
        "wiki": distribution(d["wiki"], exact=exact),
        "timing": timing(d["timing"]),
    }
    if not exact:
        stats["forced"] = timing(d["forced"], True)
    return stats
