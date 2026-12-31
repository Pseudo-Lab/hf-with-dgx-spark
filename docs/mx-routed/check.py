"""CPU-only checks for the W4 routed model experiment.

Read the archived evidence, recreate the expert permutation, and recompute
comparisons. With --git, check the clean build revisions and source bytes.
"""

import argparse
import hashlib
import json
import math
import random
import subprocess
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOW = ROOT / "kernels/gb10-qwen4-lowbit"
sys.path.insert(0, str(LOW))
import evidence as ev
import holdout

OUT = ev.OUT.parent / "mx-routed"
SPLIT = [2, 1]
SMOKE = (0, 54, 108, 158, 196, 250, 251)
TRIALS = (39, 62, 129, 190, 242, 272, 273, 280, 281, 340, 341)
REV = "48fb0cd5c6d51a22899eb0e8484ef2a3b71c01ee"
BUILDER = "a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f"
HOST = "c61077ed77034389e21f8a72deae5463674a5c6f89fc66ee0fcde822bb839c57"
PACKAGES = {
    "gb10-qwen4-lowbit",
    "gb10-binary-draft",
    "gb10-qwen4-attention",
    "gb10-rmsnorm-gated",
}
PTX = "175e384e42cc9b22f99bb870b12929e57e11c13bd396f562f2d6c913759dbd08"
CUBIN = "0a9ebb8ab30f843d1e5c2b5c8e51abe3e22ae1606e0379cb75ff93caa3f9bad5"
DATA = ("8192-1", "pp1", "32768-table", "32768-1")
ARMS = ("predecoded", "expanded", "tile", "single")
check = ev.check


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources(names):
    return {k: sha(HERE / k) for k in names}


def positive(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def aggregate(timings):
    check(set(timings) == set(ARMS), "Missing variant")
    for values in timings.values():
        check(
            type(values) is list
            and len(values) == 12
            and all(positive(t) for t in values),
            "Wrong event samples",
        )
    return {k: median(timings[k]) for k in ARMS}


def permutation():
    sequence = list(range(256))
    random.Random(236198).shuffle(sequence)
    order = []
    arms = sorted(ARMS)
    rng = random.Random(62985)
    for _ in range(6):
        rng.shuffle(arms)
        order.extend([arms[:], arms[::-1]])
    return {
        "repeat": [sequence[:8]] * 32,
        "rotate": [sequence[k : k + 8] for k in range(0, 256, 8)],
    }, order


def micro(doc, manifest, anchor):
    check(
        doc["ptx"] == PTX
        and doc["cubin"] == CUBIN
        and sha(HERE / "device.ptx") == PTX
        and doc["sha256"] == manifest[0]["sha256"]
        and doc["sources"]
        == sources(("device.rs", "device.ptx", "grouped.py", "single.py"))
        and doc["device"] == "NVIDIA GB10"
        and doc["torch"] == "2.14.1+cu130"
        and doc["cuda"] == "13.0"
        and 0 < doc["peak"] < 22 << 30,
        "Different single-token experiment",
    )
    plans, order = permutation()
    rows = {key: [] for key in plans}
    for sample, name in zip(doc["series"], DATA, strict=True):
        check(
            sample["source"] == name
            and sample["sha256"] == anchor["operands"][name][0]["hashes"]["up"]
            and sample["cases"].keys() == plans.keys(),
            "Different source or reuse",
        )
        inputs = set()
        for key, case in sample["cases"].items():
            ev.sha(case["output"])
            ev.sha(case["input"])
            inputs.add(case["input"])
            check(
                ev.fingerprint(case["ids"]) == ev.fingerprint(plans[key])
                and case["order"] == order,
                "Routes or order changed",
            )
            rows[key].append(aggregate(case["timings_us"]))
        check(len(inputs) == 1, "Different activation input")
    return {
        k: {
            "us": {arm: median(r[arm] for r in group) for arm in ARMS},
            "wins": {
                arm: sum(r["single"] < r[arm] for r in group)
                for arm in ARMS
                if arm != "single"
            },
            "rows": len(group) * 32,
            "bytes_per_call": 8 * 1572864,
        }
        for k, group in rows.items()
    }


def cache_size(row, n):
    ev.cache_size(row, n)
    return sum(v["elements"] for v in row.values())


def weights(manifest):
    expected = {f: sha(HERE.parent / "mx-expert" / f) for f in ("cache.py", "codec.py")}
    numbers = {"gate_up_proj": 256 * 1024 * 2048, "down_proj": 256 * 2048 * 512}
    total = 0
    norms = []
    residuals = []
    seen = set()
    check(len(manifest) == 40, "Wrong number of layers")
    for i, layer in enumerate(manifest):
        check(
            layer["layer"] == i
            and type(layer["layer"]) is int
            and layer["bits"] == 4
            and layer["revision"] == ev.REVISION
            and layer["sources"] == expected
            and layer["projections"].keys() == numbers.keys(),
            "Wrong conversion",
        )
        ev.sha(layer["sha256"])
        seen.add(layer["sha256"])
        for k, c in layer["projections"].items():
            check(
                c["parameters"] == numbers[k]
                and positive(c["sum_squares"])
                and positive(c["squared_error"])
                and c["squared_error"] < c["sum_squares"],
                "Bad layer statistics",
            )
            for label in ("source_sha256", "payload_sha256"):
                ev.sha(c[label])
                seen.add(c[label])
            norms.append(c["sum_squares"])
            residuals.append(c["squared_error"])
            total += c["parameters"]
    check(len(seen) == 200 and total == 32212254720, "Repeated or missing matrices")
    return {
        "parameters": total,
        "bytes": total // 2,
        "normalized_squared_error": math.fsum(residuals) / math.fsum(norms),
    }


def attest(doc, manifest_sha, git):
    before = dict(doc)
    key = before.pop("verified")
    check(key == ev.fingerprint(before), "Record signature")
    check(
        doc["model"] == "Qwen/Qwen4-35B-A3B"
        and doc["revision"] == ev.REVISION
        and doc["weights"] == manifest_sha
        and doc["host"] == HOST
        and doc["split"] == SPLIT
        and doc["seed"] == 741
        and doc["gpu"] == "NVIDIA GB10"
        and doc["sm"] == [12, 1]
        and doc["torch"] == "2.14.1+cu130"
        and 0 < doc["peak"] < 85 << 30
        and set(doc["build"]) == PACKAGES,
        "Wrong run metadata",
    )
    check(
        doc["sources"]
        == sources(
            ("device.rs", "device.ptx", "grouped.py", "full.py", "host_cache.py")
        ),
        "Different model harness",
    )
    for build in doc["build"].values():
        check(
            build["kernel"] == {"commit": REV, "dirty": False}
            and build["kernel-builder"]
            == {"version": "0.19.1", "commit": BUILDER, "dirty": False},
            "Wrong build",
        )
    if git:
        actual = subprocess.check_output(
            ["git", "rev-parse", REV + "^{commit}"], cwd=ROOT, text=True
        )
        check(actual.strip() == REV, "Missing model revision")


def parity(doc, base, w3):
    arms = ("expanded", "tile", SPLIT)
    limit = doc["limit"]
    check(
        limit == 24
        and len(doc["proofs"]) == 3
        and doc["proofs"][0] == doc["proofs"][1] == doc["proofs"][2],
        "Changed W4 generation",
    )
    selected = {}
    total = state = 0
    for i, row in zip(SMOKE, doc["proofs"][0], strict=True):
        prompt = row["prompt"]
        proof = row["proof"]
        n = proof["tokens"]
        check(
            row["index"] == i
            and prompt == w3[i]["prompt"]
            and w3[i]["result"]["ids_sha256"] == base["results"][i]["ids_sha256"]
            and 2 <= n <= limit
            and (proof["eos"] is True or (n == limit and proof["eos"] is False)),
            "Different proof sample",
        )
        ev.sha(proof["logits"])
        ev.sha(proof["output"])
        state += cache_size(proof["cache"], prompt + n - 1)
        selected[i] = proof
        total += n
    series = {str(m): [] for m in arms}
    sequence = [
        (mode, i)
        for k in range(4)
        for mode in (arms if k % 2 == 0 else arms[::-1])
        for i in SMOKE[-2:]
    ]
    for row, (mode, i) in zip(doc["timed"], sequence, strict=True):
        match = selected[i]
        check(
            row["mode"] == mode
            and row["index"] == i
            and row["output"] == match["output"]
            and row["cache"] == ev.fingerprint(match["cache"])
            and 0 < row["first_ns"] < row["last_ns"] <= row["total_ns"],
            "Different clock or response",
        )
        series[str(mode)].append(row)
    metrics = {}
    for k, clocks in series.items():
        generated = sum(selected[r["index"]]["tokens"] for r in clocks)
        span = sum(r["last_ns"] - r["first_ns"] for r in clocks)
        metrics[k] = {
            "requests": len(clocks),
            "tokens": generated,
            "sum_ns": sum(r["total_ns"] for r in clocks),
            "first_ms": median(r["first_ns"] for r in clocks) / 1e6,
            "decode_tps": (generated - len(clocks)) * 1e9 / span,
        }
    return {"tokens": total, "logits": total * ev.V, "cache": state, "time": metrics}


def joined(controls, rows):
    check(len(controls) == len(rows) == 450, "Missing control questions")
    changes = {}
    for before, after in zip(controls, rows, strict=True):
        check(
            all(
                before[k] == after[k] for k in ("task", "subject", "row", "ids_sha256")
            ),
            "Different comparison input",
        )
        tag = (before["subject"], before["row"])
        changes[tag] = (
            changes.get(tag, 0) + int(after["correct"]) - int(before["correct"])
        )
    check(
        len(changes) == 350, "Expected 250 multiple-choice and 100 bilingual problems"
    )
    # Descriptive paired changes only. Arithmetic prompts in Korean and
    # English share a question, so flip both outcomes together.
    counts = {0: 1}
    for value in changes.values():
        if not value:
            continue
        new = {}
        for x, mass in counts.items():
            for offset in (value, -value):
                new[x + offset] = new.get(x + offset, 0) + mass
        counts = new
    effect = sum(changes.values())
    return {
        "control": sum(v["correct"] for v in controls),
        "right": sum(v["correct"] for v in rows),
        "gained": sum(
            not x["correct"] and y["correct"]
            for x, y in zip(controls, rows, strict=True)
        ),
        "lost": sum(
            x["correct"] and not y["correct"]
            for x, y in zip(controls, rows, strict=True)
        ),
        "same": sum(
            x["output_sha256"] == y["output_sha256"]
            for x, y in zip(controls, rows, strict=True)
        ),
        "same_logits": sum(
            x["logits_sha256"] == y["logits_sha256"]
            for x, y in zip(controls, rows, strict=True)
        ),
        "paired_flips_p": sum(v for x, v in counts.items() if abs(x) >= abs(effect))
        / sum(counts.values()),
    }


def quality(doc, base, w3):
    rows = doc["results"]
    stats = holdout.validate(doc, base)
    check(doc["summary"] == stats, "Different scores")
    counts = state = 0
    for r, c, n, t, peer in zip(
        rows, doc["cache"], doc["prompts"], doc["seconds"], w3, strict=True
    ):
        check(
            type(n) is int
            and n == peer["prompt"]
            and 12 < n <= 2049 - holdout.LIMITS[r["task"]]
            and type(r["length"]) is int
            and positive(t),
            "Changed request",
        )
        counts += r["length"]
        if r["length"] > 1:
            state += cache_size(c, n + r["length"] - 1)
        else:
            check(c is None, "First token does not populate decoder cache")
    check(sum(doc["prompts"]) == 61535, "Different token counts")
    matched = cached = 0
    for i, gold in zip(TRIALS, doc["expanded"], strict=True):
        check(
            gold
            == {
                "index": i,
                "result": rows[i],
                "cache": doc["cache"][i],
                "prompt": doc["prompts"][i],
            },
            "Changed dense control",
        )
        matched += rows[i]["length"]
        if rows[i]["length"] > 1:
            cached += cache_size(gold["cache"], gold["prompt"] + rows[i]["length"] - 1)
    ref = [p["result"] for p in w3]
    return {
        "tokens": counts,
        "logits": counts * ev.V,
        "cache": state,
        "same_quantized": {
            "requests": len(TRIALS),
            "tokens": matched,
            "logits": matched * ev.V,
            "cache": cached,
        },
        "vs_bf16": joined(base["results"], rows),
        "vs_w3": joined(ref, rows),
        "tasks": {
            k: {
                "count": sum(r["task"] == k for r in rows),
                "bf16": sum(r["task"] == k and r["correct"] for r in base["results"]),
                "w3": sum(r["task"] == k and r["correct"] for r in ref),
                "candidate": stats[k]["correct"]["correct"],
                "same": stats[k]["same_output"],
                "finished": stats[k]["finished"],
                "tokens": stats[k]["tokens"],
            }
            for k in holdout.LIMITS
        },
    }


def mtp_identity(d, scalar, mode):
    """Bind the exact proposal and the shared W4 target to its scalar control."""
    check(
        d["mode"] == mode
        and d["scalar"] == scalar["verified"]
        and d["mtp_source"] == sha(HERE / "mtp.py")
        and d["depth"] == 7
        and d["bits"] == [8, 4]
        and d["draft_bytes"] == 581592576
        and d["preflight"]
        == {"widths": list(range(2, 9)), "prefixes": 35, "layers": 840},
        "Unexpected proposal or preflight",
    )
    for field in (
        "model",
        "revision",
        "build",
        "sources",
        "weights",
        "split",
        "host",
        "gpu",
        "torch",
        "cuda",
        "seed",
    ):
        check(d[field] == scalar[field], f"Changed target field {field}")


def mtp_smoke(d, scalar):
    mtp_identity(d, scalar, "mtp-smoke")
    gold = {p["index"]: p["proof"] for p in scalar["proofs"][0]}
    check(d["proof"] == [gold[i] for i in SMOKE], "MTP changed a proof")
    ns = clocks = n = 0
    for i, row in zip(SMOKE[-2:] * 4, d["timed"], strict=True):
        check(
            row["index"] == i
            and row["output"] == gold[i]["output"]
            and row["cache"] == ev.fingerprint(gold[i]["cache"])
            and all(type(row[k]) is int for k in ("first_ns", "last_ns", "total_ns"))
            and 0 < row["first_ns"] < row["last_ns"] <= row["total_ns"],
            "Different MTP timing control",
        )
        clocks += row["total_ns"]
        ns += row["last_ns"] - row["first_ns"]
        n += gold[i]["tokens"]
    return {
        "requests": len(d["timed"]),
        "tokens": n,
        "sum_ns": clocks,
        "first_ms": median(row["first_ns"] for row in d["timed"]) / 1e6,
        "decode_tps": (n - len(d["timed"])) * 1e9 / ns,
    }


def proposal(row, result, *, start=1):
    """Count verified prefixes including their target token, then a possible scalar tail."""
    limit = holdout.LIMITS[result["task"]]
    n = result["length"]
    check(start in (1, 2) and start <= n, "Wrong initial prefix")
    produced = start
    for planned, verified, kept in zip(
        row["drafted"], row["checked"], row["accepted"], strict=True
    ):
        check(
            all(type(x) is int for x in (planned, verified, kept))
            and 1 <= verified <= planned <= min(7, limit - produced - 1)
            and planned - verified <= 1
            and 0 <= kept <= verified,
            "Invalid MTP prefix",
        )
        produced += kept + 1
    check(produced == n or produced + 1 == n == limit, "Different committed length")


def mtp_answers(d, scalar):
    mtp_identity(d, scalar, "mtp")
    widths = {str(w): 0 for w in range(2, 9)}
    drafted = accepted = tokens = 0
    times = []
    check(len(d["rows"]) == 450, "Missing MTP requests")
    for i, (row, result, cache, prompt) in enumerate(
        zip(
            d["rows"],
            scalar["results"],
            scalar["cache"],
            scalar["prompts"],
            strict=True,
        )
    ):
        check(
            type(row["index"]) is int
            and row["index"] == i
            and row["prompt"] == prompt
            and row["digest"] == ev.fingerprint([result, cache])
            and positive(row["seconds"]),
            "MTP changed the token, score or cache record",
        )
        proposal(row, result)
        for width in row["checked"]:
            widths[str(width + 1)] += 1
        tokens += result["length"]
        drafted += sum(row["drafted"])
        accepted += sum(row["accepted"])
        times.append(row["seconds"])
    checked = sum((int(w) - 1) * v for w, v in widths.items())
    check(0 < accepted <= checked <= drafted, "MTP did not run")
    seconds = math.fsum(times)
    return {
        "requests": len(d["rows"]),
        "tokens": tokens,
        "logits": tokens * ev.V,
        "widths": widths,
        "drafted": drafted,
        "checked": checked,
        "accepted": accepted,
        "acceptance": accepted / checked,
        "target_calls": tokens - accepted,
        "scalar_seconds": math.fsum(scalar["seconds"]),
        "mtp_seconds": seconds,
        "scalar_ratio": math.fsum(scalar["seconds"]) / seconds,
    }


def boundaries(record, manifest):
    """The full replay and every instrumented run must share the short prefix."""
    check(
        record["sources"]
        == sources(("bounds.py", "grouped.py", "device.rs", "device.ptx"))
        and record["codec"] == sha(HERE.parent / "mx-expert" / "codec.py")
        and record["bank"] == manifest[0]["sha256"],
        "Changed boundary harness",
    )
    full = record["full"]
    prompts = (13, 16, 17, 31, 32, 33, 63, 64, 65, 255, 256, 257, 2048, 32768)
    check(
        set(full) == {*(str(i) for i in range(1, 17)), "schedules", "prefill", "oracle"}
        and full["schedules"] == 42
        and set(full["prefill"]) == set(map(str, prompts)),
        "Missing boundary shapes",
    )
    check(
        record["quick"] == {"schedules": 42, "1": full["1"][:2]}, "Changed quick replay"
    )
    for i in range(1, 17):
        tests = full[str(i)]
        check(len(tests) == len(set(tests)) == 6, "Repeated graph input")
        for x in tests:
            ev.sha(x)
    for x in full["prefill"].values():
        ev.sha(x)
    t = full["oracle"]
    check(
        t["index"] == [0, 1, 31, 32, 127, 128, 254, 255]
        and len(t["matrices"]) == len(set(t["matrices"])) == 16
        and set(t["fp32"]) == {"up", "down"},
        "Missing CPU controls",
    )
    for x in [*t["matrices"], *t["fp32"].values(), t["output"]]:
        ev.sha(x)
    logs = record["sanitizers"]
    check(
        set(logs) == {"memcheck", "initcheck", "racecheck", "synccheck"},
        "Incomplete sanitizer run",
    )
    for tag, log in logs.items():
        check(
            log["result"] == record["quick"]
            and log["summary"]
            == (
                "RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)"
                if tag == "racecheck"
                else "ERROR SUMMARY: 0 errors"
            ),
            "Failed sanitizer check",
        )
    return {
        "schedules": 42,
        "replays": 16 * 6,
        "per_replay": 7,
        "prompts": list(prompts),
        "oracle_matrices": 16,
        "bf16_values": sum(range(1, 17)) * 6 * 8 * 2048,
        "sanitizers": sorted(logs),
    }


def expansion(d, scalar):
    check(
        d["mode"] == "expanded"
        and d["reference_source"] == sha(HERE / "expanded.py")
        and d["scalar"] == scalar["verified"]
        and len(d["rows"]) == 450,
        "Wrong reference run",
    )
    for field in (
        "model",
        "revision",
        "build",
        "sources",
        "weights",
        "split",
        "host",
        "gpu",
        "torch",
        "cuda",
        "seed",
        "torch_git",
        "driver",
        "sm",
    ):
        check(d[field] == scalar[field], f"Different reference {field}")
    tokens = state = 0
    times = []
    for i, (m, row, cache, prompt) in enumerate(
        zip(
            d["rows"],
            scalar["results"],
            scalar["cache"],
            scalar["prompts"],
            strict=True,
        )
    ):
        check(
            type(m["index"]) is int
            and m["index"] == i
            and m["prompt"] == prompt
            and m["digest"] == ev.fingerprint([row, cache])
            and positive(m["seconds"]),
            "Changed reference output, logits, cache or input",
        )
        tokens += row["length"]
        if row["length"] > 1:
            state += cache_size(cache, prompt + row["length"] - 1)
        else:
            check(cache is None, "Unexpected cache")
        times.append(m["seconds"])
    return {
        "requests": len(times),
        "tokens": tokens,
        "logits": tokens * ev.V,
        "cache": state,
        "seconds": math.fsum(times),
        "ratio": math.fsum(times) / math.fsum(scalar["seconds"]),
    }


def schedule_times(rows):
    """Report both execution orders relative to the same immediate policy."""
    result = {}
    for group in ("two", "continued", "other"):
        result[group] = {}
        for mode in ("usual", "later"):
            times = [(a, b) for g, first, a, b in rows if g == group and first == mode]
            before = math.fsum(a for a, _ in times)
            after = math.fsum(b for _, b in times)
            result[group][mode] = {
                "pairs": len(times),
                "usual": before,
                "later": after,
                "faster": sum(a > b for a, b in times),
                "reduction": 1 - after / before if times else None,
            }
    check(
        sum(v["pairs"] for r in result.values() for v in r.values()) == len(rows),
        "Unknown condition",
    )
    return result


def letter(doc, scalar, baseline):
    """Recompute each paired timing with independent order and prefix checks."""
    mtp_identity(doc, scalar, "letter")
    check(
        doc["letters"] == [32, 33, 34, 35]
        and doc["policy"] == sources(("choice.py", "policy.py"))
        and len(doc["rows"]) == 450,
        "Wrong first-token policy",
    )
    traces = ("drafted", "checked", "accepted")

    def signature(item):
        return [item[k] for k in traces]

    def row_digest(i):
        return ev.fingerprint([scalar["results"][i], scalar["cache"][i]])

    for i, trial in zip((0, 12, 66, 250, 251), doc["warm"], strict=True):
        check(
            trial["index"] == i
            and trial["first"] == doc["rows"][i]["samples"][0]["first"],
            "Unexpected warmup",
        )
        for key in ("native", "control", "later"):
            sample = trial[key]
            check(
                sample["digest"] == row_digest(i) and positive(sample["seconds"]),
                "Warm result changed",
            )
            if key != "later":
                check(
                    signature(sample) == signature(baseline["rows"][i]),
                    "Baseline draft changed",
                )
            proposal(
                sample,
                scalar["results"][i],
                start=2 if key == "later" and trial["first"] in doc["letters"] else 1,
            )
    all_rows = []
    paired = []
    order_pairs = []
    indices = dict.fromkeys(holdout.LIMITS, 0)
    for i, (row, r, old) in enumerate(
        zip(doc["rows"], scalar["results"], baseline["rows"], strict=True)
    ):
        k = r["task"]
        n = indices[k]
        indices[k] += 1
        order = ("usual", "later") if n % 2 == 0 else ("later", "usual")
        if k == "kmmlu":
            order = order + order[::-1]
        runs = row["samples"]
        check(
            len(runs) == len(order) and type(row["index"]) is int and row["index"] == i,
            "Request sequence",
        )
        f = runs[0]["first"]
        check(type(f) is int and 0 <= f < ev.V, "First token")
        hit = 32 <= f <= 35
        short = r["length"] == 2 and r["eos"]
        if short:
            check(
                r["output_sha256"]
                in [ev.fingerprint([f, eos]) for eos in (248044, 248046)],
                "Wrong two-token generation",
            )
        if k == "kmmlu":
            check(not r["first"] or hit, "Unexpected letter score")
            if hit:
                check(
                    r["first"] == r["choice"]
                    and f == 32 + max(range(4), key=r["option_logits"].__getitem__),
                    "Wrong top letter",
                )
        digest = row_digest(i)
        samples = {}
        for variant, trial in zip(order, runs, strict=True):
            delayed = hit and variant == "later"
            check(
                trial["policy"] == variant
                and trial["first"] == f
                and trial["deferred"] is delayed
                and trial["primed"] is (r["length"] > 1 + int(delayed))
                and trial["digest"] == old["digest"] == digest
                and positive(trial["seconds"]),
                "Policy, time, token, logits or cache",
            )
            proposal(trial, r, start=1 + int(delayed))
            if not delayed:
                check(signature(trial) == signature(old), "Unrelated proposal changed")
            samples.setdefault(variant, []).append(trial)
        item = {
            "task": k,
            "hit": hit,
            "two": short,
            "n": r["length"],
            "initial_scalar": scalar["seconds"][i],
            "initial_mtp": old["seconds"],
        }
        for key, series in samples.items():
            check(
                all(signature(it) == signature(series[0]) for it in series),
                "Repeated schedule changed",
            )
            item[key] = math.fsum(it["seconds"] for it in series) / len(series)
            for step in traces:
                item[key + "_" + step] = sum(series[0][step])
        all_rows.append(item)
        # In ABBA / BAAB, both orders contain exactly the same questions.
        # Keep each pair together. In the math groups each question ran once
        # per variant so the two orders can have different difficulty.
        for j in range(0, len(runs), 2):
            pair = runs[j : j + 2]
            us = {x["policy"]: x["seconds"] for x in pair}
            group = "two" if short else "continued" if hit else "other"
            order_pairs.append((group, pair[0]["policy"], us["usual"], us["later"]))
        for a, b in zip(samples["usual"], samples["later"], strict=True):
            paired.append((a["seconds"], b["seconds"], short))
    check(len(paired) == 700, "Expected 1,400 timing calls")

    def stats(rows):
        before = [row["usual"] for row in rows]
        after = [row["later"] for row in rows]
        return {
            "n": len(rows),
            "usual": math.fsum(before),
            "later": math.fsum(after),
            "reduction": 1 - math.fsum(after) / math.fsum(before) if before else None,
            "median_delta_ms": 1000
            * median(x - y for x, y in zip(before, after, strict=True))
            if before
            else None,
            "faster": sum(x > y for x, y in zip(before, after, strict=True)),
            "tokens": sum(row["n"] for row in rows),
            "initial_scalar": math.fsum(r["initial_scalar"] for r in rows),
            "initial_mtp": math.fsum(r["initial_mtp"] for r in rows),
            "initial_mtp_faster": sum(
                r["initial_scalar"] > r["initial_mtp"] for r in rows
            ),
            **{
                mode + "_" + k: sum(r[mode + "_" + k] for r in rows)
                for mode in ("usual", "later")
                for k in traces
            },
        }

    return {
        "requests": len(all_rows),
        "timed": 2 * len(paired),
        "pairs": len(paired),
        "by_order": schedule_times(order_pairs),
        "two_pairs": sum(two for _, _, two in paired),
        "two_faster": sum(two and x > y for x, y, two in paired),
        "all": stats(all_rows),
        "letter": stats([r for r in all_rows if r["hit"]]),
        "short": stats([r for r in all_rows if r["two"]]),
        "continued": stats([r for r in all_rows if r["hit"] and not r["two"]]),
        "other": stats([r for r in all_rows if not r["hit"]]),
        "tasks": {k: stats([r for r in all_rows if r["task"] == k]) for k in indices},
    }


def references():
    """Check the two independent answer logs before scoring the W4 sample."""
    docs = []
    for name, identity in (
        (
            "holdout/reference",
            "0c8dc07c5d64a0a775f302a85b9651c37abccf58989d8f79a4b6a777497c92b3",
        ),
        (
            "expert-answers/ring-mid-draft",
            "2549edf3bc0100716e2a0b61c8340c6c9b1e54346ca2e4b618e62bccfc79eadf",
        ),
    ):
        doc = ev.read(ev.OUT.parent / (name + ".json"))
        check(
            doc.pop("verified") == identity == ev.fingerprint(doc),
            "Changed baseline " + name,
        )
        docs.append(doc)
    return docs[0], docs[1]["answers"]


def clocks(scalar, expanded, proposal_run):
    """Summarize per-request validation times only after checking all three passes."""
    groups = {k: [] for k in (*holdout.LIMITS, "all")}
    for row, t, plain, mtp in zip(
        scalar["results"],
        scalar["seconds"],
        expanded["rows"],
        proposal_run["rows"],
        strict=True,
    ):
        triple = (plain["seconds"], t, mtp["seconds"])
        check(all(positive(x) for x in triple), "Invalid comparison clock")
        groups[row["task"]].append(triple)
        groups["all"].append(triple)
    check(
        {k: len(v) for k, v in groups.items()}
        == {"kmmlu": 250, "ko": 100, "en": 100, "all": 450},
        "Expected all three tasks",
    )

    def describe(series):
        a, b, c = zip(*series, strict=True)
        tracks = {}
        for key, durations in zip(
            ("expanded", "scalar", "mtp"), (a, b, c), strict=True
        ):
            tracks[key] = {
                "seconds": math.fsum(durations),
                "median_ms": 1000 * median(durations),
                "p95_ms": 1000 * sorted(durations)[(95 * len(durations) - 1) // 100],
            }
        return {
            "n": len(series),
            "clocks": tracks,
            "scalar_faster": sum(y < x for x, y in zip(a, b, strict=True)),
            "mtp_faster": sum(z < y for y, z in zip(b, c, strict=True)),
            "scalar_ratio": math.fsum(a) / math.fsum(b),
            "mtp_ratio": math.fsum(b) / math.fsum(c),
        }

    return {k: describe(v) for k, v in groups.items()}


def context(ref, answers):
    """Use the existing subject-stratified, language-paired diagnostic."""
    import lane_quality_check

    return lane_quality_check.contrasts(
        {"bf16": ref}, answers["results"], controls=("bf16",)
    )["bf16"]


def audit(path, git=False):
    manifest = ev.read(path / "manifest.json")
    identity = sha(path / "manifest.json")
    refs, peer = references()
    anchors = ev.read(ev.OUT.parent / "hf-mx-operands/3-staged.json")
    smoke = ev.read(path / "smoke.json")
    answers = ev.read(path / "score.json")
    probe = ev.read(path / "mtp-smoke.json")
    fast = ev.read(path / "mtp.json")
    expanded = ev.read(path / "expanded.json")
    deferred = ev.read(path / "letter.json")
    for d in (smoke, answers, probe, fast, expanded, deferred):
        attest(d, identity, git)
    return {
        "weights": weights(manifest),
        "boundaries": boundaries(ev.read(path / "bounds.json"), manifest),
        "single": micro(ev.read(path / "single.json"), manifest, anchors),
        "smoke": parity(smoke, refs, peer),
        "assessment": quality(answers, refs, peer),
        "reference": expansion(expanded, answers),
        "mtp_smoke": mtp_smoke(probe, smoke),
        "mtp": mtp_answers(fast, answers),
        "latency": clocks(answers, expanded, fast),
        "letter": letter(deferred, answers, fast),
        "diagnostics": context(refs, answers),
        "records": {
            name: sha(path / (name + ".json"))
            for name in (
                "single",
                "smoke",
                "score",
                "manifest",
                "mtp-smoke",
                "mtp",
                "expanded",
                "letter",
                "bounds",
            )
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = audit(args.folder, args.git)
    dest = args.folder / "summary.json"
    if args.write:
        with dest.open("x") as f:
            f.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    check(ev.read(dest) == result, "Summary out of date")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
