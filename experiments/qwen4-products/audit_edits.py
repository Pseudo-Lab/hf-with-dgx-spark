"""Replay every logged input offer from the confirmed prefix and audit paired times.

Only Python's standard library is required. The accepted-output and bit
comparisons use the same pinned references as the product and handoff studies.
"""

import argparse
import csv
import io
import json
import statistics
import subprocess
from pathlib import Path

import edit_plan as plan
import tasks

check = plan.check
FOLDER = plan.DATA / "code-edits"
V = 248320
EXPERIMENT = "b4284b4939bf6b1f35a502703a17df4e85ca98b5"


def overlap(ids, prompt):
    local = {tuple(prompt[i : i + 8]) for i in range(len(prompt) - 7)}
    return [
        sum(tuple(ids[i : i + 8]) in local for i in range(len(ids) - 7)),
        max(0, len(ids) - 7),
    ]


def match(prompt, ids, at, room, limit, rule):
    """Reconstruct just one offer without importing the proposal implementation."""
    check(rule in ("prompt", "code"), "No input lookup allowed")
    n = 4 if rule == "code" else 6
    history = 512 if n == 4 else 48
    if at < n or room < 7 or max(ids[at - n : at]) >= 248044:
        return
    # Search backwards from all valid starting positions. At most the eight
    # latest matches enter the tie break in either policy.
    found = []
    for j in range(len(prompt) - 7, n - 1, -1):
        if ids[at - n : at] == prompt[j - n : j]:
            size = n
            while size < min(history, j, at):
                a, b = prompt[j - size - 1], ids[at - size - 1]
                if a != b or a >= 248044:
                    break
                size += 1
            found.append((size, j))
            if len(found) == 8:
                break
    if not found:
        return
    best = max(a for a, _ in found)
    tied = [b for a, b in found if a == best]
    threshold = (
        ((12, 31), (28, 63), (56, 127), (160, 255), (384, 511))
        if n == 4
        else ((12, 31), (32, 127))
    )
    width = max([15] + [k for hits, k in threshold if best >= hits])
    for w in (511, 255, 127, 63, 31, 15, 7):
        if w > min(width, room, limit - 1, len(prompt) - max(tied)):
            continue
        piece = prompt[tied[0] : tied[0] + w]
        if max(piece) < 248044 and all(prompt[s : s + w] == piece for s in tied[1:]):
            return tied[0], piece


def verify_history(x, history, profile, rule, *, capacity=None):
    ids, src = x["ids"], x["prompt"]
    limit = plan.LIMITS[profile]
    if capacity is not None:
        check(
            type(capacity) is int
            and capacity in (128, 512, 1024)
            and capacity <= limit,
            "Unsupported verification capacity",
        )
        limit = capacity
    check(isinstance(history, list), "Bad history")
    tally = {
        "calls": len(history),
        "accepted": 0,
        "offers": 0,
        "drafted_input": 0,
        "accepted_input": 0,
        "largest_input": 0,
        "over_127": 0,
        "verified_rows": 0,
        "discarded_rows": 0,
        "discarded_input": 0,
        "long_drafted": 0,
        "long_accepted": 0,
        "empty_input": 0,
    }
    at = 1
    for row in history:
        check(type(row) is list and len(row) == 5, "Malformed event")
        d, k, m, c, start = row
        room = tasks.LIMIT - at - 1
        check(
            all(type(v) is int for v in row[:4])
            and 1 <= k <= d <= room
            and (d <= 7 or d + 1 in (16, 32, 64, 128, 256, 512, 1024))
            and d < limit
            and 0 <= m <= k
            and 0 <= c < k
            and at + m < len(ids),
            "Invalid speculation block",
        )
        check(
            (c == 0 and d <= 7) or (c >= 3 and c + 1 == k == d),
            "Unexpected proposal size",
        )
        if start is not None:
            check(
                type(start) is int and rule != "answer" and d == k == c + 1,
                "Invalid input span",
            )
            span = match(src, ids, at, room, limit, rule)
            check(
                span is not None and span[0] == start and len(span[1]) == k,
                "Wrong input proposal",
            )
            seq = span[1]
            check(
                ids[at : at + m] == seq[:m] and (m == k or ids[at + m] != seq[m]),
                "Not the first mismatch",
            )
            tally["discarded_input"] += k - m
            tally["empty_input"] += int(m == 0)
            if k > 127:
                tally["long_drafted"] += k
                tally["long_accepted"] += m
            tally["offers"] += 1
            tally["drafted_input"] += k
            tally["accepted_input"] += m
            tally["largest_input"] = max(tally["largest_input"], k)
            tally["over_127"] += int(k > 127)
        elif c and rule != "answer":
            check(
                match(src, ids, at, room, limit, rule) is None, "Uncredited input offer"
            )
        # One target row remains useful at the first mismatch, or gives
        # the bonus after a full match. Only rows after that are unused.
        tally["verified_rows"] += k + 1
        tally["discarded_rows"] += k - m
        tally["accepted"] += m
        at += m + 1
    check(at == len(ids) or at + 1 == len(ids) == tasks.LIMIT, "Incomplete trace")
    check(
        tally["verified_rows"] - tally["discarded_rows"] == at - 1
        and tally["discarded_rows"] >= tally["discarded_input"]
        and tally["discarded_input"] == tally["drafted_input"] - tally["accepted_input"]
        and tally["long_drafted"] <= tally["drafted_input"]
        and tally["long_accepted"] <= tally["accepted_input"],
        "Incorrect count of unused target positions",
    )
    return tally


def fingerprint(path):
    return tasks.digest(path.read_bytes())


def evidence(d, profile, source, updates, git):
    inputs, weights = plan.fixtures(profile, source, updates)
    check(
        d["commit"] == EXPERIMENT and d["finished"] is True and d["arm"] == profile,
        "Incorrect run",
    )
    check(
        d["gpu"] == "NVIDIA GB10"
        and d["sm"] == [12, 1]
        and d["arch"] == "aarch64"
        and d["revision"] == tasks.REV
        and d["cache_sha256"] == weights,
        "Changed platform or weights",
    )
    check(
        len(d["build"]) == 4
        and all(
            v["kernel"] == {"commit": EXPERIMENT, "dirty": False}
            and not v["kernel-builder"]["dirty"]
            for v in d["build"].values()
        ),
        "Inconsistent build",
    )
    check(
        d["flags"] == plan.FLAGS[profile]
        and d["limit"] == tasks.LIMIT
        and d["warm_tokens"] == 32
        and d["warm_input"] == plan.read(source / profile / "run.json")["warm_input"]
        and d["prepare_ns"] > 0,
        "Unexpected configuration",
    )
    expected = (
        list(range(2, 9))
        + [16, 32, 64, 128]
        + ([256, 512, 1024] if profile != "channel4" else [])
    )
    check(d["widths"] == expected, "Changed verifier shapes")
    check(d["inputs"] == [plan.dimensions(q) for q in inputs], "Different workload")
    check(
        len(d["sources"]) == 15 and all(len(x) == 64 for x in d["sources"].values()),
        "Missing sources",
    )
    if git:
        for path, digest in d["sources"].items():
            check(
                not Path(path).is_absolute() and ".." not in Path(path).parts,
                "Expected repository path",
            )
            raw = subprocess.check_output(
                ["git", "show", EXPERIMENT + ":" + path], cwd=plan.ROOT
            )
            check(digest == tasks.digest(raw), "Source hash mismatch")
    for filename in ("edit_plan.py", "run_edits.py", "tasks.py", "run.py"):
        name = "experiments/qwen4-products/" + filename
        check(
            d["sources"][name] == fingerprint(plan.ROOT / name),
            "Changed experiment code",
        )
    keys = {}
    check(
        [(v["index"], v["rule"]) for v in d["proofs"]] == plan.proof_order(),
        "Missed proof",
    )
    for row in d["proofs"]:
        index, policy = row["index"], row["rule"]
        x = inputs[index]
        check(
            row["proof"] == x["gold"]
            and type(row["audit_ns"]) is int
            and row["audit_ns"] > 0,
            "Different tokens, logits or cache",
        )
        trace = row["history"]
        keys[index, policy] = (
            plan.digest(trace),
            verify_history(x, trace, profile, policy),
        )
    check(
        [(v["index"], v["rule"]) for v in d["timed"]] == plan.order(),
        "Wrong trial order",
    )
    log = []
    for step, row in enumerate(d["timed"]):
        index, policy = row["index"], row["rule"]
        x = inputs[index]
        stamp, tally = keys[index, policy]
        times = [row[name] for name in ("first_ns", "last_ns", "total_ns", "outer_ns")]
        check(
            all(type(x) is int and x > 0 for x in times) and times == sorted(times),
            "Bad time series",
        )
        check(
            row["trace"] == stamp
            and row["output"] == x["gold"]["output"]
            and row["cache"] == plan.digest(x["gold"]["cache"]),
            "Timed output or trace mismatch",
        )
        log.append(
            {
                "profile": profile,
                "round": 1 + int(step >= len(d["timed"]) // 2),
                "position": step + 1,
                "app": x["case"],
                "phase": x["kind"],
                "rule": policy,
                "in_tokens": len(x["prompt"]),
                "tokens": len(x["ids"]),
                **{k: row[k] for k in ("first_ns", "last_ns", "total_ns", "outer_ns")},
                **tally,
            }
        )
    return inputs, log


def stats(rows):
    check(len(rows) > 0, "No measurements")
    results = {}
    for k in plan.RULES:
        group = [r for r in rows if r["rule"] == k]
        nums = (
            "tokens",
            "total_ns",
            "calls",
            "offers",
            "accepted",
            "accepted_input",
            "drafted_input",
            "over_127",
            "verified_rows",
            "discarded_rows",
            "discarded_input",
            "long_drafted",
            "long_accepted",
            "empty_input",
        )
        counts = {n: sum(v[n] for v in group) for n in nums}
        counts.update(
            median_first_ns=statistics.median(v["first_ns"] for v in group),
            ns_by_round=[
                sum(v["total_ns"] for v in group if v["round"] == j) for j in (1, 2)
            ],
            n=len(group),
            largest_input=max(t["largest_input"] for t in group),
            tps=round(counts["tokens"] * 1e9 / counts["total_ns"], 4),
        )
        results[k] = counts
    check(len({v["tokens"] for v in results.values()}) == 1, "Change of output length")
    paired = {}
    for x in rows:
        key = (x["app"], x["phase"], x["round"])
        paired.setdefault(key, {})[x["rule"]] = x["total_ns"]
    for k in ("answer", "prompt"):
        results[k]["code_faster"] = sum(e["code"] < e[k] for e in paired.values())
        results[k]["speedup"] = round(
            results[k]["total_ns"] / results["code"]["total_ns"], 6
        )
    return results


def summarize(folder, source, updates, git):
    out = {}
    all_rows = []
    for p in plan.PROFILES:
        f = folder / (p + ".json")
        qs, rows = evidence(plan.read(f), p, source, updates, git)
        n = sum(len(x["ids"]) for x in qs)
        summary = {
            "all": stats(rows),
            "development": stats([r for r in rows if r["phase"] != "handoff"]),
            "revisions": stats([r for r in rows if r["phase"] in ("change", "repair")]),
        }
        for phase in plan.CATEGORIES:
            summary[phase] = stats([r for r in rows if r["phase"] == phase])
        per_request = []
        for q in qs:
            one = [r for r in rows if r["phase"] == q["kind"] and r["app"] == q["case"]]
            check(len(one) == 6, "Missing policy pair")
            per_request.append(
                {
                    "case": q["case"],
                    "kind": q["kind"],
                    "input_windows": overlap(q["ids"], q["prompt"]),
                    "times": stats(one),
                }
            )
        out[p] = {
            "file": fingerprint(f),
            "requests": per_request,
            "groups": summary,
            "unique_tokens": n,
            "unique_logits": n * V,
            "unique_cache": sum(
                v["elements"] for q in qs for v in q["gold"]["cache"].values()
            ),
        }
        all_rows.extend(rows)
    return out, all_rows


def seconds(ns):
    return f"{ns // 10**9}.{ns % 10**9:09}"


def same_round(a, b, digits):
    """Nearest, ties to even. Keep integer nanoseconds throughout."""

    def rounded(n):
        scale = 10 ** (9 - digits)
        q, r = divmod(n, scale)
        return q + int(2 * r > scale or (2 * r == scale and q % 2))

    return int(rounded(a) == rounded(b))


def paired_times(folder, source, updates, field):
    check(field in ("rule", "mode"), "Specify proposal or selection")
    pool = []
    for profile in ("bf16", "w3", "channel4"):
        queries, _ = plan.fixtures(profile, source, updates)
        timed = plan.read(folder / (profile + ".json"))["timed"]
        check(len(timed) == 72, "Missing crossover")
        for i, (r, s) in enumerate(zip(timed[:36], reversed(timed[36:]), strict=True)):
            q = queries[r["index"]]
            check(
                r[field] == s[field]
                and r["index"] == s["index"]
                and r["output"] == s["output"] == q["gold"]["output"]
                and r["cache"] == s["cache"] == plan.digest(q["gold"]["cache"])
                and r["trace"] == s["trace"],
                "Different request, output, cache or history in reversed run",
            )
            a, b = r["total_ns"], s["total_ns"]
            gap = abs(a - b)
            pool.append(
                {
                    "profile": profile,
                    "app": q["case"],
                    "phase": q["kind"],
                    "method": r[field],
                    "order_1": i + 1,
                    "order_2": 72 - i,
                    "prompt_tokens": len(q["prompt"]),
                    "output_tokens": len(q["ids"]),
                    "total_1_ns": a,
                    "total_2_ns": b,
                    "total_1_s": seconds(a),
                    "total_2_s": seconds(b),
                    "absolute_difference_ns": gap,
                    "absolute_difference_ms": f"{gap // 10**6}.{gap % 10**6:06}",
                    "first_token_1_ns": r["first_ns"],
                    "first_token_2_ns": s["first_ns"],
                    "outer_1_ns": r["outer_ns"],
                    "outer_2_ns": s["outer_ns"],
                    "same_rounded_second": same_round(a, b, 0),
                    "same_rounded_01s": same_round(a, b, 1),
                    "same_rounded_001s": same_round(a, b, 2),
                    "same_rounded_ms": same_round(a, b, 3),
                    "same_raw": int(a == b),
                    "output_sha256": r["output"],
                    "cache_sha256": r["cache"],
                    "history_sha256": r["trace"],
                }
            )
    check(
        len({(r["profile"], r["app"], r["phase"], r["method"]) for r in pool}) == 108,
        "Missing paired conditions",
    )
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(pool[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(pool)
    return buf.getvalue()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=FOLDER)
    p.add_argument("--source", type=Path, default=plan.DATA / "products")
    p.add_argument("--updates", type=Path, default=plan.DATA / "product-updates")
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    d, rows = summarize(a.folder, a.source, a.updates, a.git)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    files = {
        "summary.json": json.dumps(d, indent=2, allow_nan=False) + "\n",
        "requests.csv": buf.getvalue(),
        "pairs.csv": paired_times(a.folder, a.source, a.updates, "rule"),
    }
    for key, body in files.items():
        path = a.folder / key
        if a.write:
            path.write_bytes(body.encode())
        check(path.read_bytes() == body.encode(), "Stale result " + key)
    for k, item in d.items():
        print(
            k,
            item["unique_tokens"],
            "unique generated tokens",
            item["groups"]["all"]["answer"]["speedup"],
            "relative to answer-only",
        )
    print(len(rows), "timed records checked")


if __name__ == "__main__":
    main()
