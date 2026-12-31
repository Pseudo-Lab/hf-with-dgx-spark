"""Audit the response bytes, interactions, entire generation and workload costs.

Default mode uses the Python standard library only. With --tokenizer, also
reconstruct the chat token IDs and decode each saved ID list from the local
checkpoint. --git compares experiment sources with their recorded commits.
"""

import argparse
import hashlib
import json
import re
import struct
import subprocess
from pathlib import Path

import rubric
import tasks

ROOT = tasks.HERE.parents[1]
FOLDER = ROOT / "reports/qwen4-gb10/gb10-01/products"
EOS = (248044, 248046)
V = 248320
KINDS = {
    "keys": 10,
    "values": 10,
    "groups": 10,
    "tail": 10,
    "conv": 32,
    "recurrent": 30,
    "length": 30,
}
SIDES = ("w3", "channel4")
PEERS = ("sparkles", "hibana")
ARMS = tasks.ARMS + ("hibana",)
PROFILES = {
    "native": [],
    "bf16": ["--spark-1024", "bf16"],
    "w3": ["--spark-1024", "w3"],
    "channel4": [
        "--engine",
        "stream",
        "--capacity",
        "32768",
        "--rust-int8-mtp7",
        "--series-suffix",
        "--mtp-thresholds",
        "0.33",
        "0.60",
        "--draft-ko-prefix",
        "65536",
        "--rust-shortlist",
    ],
    "w3-scalar": [
        "--engine",
        "stream",
        "--capacity",
        "32768",
        "--rust-int8",
        "--rust-delta",
        "--rust-ple",
    ],
    "channel4-scalar": [
        "--engine",
        "stream",
        "--capacity",
        "32768",
        "--rust-int8",
        "--rust-delta",
        "--rust-ple",
    ],
    "sparkles": ["df"],
    "hibana": ["fast", "12"],
}
PINS = {
    "tasks.py": "7fff78ba955d9ccf2f12cd197764a7dad1469348b7063cf86d0f856a9287071d",
    "rubric.py": "04815d502c32650340c7222ec3b99d26d7bc6900997d184315ca397b66fd3b23",
    "flows.py": "d13354ebe3b4e36da9f10e7381895a8f2abe4b10e11829bf318423016da042fe",
    "acceptance.py": "17026db86e92bb7944e647327cefc9b53bdee537d9ede005ff748697e0190f41",
    "browser.sh": "5f6abfa8bf37072a46418daced3f6dc5bae64fe5d3f1db8e4e9e95d5ecdb12bb",
    "run.py": "d162f3a10fa7a78791cd2570398723e0aa1e73acefe9c2d87f3f61f80601357d",
    "build_peer.py": "bb7684a1c6b9156bf613610a9b5c75192aca370131a555a104fff77e2676fd99",
    "fast_worker.py": "6e4580793fa12845a43fcc34ef06f1c818d4418b428c33fbae01bc5a9e2d64aa",
    "extra_peer.py": "cb6bab8c9756e2295185a5c784ec6c8d88fd3adb89f22ebdca1bb7c4203d5f36",
    "continuity.py": "c0fe936019dc3ddfc40b10cee1cabf5ed183dae6fefcb1bb0718f619025e006f",
}


def check(accept, why):
    if not accept:
        raise ValueError(why)


def load(p):
    return json.loads(p.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def valid_hash(v):
    return isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) is not None


def token_digest(ids):
    return tasks.digest(json.dumps(ids).encode())


def integer(n):
    return type(n) is int and n > 0


def assessment(site, case, turn, text, source):
    a = load(site / "assessment.json")
    check(
        a["case"] == case and a["turn"] == turn and a["source"] == source,
        "Incorrect assessment identity",
    )
    doc = tasks.extract(text)
    check(
        a["strict_response"] is (doc is not None and text.strip() == doc),
        "Document boundary changed",
    )
    expected = [k for k, v in a["passed"].items() if not v]
    check(
        set(expected) == set(a["failures"])
        and a["feedback"] == rubric.feedback(case, turn, a["passed"]),
        "Assessment mismatch",
    )
    check(integer(a["eval_ns"]), "Missing test duration")
    check(a["chrome"] and len(a["chrome"].split(".")) >= 2, "Missing browser")
    if doc is None:
        check(
            a["document"] is None and not a["views"] and not any(a["passed"].values()),
            "Partial HTML credited",
        )
        return a
    check(
        (site / "product.html.txt").read_bytes() == doc.encode()
        and a["document"] == tasks.digest(doc.encode()),
        "Edited product",
    )
    check(a["passed"]["clean"] is (not a["browser_issues"]), "Changed browser issues")
    check(set(a["views"]) == {"desktop", "mobile"}, "Missing capture")
    for key, w, h in [("desktop", 1360, 920), ("mobile", 390, 844)]:
        v = a["views"][key]
        png = (site / (key + ".png")).read_bytes()
        check(
            png[:8] == b"\x89PNG\r\n\x1a\n" and tasks.digest(png) == v["sha256"],
            "Image hash",
        )
        pw, ph = struct.unpack(">II", png[16:24])
        check(
            (v["width"], v["height"]) == (w, h) and pw == w and h <= ph <= 2700,
            "Wrong viewport",
        )
        if a["passed"][key]:
            check(v["scrollWidth"] <= w + 1, "Horizontal overflow")
    return a


def proof(p, data):
    ids = data["output_ids"]
    check(
        p["tokens"] == len(ids)
        and p["eos"] is data["eos"]
        and p["output"] == token_digest(ids)
        and valid_hash(p["logits"]),
        "Bad generation proof",
    )
    cache = data["cache"]
    check(
        cache == p["cache"] and set(cache) == set(KINDS),
        "Missing or changed final state",
    )
    for key, v in cache.items():
        check(
            v["tensors"] == KINDS[key]
            and type(v["elements"]) is int
            and v["elements"] >= 0
            and valid_hash(v["sha256"]),
            "Invalid cache fingerprint",
        )
    return sum(x["elements"] for x in cache.values())


def validate_run(d, arm, git):
    expected_rev = (
        "a8f2459236dedc3c00c51079ea242b6427e3ae98"
        if arm == "hibana"
        else "03bda930962613391d65ff32ac9f4dc69599fc38"
    )
    check(
        d["commit"] == expected_rev and d["flags"] == PROFILES[arm],
        "Unrecognized kernel revision or flags",
    )
    check(
        d["arm"] == arm
        and d["finished"] is True
        and d["revision"] == tasks.REV
        and d["limit"] == tasks.LIMIT
        and d["warm_tokens"] == 32,
        "Changed configuration",
    )
    check(
        d["gpu"] == "NVIDIA GB10" and d["sm"] == [12, 1] and d["arch"] == "aarch64",
        "Wrong hardware",
    )
    check(
        re.fullmatch("[0-9a-f]{40}", d["commit"]) and integer(d["prepare_ns"]),
        "Missing build",
    )
    check(all(valid_hash(x) for x in d["sources"].values()), "Missing sources")
    if git:
        for key, digest in d["sources"].items():
            check(
                not Path(key).is_absolute() and ".." not in Path(key).parts,
                "Source must be a repository path",
            )
            blob = subprocess.check_output(
                ["git", "show", d["commit"] + ":" + key], cwd=ROOT
            )
            check(tasks.digest(blob) == digest, "Source mismatch " + key)
    for name, value in PINS.items():
        if arm != "hibana" and name in (
            "fast_worker.py",
            "extra_peer.py",
            "continuity.py",
        ):
            continue
        check(
            d["sources"].get("experiments/qwen4-products/" + name) == value,
            "Unknown source " + name,
        )
    if arm == "hibana":
        peer = d["peer"]
        check(
            peer["version"] == "4073e1ff7abb5bf0632420f66b09fe9a9e75f5a0"
            and peer["target"] == "7d83fac3c8f038eebf69d6373e332853fb5001a7"
            and peer["experts"] == "4c786e3ed901beeb9f6b9c5f6fcf13f19f45fb68"
            and peer["draft"] == "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
            and peer["recipe"]
            == "8fe0ecbdaad4ff7923902bade03fb2e2d1d7e34c35c2ae7f29771058a32e5731"
            and peer["depth"] == 12
            and peer["max_context"] == 16384
            and peer["moe_budget"] == [20, 64],
            "Different Hibana profile",
        )
    elif arm == "sparkles":
        check(
            d["peer"]["revision"] == "bf2a4200b581ca44c1eee9452d0b4f9660a45121"
            and d["pack"] == "9d194c4f291b8f776d1e8aa811b168bdd5c3aa5e"
            and d["draft"] == "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"
            and d["peer"]["driver"]
            == "34f9b0ff30cdcedf65c1de935ea3074651aad05bf647de8fbf23a552d5461e80",
            "Different Sparkles profile",
        )
    if arm not in ("native", *PEERS):
        check(
            len(d["build"]) == 4
            and all(
                x["kernel"] == {"commit": d["commit"], "dirty": False}
                and x["kernel-builder"]["dirty"] is False
                for x in d["build"].values()
            ),
            "Unclean kernel input",
        )
    if arm.removesuffix("-scalar") in SIDES:
        check(valid_hash(d["cache_sha256"]), "Unknown quantized target")
    else:
        check(d["cache_sha256"] is None, "Unexpected quantized target")


def one(folder, arm, tok, git):
    home = folder / arm
    record = load(home / "run.json")
    validate_run(record, arm, git)
    expected = []
    results = {}
    for case in tasks.CASES:
        prior = None
        feedback = ()
        attempts = []
        for turn in (1, 2, 3):
            check(len(expected) < len(record["attempts"]), "Missing model attempt")
            trial = record["attempts"][len(expected)]
            expected.append((case, turn))
            check(
                (trial["case"], trial["turn"]) == (case, turn), "Changed attempt order"
            )
            place = home / case / f"r{turn}"
            raw = place / "tokens.json"
            site = place / "browser"
            check(
                trial["raw"] == sha(raw)
                and trial["assessment"] == sha(site / "assessment.json"),
                "Changed attempt files",
            )
            data = load(raw)
            text = (place / "response.txt").read_bytes().decode()
            request = tasks.prompt(case, turn, prior, feedback)
            check(
                (data["case"], data["turn"]) == (case, turn)
                and tasks.digest(request.encode()) == data["request"]
                and tasks.digest(text.encode()) == data["response"],
                "Wrong brief or response",
            )
            src = data["input_ids"]
            ids = data["output_ids"]
            check(
                0 < len(src) <= 32768 - tasks.LIMIT
                and 1 <= len(ids) <= tasks.LIMIT
                and all(
                    type(t) is int and 0 <= t < V for row in (src, ids) for t in row
                ),
                "Invalid token",
            )
            check(
                data["eos"] is (ids[-1] in EOS)
                and (data["eos"] or len(ids) == tasks.LIMIT)
                and not set(ids[:-1]).intersection(EOS),
                "Stop condition",
            )
            if tok is not None:
                check(
                    tasks.encode(tok, request) == src
                    and tok.decode(
                        ids,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    == text,
                    "Tokenizer changed",
                )
            test = assessment(site, case, turn, text, data["response"])
            stats = data["timing"]
            check(
                integer(stats["total_ns"])
                and integer(trial["test_ns"])
                and trial["test_ns"] >= test["eval_ns"],
                "Measurement error",
            )
            cache_values = 0
            if arm not in PEERS:
                check(
                    0 < stats["first_ns"] <= stats["last_ns"] <= stats["total_ns"]
                    and integer(trial["audit_ns"]),
                    "Token timing",
                )
                cache_values = proof(trial["proof"], data)
            else:
                check(
                    data["cache"] is None
                    and "proof" not in trial
                    and stats["output_sha256"] == token_digest(ids)
                    and stats["ids_sha256"] == token_digest(src)
                    and stats["prompt_tokens"] == len(src)
                    and stats["output_tokens"] == len(ids),
                    "Peer proof scope",
                )
            passed = test["passed"]
            main = sorted(set(passed) - set(rubric.USABILITY))
            attempts.append(
                {
                    "turn": turn,
                    "prompt": len(src),
                    "tokens": len(ids),
                    "ns": stats["total_ns"],
                    "first_ns": stats.get("first_ns"),
                    "cache_values": cache_values,
                    "test_ns": trial["test_ns"],
                    "audit_ns": trial.get("audit_ns"),
                    "output": data["response"],
                    "document": test["document"],
                    "strict": test["strict_response"],
                    "chrome": test["chrome"],
                    "complete": test["document"] is not None,
                    "eos": data["eos"],
                    "request": data["request"],
                    "inputs": token_digest(src),
                    "generated": token_digest(ids),
                    "passed": sum(passed.values()),
                    "count": len(passed),
                    "core": sum(passed[k] for k in main),
                    "missed": sorted(test["failures"]),
                    "accepted": rubric.release(case, turn, passed),
                }
            )
            prior = text
            if turn == 2:
                feedback = test["feedback"]
                if not feedback:
                    break
        results[case] = attempts
    check(len(record["attempts"]) == len(expected), "Unreported retry")
    check(
        sorted(
            p.parent.relative_to(home).as_posix() for p in home.glob("*/r*/tokens.json")
        )
        == sorted(f"{c}/r{n}" for c, n in expected),
        "Missing trial",
    )
    return record, results


def compare_reference(reference, derived, *, scalar=False):
    check(len(reference) == len(derived) > 0, "Different attempt count")
    for a, b in zip(reference, derived, strict=True):
        check(
            (a["case"], a["turn"]) == (b["case"], b["turn"])
            and a["proof"] == b["proof"],
            "Token, logit or cache mismatch",
        )
        if not scalar:
            check(
                a["raw"] != b["raw"] or a["test_ns"] != b["test_ns"],
                "No independent timing",
            )


def totals(cases):
    check(tuple(cases) == tasks.CASES, "Missing case")
    rows = [row for group in cases.values() for row in group]
    final = [group[-1] for group in cases.values()]
    t = sum(r["ns"] for r in rows)
    browser = sum(r["test_ns"] for r in rows)
    n = sum(r["tokens"] for r in rows)
    complete = sum(r["accepted"] for r in final)
    return {
        "initial": sum(group[0]["accepted"] for group in cases.values()),
        "changed": sum(group[1]["accepted"] for group in cases.values()),
        "released": complete,
        "functional": sum(r["core"] == 13 for r in final),
        "points": sum(r["passed"] for r in final),
        "first_points": sum(group[0]["passed"] for group in cases.values()),
        "change_points": sum(group[1]["passed"] for group in cases.values()),
        "attempts": len(rows),
        "repairs": len(rows) - 6,
        "prompt": sum(r["prompt"] for r in rows),
        "tokens": n,
        "ns": t,
        "browser_ns": browser,
        "tps": round(n * 1e9 / t, 3),
        "released_hour_model": round(complete * 3.6e12 / t, 3),
        "released_hour_with_tests": round(complete * 3.6e12 / (t + browser), 3),
        "cache_values": sum(r["cache_values"] for r in rows),
        "capped": sum(not r["eos"] for r in rows),
        "strict": sum(r["strict"] for r in rows),
        "core": sum(r["core"] for r in final),
        "usable": sum(r["passed"] - r["core"] for r in final),
        "logits": n * V if all(r["cache_values"] for r in rows) else None,
    }


def second_pass(folder, result):
    """Bind each additional test to the actual first and final documents."""
    extra = load(folder / "continuity.json")
    check(
        set(extra) == {"chrome", "entries"} and isinstance(extra["chrome"], str),
        "Unknown secondary report",
    )
    expect = [(a, c) for a in ARMS for c in tasks.CASES]
    entries = extra["entries"]
    check(
        [(r["arm"], r["case"]) for r in entries] == expect,
        "Dropped or repeated secondary test",
    )
    for d in entries:
        a, c = d["arm"], d["case"]
        entry = result[a]["cases"][c]
        first = entry[0]["document"]
        last = entry[-1]["document"]
        check(
            d["turn"] == len(entry)
            and d["first"] == first
            and d["last"] == last
            and all(r["chrome"] == extra["chrome"] for r in entry),
            "Checked a different release or browser",
        )
        for kind in ("upgrade", "day"):
            allowed = (
                ("initial", "reload", "upgrade")
                if kind == "upgrade"
                else (
                    "open",
                    "six",
                    "change",
                    "remove",
                    "reopen",
                    *(f"add-{n}" for n in range(1, 7)),
                )
            )
            trial = d[kind]
            passed = trial["failure"] is None
            check(
                set(trial) == {"failure", "stage"}
                and (
                    (trial["stage"] == "complete" and passed)
                    or (
                        trial["stage"] in allowed
                        and not passed
                        and isinstance(trial["failure"], str)
                        and re.fullmatch("[a-z0-9-]+", trial["failure"])
                    )
                ),
                "Invalid secondary outcome",
            )
            if not last or (kind == "upgrade" and not first):
                check(not passed, "Nonexistent document passed")
            if (kind == "day" and not last) or (kind == "upgrade" and not first):
                check(trial["failure"] == "incomplete-document", "Missing HTML")
        trial = d["upgrade"]
        result[a].setdefault("extra", {})[c] = {
            "day": d["day"]["failure"] is None,
            "upgrade": None
            if trial["stage"] in ("initial", "reload")
            else trial["failure"] is None,
            "details": {key: d[key] for key in ("upgrade", "day")},
        }
    for raw in result.values():
        cases = raw["extra"].values()
        raw["totals"].update(
            day=sum(v["day"] for v in cases),
            upgrade_eligible=sum(v["upgrade"] is not None for v in cases),
            upgraded=sum(v["upgrade"] is True for v in cases),
            accepted_day=sum(
                raw["cases"][k][-1]["accepted"] and v["day"]
                for k, v in raw["extra"].items()
            ),
        )


def breakdown(rows):
    """Keep the last release even if the repair lost accepted features."""
    initial = set(rows[0]["missed"])
    follow = set(rows[1]["missed"])
    final = set(rows[-1]["missed"])
    return {
        "ns": sum(r["ns"] for r in rows),
        "ns_with_tests": sum(r["ns"] + r["test_ns"] for r in rows),
        "tokens": sum(r["tokens"] for r in rows),
        "lost_on_change": sorted(
            (follow & (set(rubric.CORE) | set(rubric.USABILITY))) - initial
        ),
        "fixed_on_repair": sorted(follow - final),
        "lost_on_repair": sorted(final - follow),
    }


def summarize(folder, tok=None, *, git=False):
    records = {}
    result = {}
    for arm in ARMS:
        raw, d = one(folder, arm, tok, git)
        records[arm] = raw
        result[arm] = {
            "cases": d,
            "totals": totals(d),
            "costs": {k: breakdown(v) for k, v in d.items()},
            "run_sha256": sha(folder / arm / "run.json"),
            "prepare_ns": raw["prepare_ns"],
            "peak_allocated": raw.get("peak"),
        }
        if arm in SIDES:
            other = load(folder / (arm + "-scalar") / "run.json")
            validate_run(other, arm + "-scalar", git)
            check(
                other["cache_sha256"] == raw["cache_sha256"]
                and other["build"] == raw["build"],
                "Changed packed target",
            )
            compare_reference(raw["attempts"], other["attempts"], scalar=True)
            result[arm]["reference_sha256"] = sha(
                folder / (arm + "-scalar") / "run.json"
            )
    first = records["native"]
    compare_reference(first["attempts"], records["bf16"]["attempts"])
    for case in tasks.CASES:
        ref = result["native"]["cases"][case]
        opt = result["bf16"]["cases"][case]
        for a, b in zip(ref, opt, strict=True):
            check(
                all(
                    a[k] == b[k]
                    for k in (
                        "request",
                        "inputs",
                        "generated",
                        "output",
                        "missed",
                        "accepted",
                    )
                ),
                "BF16 product mismatch",
            )
        for arm in ARMS:
            local = result[arm]["cases"][case]
            check(local[0]["inputs"] == ref[0]["inputs"], "Changed first brief")
            check(records[arm]["warm_input"] == first["warm_input"], "Different warmup")
    second_pass(folder, result)
    return {
        "continuity_sha256": sha(folder / "continuity.json"),
        "arms": result,
        "native_speedup": round(
            result["native"]["totals"]["ns"] / result["bf16"]["totals"]["ns"], 4
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, nargs="?", default=FOLDER)
    p.add_argument("--git", action="store_true")
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer

        check(a.tokenizer.name == tasks.REV, "Wrong checkpoint")
        tok = AutoTokenizer.from_pretrained(
            a.tokenizer / "tokenizer-compat", local_files_only=True
        )
    out = summarize(a.path, tok, git=a.git)
    dest = a.path / "summary.json"
    raw = (
        json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    ).encode()
    if a.write:
        dest.write_bytes(raw)
    check(dest.read_bytes() == raw, "Changed report")
    for arm, d in out["arms"].items():
        t = d["totals"]
        print(
            arm,
            t["attempts"],
            "responses",
            t["points"],
            "/51",
            t["released"],
            "products",
            round(t["ns"] / 1e9, 3),
            "s",
        )
    print(
        "Verified prompt identity, responses, browser results, full-vocabulary and state proofs."
    )


if __name__ == "__main__":
    main()
