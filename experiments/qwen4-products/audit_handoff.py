"""Check the fixed-file repair and the separate reverse-order timing replay."""

import argparse
import csv
import io
import json
import re
import subprocess
from pathlib import Path

import audit
import handoff as h
import tasks
from request_times import nanos

ROOT = audit.ROOT
FOLDER = audit.FOLDER.parent / "product-updates"
STUDY = "09e06fba0c9f154cec6176eeabd228334b7ea40f"
SOURCES = (
    "handoff.py",
    "accept_handoff.py",
    "run_handoff.py",
    "tasks.py",
    "flows.py",
    "rubric.py",
    "acceptance.py",
    "continuity.py",
    "browser.sh",
)
EXTRA = ("migration", "day", "mobile")


def score(path, case, text, digest):
    base = audit.assessment(path, case, 3, text, digest)
    side = audit.load(path / "extra.json")
    audit.check(
        side["source"] == digest
        and side["first"] == h.INPUTS[case][0]
        and side["chrome"] == base["chrome"]
        and side["case"] == case,
        "Different task or stored file",
    )
    ok = all(base["passed"].values())
    faults = {}
    for key in EXTRA:
        d = side[key]
        audit.check(
            (d["stage"] == "complete") == (d["failure"] is None)
            and all(v is None or re.fullmatch("[a-z0-9-]+", v) for v in d.values()),
            "Invalid auxiliary check",
        )
        if d["failure"] is not None:
            faults[key] = d
    if base["document"] is None:
        audit.check(len(faults) == 3, "Credited missing file")
    return {
        "verified": sum(base["passed"].values()),
        "missed": base["failures"],
        "auxiliary": faults,
        "main_pass": ok,
        "all_pass": ok and not faults,
        "strict": base["strict_response"],
        "document": base["document"],
    }


def duration(record, arm):
    stats = record["timing"]
    ns = stats["total_ns"]
    audit.check(
        audit.integer(ns)
        and audit.integer(record["outer_ns"])
        and record["outer_ns"] >= ns,
        "Clock mismatch",
    )
    if arm not in h.PEERS:
        audit.check(
            0 < stats["first_ns"] <= stats["last_ns"] <= ns, "Invalid token clock"
        )
    return ns


def repeat(folder, arm, base, rows):
    if arm in h.PEERS + h.SCALARS:
        audit.check(rows == [], "Unexpected replay")
        return None
    audit.check(len(rows) == len(base["attempts"]) > 0, "Missing request replay")
    times = []
    for old, r in zip(reversed(base["attempts"]), rows, strict=True):
        c, n = old["case"], old["turn"]
        audit.check(
            (c, n, old["raw"]) == (r["case"], r["turn"], r["original"]),
            "Wrong timing order",
        )
        raw = (folder / arm / c / f"r{n}" / "tokens.json").read_bytes()
        data = json.loads(raw)
        audit.check(
            tasks.digest(raw) == old["raw"]
            and audit.token_digest(data["input_ids"]) == r["inputs"]
            and r["output"]
            == audit.token_digest(data["output_ids"])
            == old["proof"]["output"]
            and r["cache"] == old["proof"]["cache"] == data["cache"],
            "Changed timing replay",
        )
        times.append(
            {
                "case": c,
                "turn": n,
                "original_ns": data["timing"]["total_ns"],
                "repeated_ns": duration(r, arm),
                "tokens": len(data["output_ids"]),
                "prompt": len(data["input_ids"]),
                "original_first_ns": data["timing"]["first_ns"],
                "repeated_first_ns": r["timing"]["first_ns"],
                "repeated_outer_ns": r["outer_ns"],
                "input": r["inputs"],
                "output": r["output"],
                "response": data["response"],
                "cache": tasks.digest(
                    json.dumps(
                        r["cache"], sort_keys=True, separators=(",", ":")
                    ).encode()
                ),
                "logits": old["proof"]["logits"],
            }
        )
    return {
        "timings": times,
        "original_ns": sum(x["original_ns"] for x in times),
        "repeated_ns": sum(x["repeated_ns"] for x in times),
        "tokens": sum(x["tokens"] for x in times),
    }


def provenance(folder, products, arm, git):
    base = audit.load(products / arm / "run.json")
    d = audit.load(folder / arm / "run.json")
    audit.validate_run(d, arm, git)
    fields = (
        "commit",
        "sources",
        "flags",
        "revision",
        "limit",
        "warm_input",
        "cache_sha256",
        "build",
        "peer",
        "pack",
        "draft",
        "files",
    )
    audit.check(all(d.get(k) == base.get(k) for k in fields), "Not the same engine")
    prefix = "experiments/qwen4-products/"
    audit.check(
        d["study"] == STUDY
        and set(d["study_sources"]) == {prefix + x for x in SOURCES},
        "Missing study revision",
    )
    for k, digest in d["study_sources"].items():
        audit.check(audit.valid_hash(digest), "Bad study fingerprint")
        if git:
            source = subprocess.check_output(["git", "show", STUDY + ":" + k], cwd=ROOT)
            audit.check(digest == tasks.digest(source), "Changed study source")
        if k in d["sources"]:
            audit.check(d["sources"][k] == digest, "Incompatible evaluation")
    audit.check([x["case"] for x in d["attempts"]] == list(tasks.CASES), "Missing case")
    return d, repeat(products, arm, base, d["replay"])


def attempt(folder, products, arm, trial, tok):
    case = trial["case"]
    place = folder / arm / case
    site = place / "browser"
    raw = place / "tokens.json"
    audit.check(
        audit.sha(raw) == trial["raw"]
        and audit.sha(site / "assessment.json") == trial["assessment"]
        and audit.sha(site / "extra.json") == trial["extra"],
        "Different case data",
    )
    d = audit.load(raw)
    text = (place / "response.txt").read_bytes()
    prompt = h.prompt(products, case)
    src = d["input_ids"]
    ids = d["output_ids"]
    audit.check(
        d["case"] == case
        and tasks.digest(prompt.encode()) == d["request"]
        and tasks.digest(text) == d["response"],
        "Changed brief or output",
    )
    audit.check(
        0 < len(src) < 16384 - tasks.LIMIT - 16
        and 0 < len(ids) <= tasks.LIMIT
        and all(type(v) is int and 0 <= v < audit.V for v in src + ids)
        and d["eos"] is (ids[-1] in audit.EOS)
        and (d["eos"] or len(ids) == tasks.LIMIT)
        and not set(ids[:-1]).intersection(audit.EOS),
        "Unexpected stop or context",
    )
    if tok is not None:
        audit.check(
            src == tasks.encode(tok, prompt)
            and text.decode()
            == tok.decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            ),
            "Different tokenizer",
        )
    quality = score(site, case, text.decode(), d["response"])
    audit.check(
        trial["test_ns"] >= audit.load(site / "assessment.json")["eval_ns"] > 0,
        "Invalid browser duration",
    )
    states = 0
    if arm in h.PEERS:
        t = d["timing"]
        audit.check(
            d["cache"] is None
            and "proof" not in trial
            and t["output_sha256"] == audit.token_digest(ids)
            and t["ids_sha256"] == audit.token_digest(src)
            and t["prompt_tokens"] == len(src)
            and t["output_tokens"] == len(ids),
            "Wrong engine output",
        )
    else:
        audit.check(audit.integer(trial["audit_ns"]), "Missing proof duration")
        states = audit.proof(trial["proof"], d)
    return {
        "prompt": len(src),
        "input": audit.token_digest(src),
        "tokens": len(ids),
        "output": audit.token_digest(ids),
        "response": d["response"],
        "eos": d["eos"],
        "ns": duration(d, arm),
        "outer_ns": d["outer_ns"],
        "test_ns": trial["test_ns"],
        "cache_values": states,
        "quality": quality,
    }


def totals(cases):
    values = list(cases.values())
    return {
        "ns": sum(r["ns"] for r in values),
        "outer_ns": sum(r["outer_ns"] for r in values),
        "test_ns": sum(r["test_ns"] for r in values),
        "tokens": sum(r["tokens"] for r in values),
        "main": sum(r["quality"]["verified"] for r in values),
        "releases": sum(r["quality"]["main_pass"] for r in values),
        "full": sum(r["quality"]["all_pass"] for r in values),
        "passed_extra": {
            k: sum(k not in r["quality"]["auxiliary"] for r in values) for k in EXTRA
        },
        "cache_values": sum(r["cache_values"] for r in values),
    }


def compare(results, proofs):
    base = results["native"]["cases"]
    for arm, item in results.items():
        for c, row in item["cases"].items():
            audit.check(
                base[c]["input"] == row["input"] and base[c]["prompt"] == row["prompt"],
                "Different maintenance request",
            )
            if arm == "bf16":
                audit.check(
                    all(
                        row[k] == base[c][k]
                        for k in ("output", "response", "eos", "tokens", "quality")
                    ),
                    "Different BF16 application",
                )
    for arm, ref in (
        ("bf16", "native"),
        ("channel4", "channel4-scalar"),
        ("w3", "w3-scalar"),
    ):
        audit.check(
            proofs[arm] == proofs[ref] and len(proofs[arm]) == 3,
            "Changed maintenance IDs, logits or cache",
        )


def summarize(folder, products, tok=None, git=False):
    prior = audit.load(products / "summary.json")
    audit.check(audit.summarize(products) == prior, "Changed primary report")
    before = {}
    for c in tasks.CASES:
        old = prior["arms"]["bf16"]["cases"][c][-1]
        prior_text = h.original(products, c)[1]
        new = score(folder / "before" / c, c, prior_text, old["output"])
        audit.check(
            new["verified"] == old["passed"] and sorted(new["missed"]) == old["missed"],
            "Unstable reference evaluation",
        )
        before[c] = new
    results = {}
    proofs = {}
    files = {}
    for arm in h.ARMS + h.SCALARS:
        d, again = provenance(folder, products, arm, git)
        files[arm] = audit.sha(folder / arm / "run.json")
        if arm not in h.PEERS:
            proofs[arm] = [v["proof"] for v in d["attempts"]]
        if arm in h.SCALARS:
            audit.check(
                all(audit.integer(r["audit_ns"]) for r in d["attempts"]),
                "Missing scalar reference times",
            )
            continue
        cases = {
            r["case"]: attempt(folder, products, arm, r, tok) for r in d["attempts"]
        }
        results[arm] = {"cases": cases, "totals": totals(cases), "replay": again}
    compare(results, proofs)
    return {"runs": files, "before": before, "arms": results}


def replay_csv(summary):
    """One line for each independently repeated generation, in execution order."""
    fields = (
        "profile",
        "replay_order",
        "app",
        "turn",
        "input_tokens",
        "output_tokens",
        "original_ns",
        "repeated_ns",
        "original_seconds",
        "repeated_seconds",
        "difference_ns",
        "original_first_ns",
        "repeated_first_ns",
        "repeated_outer_ns",
        "input_sha256",
        "output_sha256",
        "response_sha256",
        "cache_sha256",
        "audit_logits_sha256",
    )
    f = io.StringIO()
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(fields)
    for arm in ("native", "bf16", "w3", "channel4"):
        s = summary["arms"][arm]["replay"]
        for n, r in enumerate(s["timings"], 1):
            t, u = r["original_ns"], r["repeated_ns"]
            writer.writerow(
                [
                    arm,
                    n,
                    r["case"],
                    r["turn"],
                    r["prompt"],
                    r["tokens"],
                    t,
                    u,
                    nanos(t),
                    nanos(u),
                    u - t,
                    r["original_first_ns"],
                    r["repeated_first_ns"],
                    r["repeated_outer_ns"],
                    r["input"],
                    r["output"],
                    r["response"],
                    r["cache"],
                    r["logits"],
                ]
            )
    return f.getvalue().encode()


def bf16_csv(products, updates):
    """Align corresponding original, repeated and maintenance requests on one row."""
    headings = [
        "phase",
        "app",
        "turn",
        "input_tokens",
        "output_tokens",
        "passed",
        "checks",
    ]
    for target in ("native", "krew"):
        headings.extend(
            target + "_" + field
            for field in (
                "model_ns",
                "model_sec",
                "test_ns",
                "first_token_ns",
                "repeated_ns",
                "repeated_sec",
                "repeated_change_ns",
            )
        )
    headings += [
        "input_ids_sha256",
        "output_ids_sha256",
        "response_sha256",
        "html_sha256",
        "audit_logits_sha256",
        "cache_sha256",
    ]
    stream = io.StringIO()
    w = csv.writer(stream, lineterminator="\n")
    w.writerow(headings)

    def load(base):
        return [audit.load(base / k / "run.json") for k in ("native", "bf16")]

    repeaters = [
        {(r["case"], r["turn"]): r for r in run["replay"]} for run in load(updates)
    ]
    audit.check(all(len(r) == 9 for r in repeaters), "Missing BF16 repeated calls")
    for phase, folder, count in (("development", products, 9), ("handoff", updates, 3)):
        l, r = load(folder)
        audit.check(
            all(x["finished"] and len(x["attempts"]) == count for x in (l, r)),
            "Missing paired run",
        )
        for x, y in zip(l["attempts"], r["attempts"], strict=True):
            case = x["case"]
            i = x.get("turn")
            audit.check(
                y["case"] == case and i == y.get("turn") and x["proof"] == y["proof"],
                "Different generation proofs",
            )
            paths = [
                folder / k / case / (f"r{i}" if i else "") for k in ("native", "bf16")
            ]
            a, b = [audit.load(p / "tokens.json") for p in paths]
            audit.check(
                all(
                    a[k] == b[k]
                    for k in ("input_ids", "output_ids", "cache", "response")
                ),
                "Different token data",
            )
            for sub in ("response.txt", "browser/product.html.txt"):
                audit.check(
                    (paths[0] / sub).read_bytes() == (paths[1] / sub).read_bytes(),
                    "Candidate bytes differ",
                )
            scores = [audit.load(p / "browser/assessment.json") for p in paths]
            audit.check(
                scores[0]["passed"] == scores[1]["passed"], "Different product verdicts"
            )
            values = [
                phase,
                case,
                i,
                len(a["input_ids"]),
                len(a["output_ids"]),
                sum(scores[0]["passed"].values()),
                len(scores[0]["passed"]),
            ]
            for data, entry, lookup in zip((a, b), (x, y), repeaters, strict=True):
                ns = data["timing"]["total_ns"]
                values.extend(
                    [ns, nanos(ns), entry["test_ns"], data["timing"]["first_ns"]]
                )
                if i:
                    rep = lookup[case, i]
                    audit.check(
                        rep["inputs"] == audit.token_digest(a["input_ids"])
                        and rep["output"] == x["proof"]["output"]
                        and rep["cache"] == a["cache"],
                        "Changed repeat",
                    )
                    repeated = rep["timing"]["total_ns"]
                    values.extend([repeated, nanos(repeated), repeated - ns])
                else:
                    values.extend([None] * 3)
            values.extend(
                [
                    audit.token_digest(a["input_ids"]),
                    audit.token_digest(a["output_ids"]),
                    a["response"],
                    audit.sha(paths[0] / "browser/product.html.txt"),
                    x["proof"]["logits"],
                    tasks.digest(
                        json.dumps(
                            a["cache"], sort_keys=True, separators=(",", ":")
                        ).encode()
                    ),
                ]
            )
            audit.check(len(headings) == len(values), "Unaligned fields")
            w.writerow(values)
    return stream.getvalue().encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=FOLDER)
    p.add_argument("--products", type=Path, default=audit.FOLDER)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--tokenizer", type=Path)
    a = p.parse_args()
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer

        audit.check(a.tokenizer.name == tasks.REV, "Wrong checkpoint")
        tok = AutoTokenizer.from_pretrained(
            a.tokenizer / "tokenizer-compat", local_files_only=True
        )
    d = summarize(a.folder, a.products, tok, a.git)
    raw = (json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode()
    file = a.folder / "summary.json"
    if a.write:
        file.write_bytes(raw)
    audit.check(file.read_bytes() == raw, "Changed maintenance summary")
    csv_file = a.folder / "replays.csv"
    table = replay_csv(d)
    paired = bf16_csv(a.products, a.folder)
    pair_file = a.folder / "bf16-pairs.csv"
    if a.write:
        pair_file.write_bytes(paired)
    audit.check(paired == pair_file.read_bytes(), "Changed BF16 paired ledger")
    if a.write:
        csv_file.write_bytes(table)
    audit.check(csv_file.read_bytes() == table, "Changed replay CSV")
    for name, item in d["arms"].items():
        r = item["totals"]
        print(
            name,
            r["main"],
            "/51",
            r["releases"],
            "on contract,",
            r["full"],
            "including all follow-ups,",
            nanos(r["ns"]),
            "s",
        )
        s = item["replay"]
        if s is not None:
            print(
                len(s["timings"]),
                "timings, original",
                nanos(s["original_ns"]),
                "repeated",
                nanos(s["repeated_ns"]),
            )


if __name__ == "__main__":
    main()
