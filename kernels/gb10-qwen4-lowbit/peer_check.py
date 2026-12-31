"""Audit GB10 text workloads matching a published template and input lengths.

The original server nonce included the second of the run. Source documents
do not preserve it. Only compare generated IDs between our own fixed runs.
"""

import argparse
import json
import re
from pathlib import Path
from statistics import median

import evidence as ev
import grid_check as grid
import peer_text
import public_suite
import summarize
import trace_check

OUT = ev.OUT.parent / "scenarios"
INPUT = "629fd37d106f0ba01110c35ee60a184548241bdbd234a15295a3202a45ee1994"
PUBLISHED = "3188ee9bf42c1d5a392fa98f7ab49c4e13c46db0e918b9474d03ecea9f814a40"
SOURCES = grid.SOURCES | {"peer_run.py", "peer_text.py", "peer_check.py"}
REFERENCE = "reference"


def amount(text, stopped):
    # One bakery example repeated across three sessions, not an accuracy set.
    # 90*4 + 100*3.50 + 50*2 - 185 = 625.
    if not stopped:
        return False
    answer = text.rsplit("</think>", 1)[-1]
    if "<think>" in answer or not answer.strip():
        return False
    answer = answer.replace("$", "").replace("−", "-")
    values = re.findall(r"(?<![\d.,])[-+]?\d+(?:,\d{3})*(?:\.\d+)?", answer)
    return bool(values and re.fullmatch(r"625(?:\.0+)?", values[-1]))


def source(folder, tok):
    rows = peer_text.external(folder)
    ev.check(ev.fingerprint(rows) == PUBLISHED, "Different published measurements")
    checks = []
    for f, digest in peer_text.EVIDENCE.items():
        data = json.loads(peer_text.read(folder, f, digest))
        ids = data["results"][4]["token_ids"]
        checks.append(
            amount(tok.decode(ids, skip_special_tokens=True), ids[-1] in ev.EOS)
        )
    ev.check(checks == [True] * 3, "Published number not confirmed")
    jobs = list(peer_text.inputs(folder, tok))
    prompts = [item[-1] for item in jobs]
    ev.check(ev.fingerprint(prompts) == INPUT, "Different tokenized inputs")
    published = [r for r in rows if r["task"] != "BARE_K0"]
    for old, new in zip(published, prompts, strict=True):
        ev.check(
            all(old[k] == new[k] for k in ("task", "prompt_tokens")),
            "Different lengths",
        )
    return jobs, rows


def key(profile, method):
    if profile == REFERENCE:
        ev.check(method == REFERENCE, "Reference decoder")
        return profile
    ev.check(
        profile in summarize.ALL and method in grid.METHODS and method != REFERENCE,
        "Unknown configuration",
    )
    ev.check(
        not method.startswith(("screen-", "resident-")) or profile == "lossless-plus",
        "Expected exact screening target",
    )
    return profile + "-" + method


def control(profile, method):
    return (
        REFERENCE if profile in (REFERENCE, "lossless-plus") else key(profile, "plain")
    )


def audit(data, baseline, previous, *, git):
    name, method = data["profile"], data["method"]
    title = key(name, method)
    native = name == REFERENCE
    target = control(name, method)
    ev.check(
        title == data["key"] and data["verified"] == grid.fingerprint(data),
        "Changed local trial",
    )
    trace_check.environment(data, previous)
    grid.deployment(data)
    ev.check(
        name == previous["profile"]
        and data["traces_sha256"] == ev.fingerprint(previous["traces"]),
        "Different model",
    )
    ev.check(
        ev.fingerprint(data["prompts"]) == INPUT
        and ev.fingerprint(data["published"]) == PUBLISHED,
        "Different benchmark",
    )
    ev.check(
        data["draft"] == (grid.DRAFT if method.endswith("dfauto") else None),
        "Different draft",
    )
    ev.check(
        data["sources"].keys() == SOURCES
        and re.fullmatch("[0-9a-f]{40}", data["measured_at"]),
        "Different scripts",
    )
    for f, h in data["sources"].items():
        ev.sha(h)
        if git:
            path = summarize.SOURCES.get(f, ev.HERE) / f
            ev.check(
                summarize.historical(data["measured_at"], path) == h, "Changed " + f
            )
    if not native:
        builds = data["build"]
        ev.check(
            builds.keys() == {ev.HERE.name, summarize.ATTN.name, summarize.RMS.name},
            "Missing builds",
        )
        for b in builds.values():
            for k in ("kernel", "kernel-builder"):
                ev.check(
                    b[k]["dirty"] is False
                    and re.fullmatch("[0-9a-f]{40}", b[k]["commit"]),
                    "Uncommitted build",
                )
    else:
        ev.check("build" not in data, "Patched reference")
    ev.check(
        baseline["key"] == target and baseline["sources"] == data["sources"],
        "Wrong control",
    )
    ev.check(
        data["baseline"] == (None if title == target else baseline["verified"]),
        "Unpaired results",
    )
    if target not in (title, REFERENCE):
        ev.check(data["build"] == baseline["build"], "Target release changed")
    ev.check(len(data["runs"]) == (1 if native else 3), "Missing repeats")
    for trial, series in enumerate(data["runs"]):
        for row, p, base in zip(
            series, data["prompts"], baseline["runs"][0], strict=True
        ):
            ev.check(
                row["repeat"] == trial
                and row["name"] == p["name"]
                and row["capacity"] == 2048,
                "Wrong trial",
            )
            ev.check(
                all(
                    row[k] == base[k]
                    for k in ("output_tokens", "output_sha256", "stop", "amount")
                ),
                "Changed output",
            )
            ev.sha(row["output_sha256"])
            n = row["output_tokens"]
            ev.check(
                type(n) is int
                and 2 <= n <= p["max_tokens"]
                and (
                    row["stop"] == "stop"
                    or row["stop"] == "length"
                    and n == p["max_tokens"]
                ),
                "Wrong length",
            )
            if p["task"] == "GSM8K":
                ev.check(
                    type(row["amount"]) is bool
                    and (not row["amount"] or row["stop"] == "stop"),
                    "Invalid arithmetic check",
                )
            else:
                ev.check(row["amount"] is None, "Wrong task")
            a, b, c = [row[k] for k in ("first_ns", "decode_ns", "total_ns")]
            ev.check(
                all(type(v) is int and v > 0 for v in (a, b, c)) and a + b <= c,
                "Clock mismatch",
            )
        grid.counts(series, method)


def grade(row, output, tok, task):
    ev.tokens(output, row["output_tokens"])
    ev.check(
        public_suite.ids_sha(output) == row["output_sha256"], "Changed private tokens"
    )
    ev.check(
        not set(output[:-1]).intersection(ev.EOS)
        and (output[-1] in ev.EOS) == (row["stop"] == "stop"),
        "Stop token mismatch",
    )
    if task == "GSM8K":
        return amount(
            tok.decode(output, skip_special_tokens=True), output[-1] in ev.EOS
        )
    return None


def regrade(data, private, tok):
    answers = ev.read(private / (data["key"] + ".json"))
    for run, outputs in zip(data["runs"], answers, strict=True):
        for x, y, p in zip(run, outputs, data["prompts"], strict=True):
            ev.check(grade(x, y, tok, p["task"]) == x["amount"], "Changed answer grade")


def summary(data):
    results = {}
    for i, p in enumerate(data["prompts"]):
        r = [samples[i] for samples in data["runs"]]
        n = r[0]["output_tokens"]
        decode = median(x["decode_ns"] for x in r) / 1e6
        calls = median(x["single_steps"] + sum(x["matched"]) for x in r)
        results[p["name"]] = {
            "tokens": n,
            "stop": r[0]["stop"],
            "amount": r[0]["amount"],
            "decode_tps": 1e3 * (n - 1) / decode,
            "ms_per_step": decode / calls,
            "tokens_per_step": (n - 1) / calls,
            "total_ms": median(x["total_ns"] for x in r) / 1e6,
        }
    return results


def report(folder, records, git, recheck=None):
    tok = None
    if recheck:
        from transformers import AutoTokenizer

        checkpoint, scripts, private = recheck
        tok = AutoTokenizer.from_pretrained(
            checkpoint / "tokenizer-compat", local_files_only=True
        )
        source(scripts, tok)
    trials = {p.stem: ev.read(p) for p in sorted(folder.glob("*.json"))}
    ev.check(REFERENCE in trials, "Missing reference")
    for name, data in trials.items():
        ev.check(name == data["key"], "Wrong file")
        baseline = trials[control(data["profile"], data["method"])]
        audit(data, baseline, ev.read(records / (data["profile"] + ".json")), git=git)
        if tok:
            regrade(data, private, tok)
        s = summary(data)
        print(
            name,
            {
                t: round(
                    median(
                        x["decode_tps"] for k, x in s.items() if k.endswith("-" + t)
                    ),
                    2,
                )
                for t in peer_text.CASES[1:]
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument(
        "--regrade", nargs=3, type=Path, metavar=("ROOT", "SOURCES", "PRIVATE")
    )
    a = p.parse_args()
    report(a.folder, a.records, a.git, a.regrade)
