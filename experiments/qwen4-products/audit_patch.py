"""Verify Qwen4 submissions, costs, browser evidence and full-vocabulary proofs."""

import argparse
import csv
import io
import json
import struct
import subprocess
from pathlib import Path

import audit
import audit_handoff
import edit_plan as edit
import patch_plan as plan
import patch_work
import run_patch
import tasks

check = plan.check
STUDY = "2ceeb3c14dd0c9fc60a8a3e8b875ea93b164ff0a"
FOLDER = edit.DATA / "product-patches"
PRODUCTS = edit.DATA / "products"
UPDATES = edit.DATA / "product-updates"
EDITS = edit.DATA / "code-edits"


def source_map(files, rev, git):
    for file, digest in files.items():
        p = Path(file)
        check(
            not p.is_absolute()
            and ".." not in p.parts
            and p.parts[0] in ("kernels", "experiments")
            and audit.valid_hash(digest),
            "Unsafe source key",
        )
        if git:
            raw = subprocess.check_output(
                ["git", "show", rev + ":" + file], cwd=plan.ROOT
            )
            check(tasks.digest(raw) == digest, "Study source mismatch")


def environment(folder, products, edits, arm, git):
    r = plan.read(folder / arm / "run.json")
    base = plan.read(products / arm / "run.json")
    check(
        r["arm"] == arm and r["finished"] is True and r["study"] == STUDY,
        "Incomplete experiment",
    )
    check(
        set(r["study_sources"])
        == {"experiments/qwen4-products/" + name for name in run_patch.FILES},
        "Study manifest",
    )
    source_map(r["study_sources"], STUDY, git)
    check(
        r["revision"] == tasks.REV
        and r["limit"] == tasks.LIMIT
        and r["warm_tokens"] == 32
        and r["gpu"] == "NVIDIA GB10"
        and r["sm"] == [12, 1]
        and r["arch"] == "aarch64",
        "Environment drift",
    )
    check(
        all(r[k] == base[k] for k in ("warm_input", "cache_sha256", "revision", "arm"))
        and audit.integer(r["prepare_ns"]),
        "Different checkpoint or setup",
    )
    check(
        [(z["case"], z["way"]) for z in r["attempts"]] == list(plan.ORDER),
        "Changed trial order",
    )
    name = arm.removesuffix("-scalar")
    if name in edit.PROFILES:
        ref = plan.read(edits / (name + ".json"))
        check(
            ref["finished"]
            and r["commit"] == plan.KREW == ref["commit"]
            and r["cache_sha256"] == ref["cache_sha256"],
            "Wrong optimized checkout",
        )
        check(
            r["build"] == ref["build"]
            and len(r["build"]) == 4
            and all(
                v["kernel"] == {"commit": plan.KREW, "dirty": False}
                and v["kernel-builder"]["dirty"] is False
                for v in r["build"].values()
            ),
            "Stale kernel build",
        )
        check(
            r["flags"] == (edit.FLAGS[name] if name == arm else audit.PROFILES[arm]),
            "Wrong generation options",
        )
        source_map(r["sources"], plan.KREW, git)
        check(
            all(
                r["sources"].get("experiments/qwen4-products/" + s) == v
                for s, v in audit.PINS.items()
            ),
            "Unexpected runtime",
        )
    else:
        audit.validate_run(r, arm, git)
        check(
            all(
                r.get(k) == base.get(k)
                for k in ("sources", "peer", "pack", "draft", "files")
            ),
            "Different external implementation",
        )
    for k, v in r["study_sources"].items():
        if k in r["sources"]:
            check(v == r["sources"][k], "Incompatible test source")
    return r


def ticket_evidence(data, source, site):
    bad = patch_work.check_record(data, data["case"], source, site)
    for form, size in patch_work.SCREENS.items():
        if data["views"][form]["image"] is not None:
            raw = (site / (form + "-ticket.png")).read_bytes()
            check(
                raw[:8] == b"\x89PNG\r\n\x1a\n"
                and struct.unpack(">II", raw[16:24]) == size,
                "Wrong ticket capture",
            )
    return bad


def browser(home, trial, doc, status, case, source):
    folder = home / "browser"
    if doc is None:
        check(
            trial["test_ns"] == 0
            and trial["evidence"] is None
            and not (home / "candidate.txt").exists()
            and not folder.exists(),
            "Invalid submission received credit",
        )
        return {"accepted": False, "points": 0, "tickets": None, "basic": None}
    check(
        (home / "candidate.txt").read_bytes() == doc.encode(),
        "Manual change after assembly",
    )
    evidence = trial["evidence"]
    check(
        set(evidence) == {"assessment", "extra", "tickets"}
        and all(audit.sha(folder / (k + ".json")) == v for k, v in evidence.items()),
        "Different browser evidence",
    )
    first = plan.read(folder / "assessment.json")
    check(
        audit.integer(trial["test_ns"]) and trial["test_ns"] >= first["eval_ns"],
        "Invalid browser clock",
    )
    score = audit_handoff.score(folder, case, doc, status["sha256"])
    data = plan.read(folder / "tickets.json")
    check(
        data["case"] == case
        and data["source"] == status["sha256"]
        and data["chrome"] == first["chrome"],
        "Wrong ticket",
    )
    tickets = ticket_evidence(data, source, folder)
    points = (
        score["verified"]
        + 3
        - len(score["auxiliary"])
        + sum(issue is None for issue in tickets.values())
    )
    check(
        0 <= points <= 22
        and (points == 22)
        == (score["all_pass"] and all(v is None for v in tickets.values())),
        "Invalid score",
    )
    return {
        "points": points,
        "accepted": points == 22,
        "tickets": tickets,
        "basic": score,
    }


def clocks(data, trial, arm):
    inner = audit_handoff.duration(data, arm)
    check(
        all(audit.integer(data[k]) for k in ("outer_ns", "raw_ns", "apply_ns"))
        and audit.integer(trial["wall_ns"])
        and type(trial["test_ns"]) is int
        and trial["test_ns"] >= 0,
        "Clock type",
    )
    check(
        trial["wall_ns"] >= data["outer_ns"] + data["apply_ns"] + trial["test_ns"],
        "Overlapping time",
    )
    return {
        "model_ns": inner,
        "outer_ns": data["outer_ns"],
        "raw_ns": data["raw_ns"],
        "apply_ns": data["apply_ns"],
        "test_ns": trial["test_ns"],
        "wall_ns": trial["wall_ns"],
    }


def measure(folder, products, updates, trial, arm, tok):
    case, way = trial["case"], trial["way"]
    home = folder / arm / case / way
    check(
        audit.sha(home / "tokens.json") == trial["raw"], "Changed original measurement"
    )
    data = plan.read(home / "tokens.json")
    answer = (home / "response.txt").read_bytes().decode()
    source = plan.frozen(updates, case)
    prompt = plan.prompt(source, case, way)
    check(
        data["base"] == plan.LOCK[case]
        and data["case"] == case
        and data["way"] == way
        and data["request"] == tasks.digest(prompt.encode())
        and data["response"] == tasks.digest(answer.encode()),
        "Different request or answer",
    )
    src, ids = data["input_ids"], data["output_ids"]
    check(
        0 < len(src) < 16384 - tasks.LIMIT - 16
        and 0 < len(ids) <= tasks.LIMIT
        and all(type(i) is int and 0 <= i < audit.V for i in src + ids),
        "Wrong token dimensions",
    )
    check(
        data["eos"] is (ids[-1] in audit.EOS)
        and not set(ids[:-1]).intersection(audit.EOS)
        and (data["eos"] or len(ids) == tasks.LIMIT),
        "Wrong terminating token",
    )
    if tok is not None:
        check(
            src == tasks.encode(tok, prompt)
            and answer
            == tok.decode(
                ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            ),
            "Tokenizer mismatch",
        )
    doc, status = plan.apply(source, answer, way)
    check(status == data["submission"], "Applied change differs")
    verdict = browser(home, trial, doc, status, case, products)
    states = 0
    if arm in plan.PEERS:
        t = data["timing"]
        check(
            "proof" not in trial
            and data["cache"] is None
            and t["output_sha256"] == audit.token_digest(ids)
            and t["ids_sha256"] == audit.token_digest(src)
            and t["prompt_tokens"] == len(src)
            and t["output_tokens"] == len(ids),
            "Wrong peer request",
        )
    else:
        check(audit.integer(trial["audit_ns"]), "Untimed proof missing")
        states = audit.proof(trial["proof"], data)
    return {
        "input": audit.token_digest(src),
        "output": audit.token_digest(ids),
        "response": data["response"],
        "source": data["base"],
        "document": status["sha256"],
        "error": status["error"],
        "prompt": len(src),
        "tokens": len(ids),
        "cache_values": states,
        "quality": verdict,
        **clocks(data, trial, arm),
    }


def totals(items):
    return {
        **{
            k: sum(row[k] for row in items)
            for k in (
                "prompt",
                "tokens",
                "model_ns",
                "outer_ns",
                "raw_ns",
                "apply_ns",
                "test_ns",
                "wall_ns",
                "cache_values",
            )
        },
        "assembled": sum(row["document"] is not None for row in items),
        "passed": sum(row["quality"]["accepted"] for row in items),
        "points": sum(row["quality"]["points"] for row in items),
    }


def compare(d, logs):
    for arm, ref in (
        ("bf16", "native"),
        ("w3", "w3-scalar"),
        ("channel4", "channel4-scalar"),
    ):
        for r, s in zip(logs[arm]["attempts"], logs[ref]["attempts"], strict=True):
            check(
                r["proof"] == s["proof"] and audit.integer(s["audit_ns"]),
                "Selection, logits or cache differ",
            )
    for case, way in plan.ORDER:
        template = d["bf16"][way]["cases"][case]
        for k in plan.PROFILES:
            candidate = d[k][way]["cases"][case]
            check(
                all(template[z] == candidate[z] for z in ("input", "source", "prompt")),
                "Different submitted prompt",
            )
            if k == "native":
                check(
                    all(
                        template[z] == candidate[z]
                        for z in ("output", "tokens", "response", "document", "error")
                    ),
                    "Different BF16 delivery",
                )


def ledger(d):
    out = io.StringIO()
    head = [
        "arm",
        "case",
        "way",
        "prompt",
        "tokens",
        "assembled",
        "points",
        "accepted",
        "model_ns",
        "outer_ns",
        "raw_ns",
        "apply_ns",
        "test_ns",
        "wall_ns",
        "response",
        "document",
    ]
    w = csv.DictWriter(out, head, lineterminator="\n")
    w.writeheader()
    for arm in plan.PROFILES:
        for case, way in plan.ORDER:
            r = d[arm][way]["cases"][case]
            w.writerow(
                {
                    **{k: r[k] for k in head if k in r},
                    "arm": arm,
                    "case": case,
                    "way": way,
                    "assembled": r["document"] is not None,
                    "points": r["quality"]["points"],
                    "accepted": r["quality"]["accepted"],
                }
            )
    return out.getvalue().encode()


def summarize(folder, products, updates, edits, git=False, tok=None):
    logs = {
        arm: environment(folder, products, edits, arm, git)
        for arm in plan.PROFILES + plan.SCALARS
    }
    d = {}
    for k in plan.PROFILES:
        group = {way: {"cases": {}} for way in plan.WAYS}
        for t in logs[k]["attempts"]:
            group[t["way"]]["cases"][t["case"]] = measure(
                folder, products, updates, t, k, tok
            )
        for item in group.values():
            item["totals"] = totals(list(item["cases"].values()))
        d[k] = group
    compare(d, logs)
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=FOLDER)
    p.add_argument("--products", type=Path, default=PRODUCTS)
    p.add_argument("--updates", type=Path, default=UPDATES)
    p.add_argument("--edits", type=Path, default=EDITS)
    p.add_argument("--tokenizer", type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer

        check(a.tokenizer.name == tasks.REV, "Wrong model")
        tok = AutoTokenizer.from_pretrained(
            a.tokenizer / "tokenizer-compat", local_files_only=True
        )
    d = summarize(a.folder, a.products, a.updates, a.edits, a.git, tok)
    for name, raw in (
        ("requests.csv", ledger(d)),
        (
            "summary.json",
            (
                json.dumps(d, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
            ).encode(),
        ),
    ):
        path = a.folder / name
        if a.write:
            path.write_bytes(raw)
        check(path.read_bytes() == raw, "Stale report " + name)
    for arm in plan.PROFILES:
        for way in plan.WAYS:
            row = d[arm][way]["totals"]
            print(
                arm, way, row["tokens"], row["passed"], row["model_ns"], row["wall_ns"]
            )
    print("24 submissions and 12 paired output proofs verified")


if __name__ == "__main__":
    main()
