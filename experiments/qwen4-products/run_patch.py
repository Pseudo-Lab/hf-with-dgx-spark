"""Compare complete file delivery to a mechanically applied patch. No oracle at generation."""

import argparse
import subprocess
import sys
from pathlib import Path
from time import CLOCK_MONOTONIC_RAW, clock_gettime_ns, perf_counter_ns
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FILES = (
    "patch_plan.py",
    "patch_work.py",
    "run_patch.py",
    "accept_patch.py",
    "edit_plan.py",
    "handoff.py",
    "accept_handoff.py",
    "tasks.py",
    "flows.py",
    "rubric.py",
    "continuity.py",
    "acceptance.py",
    "browser.sh",
)


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def harness(a, r, plan, edit):
    check, read, tasks = plan.check, plan.read, plan.tasks
    out = a.folder / a.arm

    def start(report, ready):
        report.update(
            prepare_ns=perf_counter_ns() - ready,
            study=git(ROOT, "rev-parse", "HEAD"),
            study_sources={
                str((HERE / k).relative_to(ROOT)): tasks.digest((HERE / k).read_bytes())
                for k in FILES
            },
            attempts=[],
            finished=False,
        )
        check(report["arm"] == a.arm, "Wrong path")
        # Only identity and build metadata enter the setup check.
        base = read(a.original / a.arm / "run.json")
        check(
            base["finished"]
            and all(
                report[k] == base[k]
                for k in (
                    "warm_input",
                    "arm",
                    "revision",
                    "cache_sha256",
                    "warm_tokens",
                    "limit",
                )
            ),
            "Target mismatch",
        )
        parent = a.arm.removesuffix("-scalar")
        if parent in edit.PROFILES:
            reference = read(a.edits / (parent + ".json"))
            check(
                reference["finished"]
                and all(
                    report[k] == reference[k]
                    for k in ("commit", "build", "cache_sha256")
                ),
                "Different edit build",
            )
            check(
                report["flags"]
                == (reference["flags"] if parent == a.arm else base["flags"]),
                "Unexpected proposal settings",
            )
        else:
            for k in ("commit", "sources", "flags", "peer", "pack", "draft", "files"):
                check(report.get(k) == base.get(k), "Changed dependency " + k)
        out.mkdir(exist_ok=False, parents=True)
        r.save(out / "run.json", report)

    def assess(case, home):
        cmd = [
            str(a.browser_python),
            "-Bus",
            str(HERE / "accept_patch.py"),
            str(a.original),
            case,
            str(home / "candidate.txt"),
            str(home / "browser"),
        ]
        t = perf_counter_ns()
        subprocess.run(
            cmd,
            check=True,
            timeout=320,
            env={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent", "LANG": "C.UTF-8"},
        )
        cost = perf_counter_ns() - t
        evidence = {
            name: tasks.digest((home / "browser" / (name + ".json")).read_bytes())
            for name in ("assessment", "extra", "tickets")
        }
        return {"test_ns": cost, "evidence": evidence}

    def proof(verify, record):
        t = perf_counter_ns()
        result = verify(record["input_ids"])
        elapsed = perf_counter_ns() - t
        ids = record["output_ids"]
        check(
            result["output"] == r.accuracy.digest(ids)
            and result["tokens"] == len(ids)
            and result["cache"] == record["cache"]
            and result["eos"] == record["eos"],
            "Changed generation during audit",
        )
        return {"proof": result, "audit_ns": elapsed}

    def collect(_cfg, tok, generate, verify, report, ready):
        start(report, ready)
        staged = []
        for case, way in plan.ORDER:
            home = out / case / way
            home.mkdir(parents=True)
            src = plan.frozen(a.updates, case)
            print("submit", a.arm, case, way, file=sys.stderr, flush=True)
            wall = perf_counter_ns()
            prompt = plan.prompt(src, case, way)
            inputs = tasks.encode(tok, prompt)
            check(len(inputs) + tasks.LIMIT + 16 < 16384, "Context size")
            t = perf_counter_ns()
            raw = clock_gettime_ns(CLOCK_MONOTONIC_RAW)
            ids, timing, state = generate(inputs)
            raw = clock_gettime_ns(CLOCK_MONOTONIC_RAW) - raw
            outer = perf_counter_ns() - t
            check(0 < timing["total_ns"] <= outer and raw > 0, "Invalid boundary")
            answer = r.decode(tok, ids)
            (home / "response.txt").write_bytes(answer.encode())
            t = perf_counter_ns()
            document, status = plan.apply(src, answer, way)
            apply_ns = perf_counter_ns() - t
            data = {
                "case": case,
                "way": way,
                "request": tasks.digest(prompt.encode()),
                "base": plan.LOCK[case],
                "input_ids": inputs,
                "output_ids": ids,
                "response": tasks.digest(answer.encode()),
                "timing": timing,
                "outer_ns": outer,
                "raw_ns": raw,
                "apply_ns": apply_ns,
                "submission": status,
                "cache": state,
                "eos": ids[-1] in r.accuracy.EOS,
            }
            file = home / "tokens.json"
            r.save(file, data)
            entry = {
                "case": case,
                "way": way,
                "raw": tasks.digest(file.read_bytes()),
                "test_ns": 0,
                "evidence": None,
            }
            if document is not None:
                (home / "candidate.txt").write_bytes(document.encode())
                entry.update(assess(case, home))
            entry["wall_ns"] = perf_counter_ns() - wall
            check(
                entry["wall_ns"] >= outer + apply_ns + entry["test_ns"], "Parallel work"
            )
            report["attempts"].append(entry)
            staged.append((entry, data))
            r.save(out / "run.json", report)
            print(
                "submitted",
                a.arm,
                case,
                way,
                len(ids),
                timing["total_ns"],
                status["error"],
                file=sys.stderr,
                flush=True,
            )
        if verify is not None:
            for entry, data in staged:
                entry.update(proof(verify, data))
                r.save(out / "run.json", report)
                print(
                    "checked",
                    a.arm,
                    entry["case"],
                    entry["way"],
                    entry["proof"]["tokens"],
                    file=sys.stderr,
                    flush=True,
                )
        report["finished"] = True
        if a.arm not in plan.PEERS:
            report["peak"] = r.torch.cuda.max_memory_allocated()
        r.save(out / "run.json", report)

    def scalar(_cfg, tok, verify, report, ready):
        start(report, ready)
        parent = a.folder / a.arm.removesuffix("-scalar")
        base = read(parent / "run.json")
        check(
            base["finished"] and base["build"] == report["build"],
            "Mismatched single-token reference",
        )
        for (case, way), row in zip(plan.ORDER, base["attempts"], strict=True):
            data = read(parent / case / way / "tokens.json")
            check(
                data["input_ids"]
                == tasks.encode(
                    tok, plan.prompt(plan.frozen(a.updates, case), case, way)
                ),
                "Mismatched prompt",
            )
            result = {"case": case, "way": way, **proof(verify, data)}
            check(row["proof"] == result["proof"], "Changed FP32 logits or cache")
            report["attempts"].append(result)
            r.save(out / "run.json", report)
            print(
                "verified",
                a.arm,
                case,
                way,
                result["proof"]["tokens"],
                file=sys.stderr,
                flush=True,
            )
        report["finished"] = True
        r.save(out / "run.json", report)

    return collect, scalar


def main(a):
    sys.path.insert(0, str(a.engine / "experiments/qwen4-products"))
    import edit_plan as edit
    import handoff
    import patch_plan as plan
    import run as r

    validate = plan.check
    validate(a.arm in plan.PROFILES + plan.SCALARS, "Unexpected path")
    parent = a.arm.removesuffix("-scalar")
    rev = (
        plan.KREW
        if parent in edit.PROFILES
        else handoff.FAST
        if a.arm == "hibana"
        else handoff.KER
    )
    validate(
        git(a.engine, "rev-parse", "HEAD") == rev and a.engine.resolve() == r.ROOT,
        "Wrong source",
    )
    validate(not git(ROOT, "status", "--porcelain"), "Clean study required")
    for key in ("tasks.py", "rubric.py", "acceptance.py", "browser.sh", "flows.py"):
        validate(
            (HERE / key).read_bytes() == (r.tasks.HERE / key).read_bytes(),
            "Changed contract",
        )
    if parent in edit.PROFILES:
        validate(edit.ROOT == r.ROOT, "Wrong proposal checkout")
    for case in plan.CASES:
        plan.frozen(a.updates, case)
        handoff.original(a.original, case)
    collect, scalar = harness(a, r, plan, edit)
    with (
        patch.object(r, "exercise", collect),
        patch.object(r, "scalar", scalar),
        patch.dict(r.FLAGS, edit.FLAGS),
    ):
        if a.arm == "hibana":
            import extra_peer

            a.verify_only = False
            extra_peer.main(a)
        else:
            r.main(a)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm")
    for name in (
        "original",
        "updates",
        "edits",
        "folder",
        "root",
        "browser-python",
        "engine",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    for name in ("peer", "draft", "cached", "pack", "work", "hf"):
        p.add_argument("--" + name, type=Path)
    main(p.parse_args())
