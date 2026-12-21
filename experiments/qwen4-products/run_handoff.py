"""One genuine maintenance request per app, followed by a separate clock replay."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

SITE = Path(__file__).resolve().parent
ROOT = SITE.parents[1]
FILES = (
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


def ensure(ok, message):
    if not ok:
        raise ValueError(message)


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def read(path):
    return json.loads(path.read_bytes())


def harness(args, r, h):
    tasks = h.tasks
    out = args.folder / args.arm

    def sources(report, ready):
        report.update(
            prepare_ns=perf_counter_ns() - ready,
            study=git(ROOT, "rev-parse", "HEAD"),
            study_sources={
                str((SITE / k).relative_to(ROOT)): tasks.digest((SITE / k).read_bytes())
                for k in FILES
            },
            attempts=[],
            replay=[],
            finished=False,
        )
        ensure(report["arm"] == args.arm, "Engine identity")
        base = read(args.original / args.arm / "run.json")
        ensure(
            base["finished"]
            and all(
                base[k] == report[k]
                for k in (
                    "commit",
                    "arm",
                    "revision",
                    "warm_input",
                    "limit",
                    "flags",
                    "cache_sha256",
                    "sources",
                )
            ),
            "Changed build, inputs or evaluation",
        )
        for k in ("build", "peer", "draft", "pack", "files"):
            ensure(report.get(k) == base.get(k), "Different dependency " + k)
        out.mkdir(parents=True, exist_ok=False)
        r.save(out / "run.json", report)
        return base

    def browser(case, home):
        cmd = [
            str(args.browser_python),
            "-Bs",
            str(SITE / "accept_handoff.py"),
            str(args.original),
            case,
            str(home / "response.txt"),
            str(home / "browser"),
        ]
        start = perf_counter_ns()
        subprocess.run(
            cmd,
            check=True,
            timeout=280,
            env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": "/nonexistent"},
        )
        return perf_counter_ns() - start

    def prove(v, data):
        start = perf_counter_ns()
        proof = v(data["input_ids"])
        took = perf_counter_ns() - start
        output = data["output_ids"]
        ensure(
            proof["tokens"] == len(output)
            and proof["output"] == r.accuracy.digest(output)
            and proof["cache"] == data["cache"]
            and proof["eos"] == data["eos"],
            "Independent proof changed the deployed answer",
        )
        return {"proof": proof, "audit_ns": took}

    def replay(base, record, generate):
        # The maintenance task and the frozen development history never share
        # a prefix cache. Replay starts only when the three new files are final.
        for src in reversed(base["attempts"]):
            case, turn = src["case"], src["turn"]
            path = args.original / args.arm / case / f"r{turn}" / "tokens.json"
            raw = path.read_bytes()
            ensure(tasks.digest(raw) == src["raw"], "Edited original request")
            old = json.loads(raw)
            print(
                "replaying",
                args.arm,
                case,
                turn,
                len(old["input_ids"]),
                file=sys.stderr,
                flush=True,
            )
            start = perf_counter_ns()
            ids, timing, state = generate(old["input_ids"])
            outer = perf_counter_ns() - start
            ensure(
                ids == old["output_ids"]
                and state == old["cache"] == src["proof"]["cache"],
                "Replaying unchanged tokens did not match",
            )
            ensure(
                0 < timing["total_ns"] <= outer, "Invalid inner and outer clock order"
            )
            record["replay"].append(
                {
                    "case": case,
                    "turn": turn,
                    "original": src["raw"],
                    "inputs": r.engines.digest(old["input_ids"]),
                    "output": r.engines.digest(ids),
                    "cache": state,
                    "timing": timing,
                    "outer_ns": outer,
                }
            )
            r.save(out / "run.json", record)
            print(
                "replayed",
                args.arm,
                case,
                turn,
                timing["total_ns"],
                file=sys.stderr,
                flush=True,
            )

    def exercise(a, tok, generate, verify, report, ready):
        base = sources(report, ready)
        attempts = []
        for case in tasks.CASES:
            home = out / case
            prompt = h.prompt(args.original, case)
            src = tasks.encode(tok, prompt)
            ensure(len(src) + tasks.LIMIT + 16 < 16384, "Common context exceeded")
            print(
                "begin handoff", args.arm, case, len(src), file=sys.stderr, flush=True
            )
            home.mkdir()
            start = perf_counter_ns()
            ids, timing, state = generate(src)
            outer = perf_counter_ns() - start
            ensure(0 < timing["total_ns"] <= outer, "Unexpected timing boundary")
            text = r.decode(tok, ids)
            (home / "response.txt").write_bytes(text.encode())
            data = {
                "case": case,
                "request": tasks.digest(prompt.encode()),
                "input_ids": src,
                "output_ids": ids,
                "response": tasks.digest(text.encode()),
                "timing": timing,
                "outer_ns": outer,
                "cache": state,
                "eos": ids[-1] in r.accuracy.EOS,
            }
            r.save(home / "tokens.json", data)
            entry = {"case": case, "test_ns": browser(case, home)}
            for key, filename in [
                ("raw", "tokens.json"),
                ("assessment", "browser/assessment.json"),
                ("extra", "browser/extra.json"),
            ]:
                entry[key] = tasks.digest((home / filename).read_bytes())
            attempts.append((entry, data))
            report["attempts"].append(entry)
            r.save(out / "run.json", report)
            print(
                "handoff",
                args.arm,
                case,
                len(ids),
                timing["total_ns"],
                file=sys.stderr,
                flush=True,
            )
        if verify is not None:
            replay(base, report, generate)
            for entry, data in attempts:
                entry.update(prove(verify, data))
                r.save(out / "run.json", report)
                print(
                    "checked",
                    args.arm,
                    entry["case"],
                    entry["proof"]["tokens"],
                    file=sys.stderr,
                    flush=True,
                )
        report["finished"] = True
        if args.arm not in h.PEERS:
            report["peak"] = r.torch.cuda.max_memory_allocated()
        r.save(out / "run.json", report)

    def scalar(a, tok, verify, report, ready):
        sources(report, ready)
        source = args.folder / args.arm.removesuffix("-scalar")
        parent = read(source / "run.json")
        ensure(
            parent["finished"]
            and parent["build"] == report["build"]
            and parent["cache_sha256"] == report["cache_sha256"],
            "Changed reference data",
        )
        for case, item in zip(tasks.CASES, parent["attempts"], strict=True):
            data = read(source / case / "tokens.json")
            ensure(item["case"] == case == data["case"], "Wrong file")
            entry = {"case": case, **prove(verify, data)}
            ensure(item["proof"] == entry["proof"], "Different reference logits")
            report["attempts"].append(entry)
            r.save(out / "run.json", report)
            print(
                "verified",
                args.arm,
                case,
                entry["proof"]["tokens"],
                file=sys.stderr,
                flush=True,
            )
        report["finished"] = True
        r.save(out / "run.json", report)

    return exercise, scalar


def main(args):
    # The GPU and tokenizer come from the exact, unmodified application
    # checkout. Only this study and the extra browser checks are new.
    sys.path.insert(0, str(args.engine / "experiments/qwen4-products"))
    import handoff as h
    import run as r

    ensure(
        args.arm in h.ARMS + h.SCALARS and not (args.folder / args.arm).exists(),
        "Choose a clean output",
    )
    ensure(
        git(args.engine, "rev-parse", "HEAD")
        == (h.FAST if args.arm == "hibana" else h.KER)
        and args.engine.resolve() == r.ROOT,
        "Unknown generation checkout",
    )
    ensure(not git(ROOT, "status", "--porcelain"), "Use a clean study checkout")
    for name in ("tasks.py", "rubric.py", "flows.py", "acceptance.py", "browser.sh"):
        ensure(
            (SITE / name).read_bytes() == (h.tasks.HERE / name).read_bytes(),
            "Changed evaluation",
        )
    for case in h.tasks.CASES:
        h.original(args.original, case)
    flow, scalar = harness(args, r, h)
    with patch.object(r, "exercise", flow), patch.object(r, "scalar", scalar):
        if args.arm == "hibana":
            import extra_peer

            args.verify_only = False
            extra_peer.main(args)
        else:
            r.main(args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm")
    for f in ("root", "original", "engine", "browser-python", "folder"):
        p.add_argument("--" + f, required=True, type=Path)
    for f in ("peer", "draft", "cached", "pack", "work", "hf"):
        p.add_argument("--" + f, type=Path)
    main(p.parse_args())
