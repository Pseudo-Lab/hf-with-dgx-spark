"""Re-run actual GB10 maintenance requests with GPU energy reads outside generation."""

import argparse
import io
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import energy_meter
import energy_plan as plan

check = plan.check


def git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


def exercise(args, r, tok, live, generate, runner=None):
    import tasks
    from handoff import prompt

    pin, inputs = plan.cases(args.process, args.updates, args.edits)
    check(live == pin, "Engine settings or model changed")
    if runner is not None:
        import edit_plan
        from run_edits import history
    for app, source in inputs.items():
        text = prompt(args.source, app)
        check(
            source["data"]["request"] == plan.sha(text.encode())
            and tasks.encode(tok, text) == source["data"]["input_ids"],
            "Unexpected input tokens",
        )
    dest = args.folder / (args.process + ".json")
    order = plan.order(args.process)
    doc = {
        "process": args.process,
        "engine": live,
        "revision": git(plan.ROOT, "rev-parse", "HEAD"),
        "sources": {f: plan.sha((plan.HERE / f).read_bytes()) for f in plan.STUDY},
        "trials": [],
        "finished": False,
    }
    r.save(dest, doc)
    with energy_meter.Meter() as meter:
        check(
            (meter.gpu, meter.driver) == (pin["gpu"], pin["driver"]),
            "Wrong NVIDIA device or driver",
        )
        for i, (case, rule) in enumerate(order, 1):
            sample = inputs[case]
            reference = sample["data"]
            # Only the input is passed to the engine. Output is checked afterwards.
            ids = list(reference["input_ids"])
            if runner is not None:
                edit_plan.set_rule(runner, args.arm, rule)
            print(
                "begin",
                args.process,
                i,
                len(order),
                case,
                rule,
                file=sys.stderr,
                flush=True,
            )
            t = meter.temp()
            value, window = meter.call(lambda ids=ids: generate(ids))
            temp = meter.temp()
            generated, timing, cache = value
            b = energy_meter.bounds(window)
            check(
                0 < timing["total_ns"] <= b["outer_ns"], "Inconsistent monotonic clocks"
            )
            raw = r.decode(tok, generated).encode()
            actual = {
                "input_ids": ids,
                "output_ids": generated,
                "cache": cache,
                "response": plan.sha(raw),
            }
            diff = plan.difference(reference, actual)
            trace = plan.digest(history(runner)) if runner is not None else None
            if trace != sample["traces"].get(rule):
                diff.append("trace")
            trial = {
                "case": case,
                "rule": rule,
                "temperature": [t, temp],
                "source": sample["source"],
                "input": plan.digest(ids),
                "tokens": len(generated),
                "output": plan.digest(generated),
                "cache": plan.digest(cache),
                "response": actual["response"],
                "trace": trace,
                "timing": timing,
                "window": window,
                "diff": diff,
            }
            doc["trials"].append(trial)
            r.save(dest, doc)
            print(
                "recorded",
                args.process,
                i,
                len(order),
                case,
                rule,
                b["mj"],
                "mJ",
                b["outer_ns"],
                "ns",
                diff,
                file=sys.stderr,
                flush=True,
            )
    doc["finished"] = True
    r.save(dest, doc)


def run_edits(args, r):
    import edit_plan
    import tasks

    r.r.setup()
    profile = args.arm
    check(
        profile in edit_plan.PROFILES and bool(args.cached) == (profile != "bf16"),
        "Wrong profile",
    )
    tok = r.AutoTokenizer.from_pretrained(
        args.root / "tokenizer-compat", local_files_only=True
    )
    warm = tasks.encode(tok, tasks.WARM)
    info = r.r.environment(())
    info.update(
        commit=git(args.engine, "rev-parse", "HEAD"),
        arm=profile,
        flags=edit_plan.FLAGS[profile],
        limit=tasks.LIMIT,
        warm_input=warm,
        warm_tokens=32,
        cache_sha256=r.study.file_hash(args.cached) if args.cached else None,
        build={
            p.name: r.study.experiment.check_build(p) for p in r.search_check.BUILDS
        },
    )

    def measure(runner, _tok, inputs):
        check(
            len(inputs) == 1
            and inputs[0].flatten().tolist() == warm
            and runner._code_lookup
            and runner.head is None
            and max(runner.blocks) == edit_plan.LIMITS[profile],
            "Different graph pool or warmup",
        )

        def call(ids):
            return r.stream(runner, r.tensor(ids), tasks.LIMIT)

        exercise(args, r, tok, plan.identity(info), call, runner)

    argv = [
        "generate.py",
        str(args.root),
        *edit_plan.FLAGS[profile],
        *(["--cached", str(args.cached)] if args.cached else []),
        "--prompt-ids",
        "--max-new-tokens",
        "32",
        ",".join(map(str, warm)),
    ]
    with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
        r.generate.main(after_requests=measure)


def main(a):
    a.arm = a.process.removeprefix("edit-")
    sys.path.insert(0, str(a.engine / "experiments/qwen4-products"))
    import run as r
    import tasks

    check(
        git(a.engine, "rev-parse", "HEAD") == plan.revision(a.process)
        and r.ROOT == a.engine.resolve(),
        "Wrong generation checkout",
    )
    check(a.root.name == tasks.REV and a.root.is_dir(), "Wrong checkpoint")
    check(
        not git(plan.ROOT, "status", "--porcelain")
        and not git(a.engine, "status", "--porcelain"),
        "Use clean checkouts",
    )
    check(not (a.folder / (a.process + ".json")).exists(), "Choose a fresh path")
    a.folder.mkdir(parents=True, exist_ok=True)
    if a.process in plan.BASELINE:

        def record(_a, tok, generate, _verify, report, _ready):
            exercise(a, r, tok, plan.identity(report), generate)

        with patch.object(r, "exercise", record):
            if a.arm == "hibana":
                import extra_peer

                a.verify_only = False
                extra_peer.main(a)
            else:
                r.main(a)
    else:
        run_edits(a, r)
    check(
        plan.read(a.folder / (a.process + ".json"))["finished"], "Missing energy record"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("process", choices=plan.PROCESSES)
    for key in ("root", "source", "updates", "edits", "folder", "engine"):
        p.add_argument("--" + key, type=Path, required=True)
    for key in ("peer", "draft", "cached", "pack", "work", "hf"):
        p.add_argument("--" + key, type=Path)
    main(p.parse_args())
