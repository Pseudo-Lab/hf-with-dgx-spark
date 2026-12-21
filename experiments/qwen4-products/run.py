"""Generate, interact with and audit Qwen4 products on one GB10.

This process never executes the generated response. Browser checks run through
acceptance.py, a separate Python environment and the bwrap Chrome launcher.
The answer returned to the user always comes from the first, timed pass.
"""

import argparse
import hashlib
import io
import json
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import rubric
import tasks

ROOT = tasks.HERE.parents[1]
LOW = ROOT / "kernels/gb10-qwen4-lowbit"
sys.path.insert(0, str(LOW))

import accuracy
import basalt_speed_run as check
import engines
import generate
import record as r
import search_check
import sparkles_check
import sparkles_run
import study

V = 248320
FLAGS = {
    "native": [],
    "bf16": ["--spark-1024", "bf16"],
    "w3": ["--spark-1024", "w3"],
    "channel4": [
        "--engine",
        "stream",
        "--capacity",
        "32768",
        "--rust-int8-mtp7",
        "--rust-gate-kv",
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
}


def ensure(test, message):
    if not test:
        raise ValueError(message)


def output_path(folder, case, turn):
    return folder / case / f"r{turn}"


def save(path, value):
    data = (
        json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        + "\n"
    )
    pending = path.with_suffix(".partial")
    with pending.open("x") as stream:
        stream.write(data)
    pending.replace(path)


def tensor(ids):
    return torch.tensor([ids], device="cuda", dtype=torch.long)


def decode(tok, ids):
    return tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)


def stop(ids, limit):
    ensure(
        0 < len(ids) <= limit
        and all(type(token) is int and 0 <= token < V for token in ids)
        and not set(ids[:-1]).intersection(accuracy.EOS)
        and (ids[-1] in accuracy.EOS or len(ids) == limit),
        "Invalid stream",
    )


def native(model, prompt, limit, inspect=False):
    cfg = r.q.greedy(model, limit)
    cfg.return_dict_in_generate = True
    cfg.output_logits = cfg.output_scores = inspect
    mask = torch.ones_like(prompt)
    timer = None if inspect else r.b.TokenTimer()
    start = r.clock()
    out = model.generate(
        input_ids=prompt, attention_mask=mask, generation_config=cfg, streamer=timer
    )
    end = r.clock()
    ids = out.sequences[0, prompt.size(1) :].tolist()
    stop(ids, limit)
    length = prompt.size(1) + len(ids) - 1
    state = r.cache_stamp(r.cached(out.cache), length)
    if not inspect:
        return ids, timing(timer, start, end, len(ids)), state
    ensure(len(out.logits) == len(out.scores) == len(ids), "Unaligned native output")
    h = hashlib.sha256()
    for i in range(0, len(ids), 64):
        labels = ids[i : i + 64]
        raw = torch.cat(out.logits[i : i + 64]).view(len(labels), V)
        scored = torch.cat(out.scores[i : i + 64]).view_as(raw)
        ensure(
            raw.dtype == scored.dtype == torch.float32
            and torch.isfinite(raw).all()
            and torch.equal(raw.view(torch.int32), scored.view(torch.int32))
            and scored.argmax(-1).tolist() == labels,
            "Non-greedy native output",
        )
        h.update(accuracy.bits(raw).cpu().numpy())
    return {
        "output": accuracy.digest(ids),
        "tokens": len(ids),
        "eos": ids[-1] in accuracy.EOS,
        "cache": state,
        "logits": h.hexdigest(),
    }


def timing(timer, start, end, n):
    ensure(len(timer.times) == n + 1, "Streamer mismatch")
    return {
        "total_ns": end - start,
        "first_ns": timer.times[1] - start,
        "last_ns": timer.times[-1] - start,
    }


def stream(runner, prompt, limit):
    timer = r.b.TokenTimer()
    start = r.clock()
    ids, _ = runner.generate(prompt, limit, streamer=timer)
    end = r.clock()
    stop(ids, limit)
    return (
        ids,
        timing(timer, start, end, len(ids)),
        check.cache(runner, prompt, len(ids)),
    )


def peer_call(call, prompt, limit):
    sample, metrics = call(
        {"ids": prompt, "ids_sha256": engines.digest(prompt), "n": limit}
    )
    ids = sample["output"]
    stop(ids, limit)
    return ids, metrics, None


def evaluate(a, attempt, case, turn):
    site = attempt / "browser"
    cmd = [
        str(a.browser_python),
        "-Bs",
        str(tasks.HERE / "acceptance.py"),
        case,
        str(turn),
        str(attempt / "response.txt"),
        str(site),
    ]
    start = perf_counter_ns()
    subprocess.run(
        cmd,
        check=True,
        timeout=180,
        env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "HOME": "/nonexistent"},
    )
    end = perf_counter_ns()
    report = json.loads((site / "assessment.json").read_bytes())
    ensure(
        report["feedback"] == rubric.feedback(case, turn, report["passed"]),
        "Changed rubric",
    )
    return report, end - start


def exercise(a, tok, run, verify, report, ready):
    """Perform the product flow first. Proof runs never supply product text."""
    report.update(prepare_ns=perf_counter_ns() - ready, attempts=[])
    folder = a.folder / a.arm
    folder.mkdir(exist_ok=False, parents=True)
    save(folder / "run.json", report)
    trials = []
    for case in tasks.CASES:
        prior = None
        failures = ()
        for turn in (1, 2, 3):
            prompt = tasks.prompt(case, turn, prior, failures)
            src = tasks.encode(tok, prompt)
            ensure(len(src) + tasks.LIMIT <= 32768, "Context overflow")
            attempt = output_path(folder, case, turn)
            attempt.mkdir(exist_ok=False, parents=True)
            print("begin", a.arm, case, turn, len(src), file=sys.stderr, flush=True)
            ids, stats, state = run(src)
            answer = decode(tok, ids)
            (attempt / "response.txt").write_bytes(answer.encode())
            data = {
                "case": case,
                "turn": turn,
                "request": tasks.digest(prompt.encode()),
                "input_ids": src,
                "response": tasks.digest(answer.encode()),
                "output_ids": ids,
                "eos": ids[-1] in accuracy.EOS,
                "timing": stats,
                "cache": state,
            }
            save(attempt / "tokens.json", data)
            score, elapsed = evaluate(a, attempt, case, turn)
            trial = {
                "case": case,
                "turn": turn,
                "test_ns": elapsed,
                "raw": tasks.digest((attempt / "tokens.json").read_bytes()),
                "assessment": tasks.digest(
                    (attempt / "browser/assessment.json").read_bytes()
                ),
            }
            report["attempts"].append(trial)
            trials.append((trial, data))
            save(folder / "run.json", report)
            print(
                "product",
                a.arm,
                case,
                turn,
                len(ids),
                round(stats["total_ns"] / 1e9, 3),
                sum(score["passed"].values()),
                len(score["passed"]),
                file=sys.stderr,
                flush=True,
            )
            prior = answer
            if turn == 2:
                failures = score["feedback"]
                if not failures:
                    break
    if verify is not None:
        for trial, data in trials:
            start = perf_counter_ns()
            proof = verify(data["input_ids"])
            elapsed = perf_counter_ns() - start
            gold = data["output_ids"]
            ensure(
                proof["output"] == accuracy.digest(gold)
                and proof["tokens"] == len(gold)
                and proof["eos"] == data["eos"]
                and proof["cache"] == data["cache"],
                "Separate logits pass differed from the real product",
            )
            trial["audit_ns"] = elapsed
            trial["proof"] = proof
            save(folder / "run.json", report)
            print(
                "proof",
                a.arm,
                trial["case"],
                trial["turn"],
                proof["tokens"],
                file=sys.stderr,
                flush=True,
            )
    report["finished"] = True
    if a.arm != "sparkles":
        report["peak"] = torch.cuda.max_memory_allocated()
    save(folder / "run.json", report)


def scalar(a, tok, verify, report, ready):
    """Independent, no-draft full-vocabulary run of each compressed reference."""
    name = a.arm.removesuffix("-scalar")
    base = a.folder / name
    prior = json.loads((base / "run.json").read_bytes())
    ensure(
        prior["finished"] and prior["cache_sha256"] == report["cache_sha256"],
        "Missing target",
    )
    report.update(prepare_ns=perf_counter_ns() - ready, attempts=[])
    folder = a.folder / a.arm
    folder.mkdir(exist_ok=False)
    for item in prior["attempts"]:
        case = item["case"]
        turn = item["turn"]
        p = output_path(base, case, turn) / "tokens.json"
        ensure(tasks.digest(p.read_bytes()) == item["raw"], "Changed greedy tokens")
        data = json.loads(p.read_bytes())
        ensure(
            tasks.digest(decode(tok, data["output_ids"]).encode()) == data["response"],
            "Changed text",
        )
        start = perf_counter_ns()
        proof = verify(data["input_ids"])
        report["attempts"].append(
            {
                "case": case,
                "turn": turn,
                "proof": proof,
                "audit_ns": perf_counter_ns() - start,
            }
        )
        save(folder / "run.json", report)
        ensure(proof == item["proof"], "Compressed reference changed")
        print(
            "verified", a.arm, case, turn, proof["tokens"], file=sys.stderr, flush=True
        )
    report["finished"] = True
    save(folder / "run.json", report)


def main(a):
    r.setup()
    ensure(a.root.name == tasks.REV and a.root.is_dir(), "Use the specified checkpoint")
    ensure(not (a.folder / a.arm).exists(), "Use a new result directory")
    ensure(
        subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT) == b"",
        "Use a clean checkout",
    )
    files = {
        str(f.relative_to(ROOT)): f
        for f in (
            *tasks.HERE.glob("*.py"),
            tasks.HERE / "browser.sh",
            LOW / "generate.py",
            LOW / "basalt_speed_run.py",
            LOW / "record.py",
            LOW / "sparkles_run.py",
            LOW / "spark_profile.py",
            ROOT / "kernels/gb10-rmsnorm-gated/benchmark_model.py",
            ROOT / "kernels/gb10-rmsnorm-gated/quality.py",
        )
    }
    report = r.named_environment(files)
    report.update(
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        arm=a.arm,
        flags=FLAGS[a.arm],
        limit=tasks.LIMIT,
        warm_tokens=32,
        cache_sha256=study.file_hash(a.cached) if a.cached else None,
    )
    ensure(report["revision"] == tasks.REV, "Unexpected experiment model")
    ensure(
        (a.arm.removesuffix("-scalar") in ("channel4", "w3")) == bool(a.cached),
        "Wrong low-bit source",
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    warm = tasks.encode(tok, tasks.WARM)
    report["warm_input"] = warm
    if a.arm == "sparkles":
        import build_peer

        options = SimpleNamespace(bin=a.peer, mode="df", pack=a.pack, draft=a.draft)
        info = json.loads((a.peer / "build.json").read_bytes())
        ensure(
            info["driver"] == tasks.digest(build_peer.driver())
            and info["revision"] == build_peer.peer.UPSTREAM
            and info["binary"] == study.file_hash(a.peer / "gb10_peer"),
            "Unknown Sparkles binary",
        )
        for key, (size, sha) in sparkles_check.FILES.items():
            path = (
                a.pack if key in (sparkles_check.MODEL, sparkles_check.PLE) else a.draft
            ) / key
            ensure(
                path.stat().st_size == size and study.file_hash(path) == sha,
                "Changed external weights",
            )
        ensure(a.draft.name == engines.VDRAFT, "Changed draft")
        report.update(
            peer=info,
            pack=sparkles_check.PACK,
            draft=a.draft.name,
            files=sparkles_check.FILES,
        )
        ready = perf_counter_ns()
        with sparkles_run.session(options) as (duration, call):
            report["engine_seconds"] = duration
            peer_call(call, warm, 32)
            exercise(
                a,
                tok,
                lambda src: peer_call(call, src, tasks.LIMIT),
                None,
                report,
                ready,
            )
        return

    torch.cuda.reset_peak_memory_stats()
    if a.arm == "native":
        ready = perf_counter_ns()
        model = r.b.load_model(a.root)
        native(model, tensor(warm), 32)
        exercise(
            a,
            tok,
            lambda src: native(model, tensor(src), tasks.LIMIT),
            lambda src: native(model, tensor(src), tasks.LIMIT, inspect=True),
            report,
            ready,
        )
        return

    report["build"] = {
        p.name: study.experiment.check_build(p) for p in search_check.BUILDS
    }
    ready = perf_counter_ns()

    def after(runner, _tok, inputs):
        ensure(
            len(inputs) == 1
            and inputs[0].flatten().tolist() == warm
            and runner.head is None,
            "Unexpected warm-up or screened target",
        )

        def verify(src):
            return check.verify_generation(runner, tensor(src), tasks.LIMIT)

        if a.arm.endswith("-scalar"):
            ensure(
                not getattr(runner, "predictor", None),
                "A scalar reference cannot use a draft",
            )
            scalar(a, tok, verify, report, ready)
        else:
            ensure(getattr(runner, "predictor", None) is not None, "Missing draft")
            exercise(
                a,
                tok,
                lambda src: stream(runner, tensor(src), tasks.LIMIT),
                verify,
                report,
                ready,
            )

    argv = [
        "generate.py",
        str(a.root),
        *FLAGS[a.arm],
        *(["--cached", str(a.cached)] if a.cached else []),
        "--prompt-ids",
        "--max-new-tokens",
        "32",
        ",".join(map(str, warm)),
    ]
    with patch.object(sys, "argv", argv), redirect_stdout(io.StringIO()):
        generate.main(after_requests=after)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=tuple(FLAGS))
    for field in (
        "root",
        "folder",
        "browser-python",
        "cached",
        "peer",
        "draft",
        "pack",
    ):
        p.add_argument(
            "--" + field,
            type=Path,
            required=field in ("root", "folder", "browser-python"),
        )
    main(p.parse_args())
