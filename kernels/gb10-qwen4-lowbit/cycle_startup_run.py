"""One fresh, unscreened, 256-position periodic CLI run with setup clocks."""

import argparse
import contextlib
import io
import json
import sys
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns
from unittest.mock import patch

import accuracy
import basalt_speed_check
import cycle_startup_check as check
import generate
import record as r
import retrieval_check
import search_check
import study
import torch
from cycle_startup_check import ev


def trace(index):
    policy = check.ORDER[index]
    linked = generate._linked_options
    graphs = []
    spans = []
    calls = payload = 0

    @contextlib.contextmanager
    def select(api, args):
        stream = import_module(api.__name__ + ".stream").Stream
        test = import_module(api.__name__ + ".preflight")
        prefix = import_module(api.__name__ + ".preflight_bits")._Prefix
        standard, group, compare = stream._preflight, test.shared, prefix.check

        def bits(obj, runner, cache, actual, expected):
            nonlocal calls, payload
            compare(obj, runner, cache, actual, expected)
            ev.check(
                actual.dtype == torch.bfloat16
                and actual.shape == (actual.size(0), 1, ev.V),
                "Unexpected native logit rows",
            )
            calls += 1
            payload += actual.nbytes

        def measure(runner, blocks, callback):
            attempts = [[] for _ in blocks]
            fresh = [0 for _ in blocks]
            step = runner._step
            count = 0

            def single(*a, **kw):
                nonlocal count
                count += 1
                return step(*a, **kw)

            def hooks(stack, j, block):
                commit, verify = block.commit, block.verify

                def accept(obj, n):
                    attempts[j].append(n)
                    return commit(obj, n)

                def validate(*a, **kw):
                    fresh[j] += 1
                    return verify(*a, **kw)

                stack.enter_context(patch.object(block, "commit", accept))
                stack.enter_context(patch.object(block, "verify", validate))

            records = api.front._REUSE_PREFLIGHT.get()
            start = len(records)
            with contextlib.ExitStack() as stack:
                for j, block in enumerate(blocks):
                    hooks(stack, j, block)
                stack.enter_context(patch.object(runner, "_step", single))
                torch.cuda.synchronize()
                t = perf_counter_ns()
                callback()
                torch.cuda.synchronize()
                spans.append(perf_counter_ns() - t)
            for j, (block, row) in enumerate(zip(blocks, records[start:], strict=True)):
                ev.check(
                    attempts[j] == list(range(1, block.width + 1))
                    and row["commits"] == len(attempts[j])
                    and row["width"] == block.width
                    and fresh[j] == row["forwards"]
                    and row.get("reference_steps", count) == (count if j == 0 else 0),
                    "Incomplete preflight",
                )
                graphs.append(
                    row
                    | {
                        "reference_steps": count if j == 0 else 0,
                        "prefix_sum": sum(attempts[j]),
                    }
                )

        def ordinary(runner, block, *a, **kw):
            if block.width not in check.WIDTHS:
                return standard(runner, block, *a, **kw)
            return measure(runner, [block], lambda: standard(runner, block, *a, **kw))

        def shared(runner, blocks, records):
            return measure(runner, blocks, lambda: group(runner, blocks, records))

        with (
            linked(api, args),
            patch.object(stream, "_preflight", ordinary),
            patch.object(test, "shared", shared),
            patch.object(prefix, "check", bits),
        ):
            yield

    with patch.object(generate, "_linked_options", select):
        before = perf_counter_ns()
        generate.main()
        elapsed = perf_counter_ns() - before
    d = {
        "index": index,
        "policy": policy,
        "graphs": graphs,
        "times_ns": spans,
        "checks": calls,
        "logit_bytes": payload,
        "elapsed_ns": elapsed,
    }
    check.details(d, index)
    return d


def run(a):
    mode = a.mode
    policy = check.ORDER[a.index]
    r.setup()
    ref = check.cycle.gold(a.inputs, mode)
    previous = ev.read(a.inputs / "cycle-width" / (mode + ".json"))
    check.cycle.audit(previous, ref, mode, True)
    schedule = previous["methods"]["256"]["struct"]
    expected = check.settings(ref, mode, schedule, policy)
    content = (a.fixtures / "struct.ids").read_text()
    ids = generate.parse_prompt_ids(content, 32768)
    ev.check(
        len(ids) == 98
        and ids == list(basalt_speed_check.bench.tokens(a.fixtures)["struct"]),
        "Different JSON request",
    )
    cache = study.file_hash(a.cached) if a.cached else None
    ev.check(
        cache == ref.get("source"), "Use the original checkpoint or the stated W3 cache"
    )
    suffix = f"-{a.index}"
    dst = a.folder / (mode + suffix + ".json")
    pending = dst.with_suffix(".pending")
    a.folder.mkdir(parents=True, exist_ok=True)
    ev.check(not dst.exists() and not pending.exists(), "Pick a fresh output")
    d = r.named_environment(
        {n: retrieval_check.source(n) for n in sorted(check.SOURCES)}
    )
    d.update(
        mode=mode,
        previous=previous["verified"],
        reference=ref["verified"],
        cache=cache,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    output = io.StringIO()
    sys.argv = [
        "generate.py",
        str(a.root),
        "--spark",
        a.mode,
        "--linked-shared",
        "--linked-rows",
        "fused",
        "--qsa-bands",
        "--cycle-width",
        "256",
        *(["--cached", str(a.cached)] if a.cached else []),
        f"--{policy}-preflight",
        "--prompt-ids",
        "--jsonl",
        "--max-new-tokens",
        "8192",
        content,
    ]
    torch.cuda.reset_peak_memory_stats()
    with contextlib.redirect_stdout(output):
        d["startup"] = trace(a.index)
    (row,) = [
        json.loads(x) for x in output.getvalue().splitlines() if x.startswith("{")
    ]
    d.update(
        args={
            k: row.get(k, False)
            if k in ("share_preflight", "device_preflight")
            else row[k]
            for k in expected
        },
        tokens=len(row["generated_ids"]),
        output=accuracy.digest(row["generated_ids"]),
        peak=torch.cuda.max_memory_allocated(),
    )
    d.update({k: row[k] for k in ("total_seconds", "ttft_seconds", "decode_tok_s")})
    d["verified"] = ev.fingerprint(d)
    summary = check.audit(d, ref, previous, mode, a.index, True)
    r.save(pending, d)
    check.audit(ev.read(pending), ref, previous, mode, a.index, False)
    pending.rename(dst)
    print(mode, policy, d["tokens"], summary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "fixtures", "inputs", "folder"):
        p.add_argument(k, type=Path)
    p.add_argument("mode", choices=check.cycle.KEYS)
    p.add_argument("index", type=int, choices=range(len(check.ORDER)))
    p.add_argument("--cached", type=Path)
    run(p.parse_args())
