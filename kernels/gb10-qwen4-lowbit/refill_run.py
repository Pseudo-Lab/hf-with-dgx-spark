"""Measure fixed groups vs FIFO refill on the same 450 natural answers."""

import argparse
from pathlib import Path
from time import perf_counter_ns

import torch

import accelerated
import accuracy
import evidence as ev
import many_check as base
import many_run as runner
import record as r
import refill_check as check
import study
import summarize
import wiki_trace


def proof(worker, work, labels, step, refill, *, checked_moves=None, ahead=0):
    """Forward order only. Discard every score before the ID-only calls."""
    rows = []
    buffer = torch.empty(64 * 2**20, dtype=torch.uint8, device="cpu")
    for name, (_, _, limit) in check.SPLITS.items():
        indices = check.inputs(name, step)
        size = len(indices) if refill else worker.width
        run = worker.generate_queue if refill else worker.generate
        for j in range(0, len(indices), size):
            part = indices[j : j + size]
            xs = [work[i].input_ids for i in part]
            options = {"prefill_ahead": ahead} if ahead else {}
            ids, mats = run(xs, limit, output_logits=True, **options)
            if checked_moves is not None:
                checked_moves[name] = worker.transitions
            expected = base.natural_case(part, labels)
            for x, tokens, scores, gold in zip(xs, ids, mats, expected, strict=True):
                raw = torch.cat(scores).view(len(tokens), ev.V).float()
                ev.check(
                    torch.isfinite(raw).all() and raw.argmax(dim=-1).tolist() == tokens,
                    "Invalid full vocabulary",
                )
                row = {
                    "ids_sha256": accuracy.digest(x[0].tolist()),
                    "output_sha256": accuracy.digest(tokens),
                    "length": len(tokens),
                    "eos": tokens[-1] in accuracy.EOS,
                    "logits_sha256": wiki_trace.digest(raw, buffer),
                }
                study.equal(row, gold, "raw logits and output")
                rows.append(row)
            del mats, raw, scores
        print("proof", step, name, len(rows), flush=True)
    return ev.fingerprint(rows)


def timed(worker, work, indices, limit, refill):
    """One submission time per task family, including serial prefill."""
    xs = [work[i].input_ids for i in indices]
    width = worker.width
    before = worker.runner.head.projected
    groups = []
    trace = [] if worker._live is not None else None
    worker._mask_trace = trace
    start = r.clock()
    if refill:
        outputs, _ = worker.generate_queue(xs, limit)
        events = worker.events
        steps = worker.queue_steps
    else:
        for i in range(0, len(xs), width):
            admit = perf_counter_ns()
            result, _ = worker.generate(xs[i : i + width], limit)
            groups.append((admit, result, worker.arrivals))
    end = r.clock()
    worker._mask_trace = None
    if not refill:
        events = []
        outputs = []
        steps = 0
        for admit, batch, arrival in groups:
            for j, ids in enumerate(batch):
                events.append(
                    {
                        "slot": j,
                        "start_ns": admit,
                        "first_ns": arrival[0],
                        "last_ns": arrival[len(ids) - 1],
                        "first_step": steps,
                        "last_step": steps + len(ids) - 1,
                    }
                )
            outputs.extend(batch)
            steps += len(arrival) - 1
    items = []
    for i, tokens, event in zip(indices, outputs, events, strict=True):
        item = dict(event)
        for key in ("start_ns", "first_ns", "last_ns"):
            item[key] -= start
        item.update(
            position=i, tokens=len(tokens), output_sha256=accuracy.digest(tokens)
        )
        items.append(item)
    return {
        "limit": limit,
        "items": items,
        "total_ns": end - start,
        "steps": steps,
        "screened": worker.runner.head.projected - before,
        **(
            {"live_masks": [f"{v % 2**64:016x}" for v in trace]}
            if trace is not None
            else {}
        ),
    }


def measure(decoder, work, labels, data, idle):
    for step, method in enumerate(check.ORDER):
        width, refill, skip = check.condition(method, idle)
        print("setup", step, method, width, flush=True)
        torch.cuda.reset_peak_memory_stats()
        start = r.clock()
        worker = decoder.batch(width, skip_idle=skip)
        run = {
            "step": step,
            "method": method,
            "width": worker.width,
            "refill": refill,
            "setup_s": (r.clock() - start) / 1e9,
            "times": {},
        }
        if idle:
            run["skip_idle"] = worker._live is not None
        if step < 4:
            run["full"] = proof(worker, work, labels, step, refill)
        # The same four active positions per slot before each timed pass.
        # Use a fixed token count and check the screening path on reset.
        worker.generate([x.input_ids for x in work[:width]], 5, fixed=True)
        for name, (_, _, limit) in check.SPLITS.items():
            indices = check.inputs(name, step)
            value = timed(worker, work, indices, limit, refill)
            check.audit_segment(value, labels, indices, limit, width, refill, skip=skip)
            run["times"][name] = value
            print(
                "timed",
                step,
                method,
                name,
                value["steps"],
                round(value["total_ns"] / 1e9, 3),
                flush=True,
            )
        run["peak_bytes"] = torch.cuda.max_memory_allocated()
        check.check_pass(run, step, labels, data["storage"]["total"], idle=idle)
        data["runs"].append(run)
        print(
            "complete",
            step,
            check.stats(run["times"].values(), labels, width),
            flush=True,
        )
        del worker
        accelerated.release()


def measure_tail(decoder, work, labels, data):
    import drain_check as audit

    for step, method in enumerate(audit.ORDER):
        print("setup", step, method, audit.WIDTH, flush=True)
        torch.cuda.reset_peak_memory_stats()
        start = r.clock()
        worker = decoder.batch(audit.WIDTH, skip_idle=True)
        worker.set_prefill_group(audit.PREFILL)
        if method == "B":
            worker.enable_compact_tail()
        run = {
            "step": step,
            "method": method,
            "width": worker.width,
            "refill": True,
            "prefill_group": worker.prefill_group,
            "tiers": [w.width for w in worker._tails],
            "skip_idle": worker._live is not None,
            "setup_s": (r.clock() - start) / 1e9,
            "times": {},
        }
        if step < 2:
            run["checked_moves"] = {}
            run["full"] = proof(
                worker, work, labels, step, True, checked_moves=run["checked_moves"]
            )
        worker.generate([x.input_ids for x in work[: worker.width]], 5, fixed=True)
        for name, (_, _, limit) in check.SPLITS.items():
            reverse = step >= 2
            indices = check.inputs(name, 4 if reverse else 0)
            value = timed(worker, work, indices, limit, True)
            value["transitions"] = worker.transitions
            schedule = audit.audit_segment(value, labels, name, reverse, method == "B")
            run["times"][name] = value
            print(
                "timed",
                step,
                method,
                name,
                value["steps"],
                schedule["by_width"],
                round(value["total_ns"] / 1e9, 3),
                flush=True,
            )
        run["peak_bytes"] = torch.cuda.max_memory_allocated()
        data["runs"].append(run)
        print(
            "complete",
            step,
            check.stats(run["times"].values(), labels, worker.width),
            flush=True,
        )
        del worker
        accelerated.release()


def main(a):
    path = a.out / "runs.json"
    if path.exists():
        raise FileExistsError(path)
    r.setup()
    refs = base.controls(a.records, a.holdout, True)
    _, target, answers = refs
    if a.compact_tail:
        import drain_check as protocol
    else:
        protocol = check
    data = r.environment(
        [summarize.SOURCES.get(k, ev.HERE) / k for k in sorted(protocol.SOURCES)]
    )
    data.update(
        profile=target["profile"],
        traces_sha256=ev.fingerprint(target["traces"]),
        answers_sha256=answers["verified"],
        build={
            p.name: study.experiment.check_build(p)
            for p in (ev.HERE, summarize.ATTN, summarize.RMS)
        },
    )
    tok, work = runner.inputs(a.root, answers, range(450))

    def capture(api, decoder):
        if a.compact_tail:
            measure_tail(decoder, work, answers["results"], data)
        else:
            measure(decoder, work, answers["results"], data, a.idle)

    runner.measured(a, tok, data, target, capture)
    data["verified"] = ev.fingerprint(data)
    if a.compact_tail:
        protocol.validate(data, *refs, git=True)
    else:
        summary = check.validate(data, *refs, git=True, idle=a.idle)
        print(summary["comparisons"])
    r.save(path, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "records", "private", "holdout", "out"):
        parser.add_argument(name, type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--compact-tail",
        action="store_true",
        help="ABBA with 50 slots, grouped prefill and live expert masks",
    )
    mode.add_argument(
        "--idle",
        action="store_true",
        help="Use 50 slots and cross FIFO refill with live expert masks",
    )
    main(parser.parse_args())
