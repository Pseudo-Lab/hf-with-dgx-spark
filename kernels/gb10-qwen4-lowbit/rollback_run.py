"""Inject deliberately wrong MTP candidates at every GB10 rollback length.

Only this diagnostic has access to future IDs. Never use it for timing.
"""

import argparse
from contextlib import contextmanager
from pathlib import Path

import kernels
import torch

import accuracy
import boundary
import evidence as ev
import greedy_run
import limits_check
import record as r
import retrieval_check
import rollback_check as check
import search_check
import study


@contextmanager
def substitute(runner, gold, proposal):
    worker = runner.predictor
    ev.check("propose" not in vars(worker), "Expected a fresh MTP proposer")

    starts = []

    def offer(take, room):
        offset = len(gold) - room
        use = proposal if offset == 1 else gold[offset : offset + min(7, room - 1)]
        if offset == 1:
            starts.append(use.copy())
        ev.check(1 <= len(use) < room and 1 <= take <= 8, "Bad committed prefix")
        return torch.tensor(use, dtype=torch.long, device=runner.device).view(
            -1, 1
        ), len(use)

    worker.propose = offer
    try:
        yield starts
    finally:
        del worker.propose


def observed(runner, count):
    return {
        "checked": runner.checked,
        "accepted": runner.accepted,
        "single": count - 1 - len(runner.accepted) - sum(runner.accepted),
    }


def exercise(runner, case, reference, results):
    size, count = limits_check.CASES[case]
    x = boundary.inputs(size, case)
    args = x.input_ids
    gold = greedy_run.restricted(runner, args, count, 7, True)
    ev.check(
        accuracy.digest(gold) == reference["output_sha256"],
        "Wrong fixed-length control",
    )
    state = greedy_run.cache_after(runner, size + count - 1)
    study.equal(state, reference["state"], "control cache")
    for width, hits, suffix in check.plans(case):
        guess = check.poison(gold, width, hits, suffix)
        expected = check.expected(reference, case, width, hits, suffix)
        # The real block verifier, commit graphs and outer greedy loop run unchanged.
        # Only the proposal source changes. Check the order that corrects the error,
        # then verify that a new request can follow it without observing the suffix.
        before = runner.head.projected
        with substitute(runner, gold, guess) as starts:
            full = boundary.candidate(runner, x, count)
            study.equal(observed(runner, count), expected["path"], "full path")
            study.equal(runner.head.projected, before, "full scores used the shortlist")
            ids = greedy_run.restricted(runner, args, count, 7, True)
            cache = greedy_run.cache_after(runner, size + count - 1)
        study.equal(starts, [guess, guess], "proposal was not injected twice")
        row = {
            "eos_ids": [t for t in starts[0] if t in check.EOS],
            "case": case,
            "width": width,
            "hits": hits,
            "suffix": suffix,
            "path": observed(runner, count),
            "projected": runner.head.projected - before,
            "input": accuracy.checksum(args),
            "output": accuracy.digest(ids),
            "state": ev.fingerprint(cache),
            "full": ev.fingerprint(full),
        }
        study.equal(row, expected, "injected proposal")
        results["rows"].append(row)
    # Back to ordinary model-generated candidates after every group.
    clean = boundary.candidate(runner, x, count)
    study.equal(clean, reference, "ordinary proposal after injection")
    results["restored"].append(ev.fingerprint(clean))
    print("checked", size, count, len(results["rows"]), flush=True)


def run(a):
    ev.check(not a.file.exists(), "Use a new output file")
    r.setup()
    reference = ev.read(a.reference)
    limits_check.audit(reference)
    builds = search_check.BUILDS
    data = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    data.update(
        build={p.name: study.experiment.check_build(p) for p in builds},
        config=check.CONFIG,
        control=reference["verified"],
        rows=[],
        restored=[],
    )
    api, rust, att, rms = [kernels.get_local_kernel(p / "build") for p in builds]
    model = api.load_lossless(a.root, dense="extended")
    api.prepare_(model, rust_experts=True, rust_qkv=True)
    draft = api.load_mtp(
        a.root, adaptive=True, depth=7, binary=rust, projection_bits=(8, 4)
    )
    with (
        torch.inference_mode(),
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            draft=draft,
            screen_head=True,
            screen_bits=4,
            retain_prefill=True,
            capacity=2048,
        ) as runner,
    ):
        study.equal(
            runner.prefill_bytes, check.CONFIG["prefill_bytes"], "unexpected prefill"
        )
        study.equal(runner.head.index.nbytes, 271173632, "unexpected head")
        for i in check.CASES:
            exercise(runner, i, reference["cases"][i], data)
    data["verified"] = ev.fingerprint(data)
    print(check.audit(data, reference, git=True), flush=True)
    r.save(a.file, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "reference", "file"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
