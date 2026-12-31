"""Time synthetic target qualification separately from generation and graph capture."""

import argparse
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

import accuracy
import dash_run
import evidence as ev
import preflight_check as check
import record as r
import retrieval_check
import search_check
import study


def digest(runner, last):
    n = runner.length
    ev.check(
        last.shape == (1, 1, ev.V) and int(runner.position.item()) == n,
        "Wrong position or head",
    )
    return {
        "length": n,
        "logits": accuracy.checksum(last.float()),
        "cache": r.cache_stamp(r.from_runner(runner, n), n),
    }


def serial(runner):
    """No verifier or rollback between these independent reference steps."""
    ids = (torch.arange(19, device=runner.device) * 13 + 135).view(1, -1)
    runner._load(runner._prefill(ids).cache, ids.size(1))
    tokens = (torch.arange(max(check.WIDTHS), device=runner.device) * 23 + 112).view(
        -1, 1
    )
    return [digest(runner, runner._step(t)) for t in tokens.split(1)]


class Probe:
    """Wrap only graph entry points. Copy and hash state outside timed trials."""

    def __init__(self, runner, w, *, hashing):
        self.runner = runner
        self.inner = runner.blocks[w]
        self.width = self.inner.width
        self.logits = self.inner.logits
        self.hashing = hashing
        self.hashes = []
        self.commits = []
        self.calls = 0

    def verify(self, now, guesses):
        self.calls += 1
        self.outputs = self.inner.verify(now, guesses)
        return self.outputs

    def commit(self, runner, take):
        self.inner.commit(runner, take)
        self.commits.append(take)
        if self.hashing:
            row = digest(runner, self.outputs[take - 1 : take])
            self.hashes.append(ev.fingerprint(row))


def time_one(runner, w, restart):
    fn = runner._step
    probes = Probe(runner, w, hashing=False)
    inputs = []

    def step(token):
        # Keep the actual token views. Transfer only after timing ends.
        inputs.append(token)
        return fn(token)

    with patch.object(runner, "_step", step):
        begin = r.clock()
        runner._preflight(probes, restart=restart)
        elapsed = r.clock() - begin
    ids = torch.cat(inputs).flatten().tolist()
    steps = check.schedule(w, restart)
    ev.check(
        ids == [112 + 23 * (n - 1) for n in steps] and probes.calls == w,
        "Unexpected verification history",
    )
    return {
        "width": probes.width,
        "tile": probes.inner.expert_tile,
        "steps": len(ids),
        "schedule": ev.fingerprint([(t - 112) // 23 + 1 for t in ids]),
        "commits": probes.commits,
        "ns": elapsed,
    }


def run(args):
    path = args.out / "trials.json"
    ev.check(not path.exists(), "Refusing to replace timing")
    r.setup()
    base = ev.read(args.records / "reference.json")
    ev.validate(base, base)
    data = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    data.update(
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        mode="tiles",
        prefixes={},
        runs=[],
    )
    tok = AutoTokenizer.from_pretrained(
        args.root / "tokenizer-compat", local_files_only=True
    )
    _model, active, _ = dash_run.prepare(args.root, data, False)
    begin = r.clock()
    with torch.inference_mode(), active as runner:
        data["startup_ns"] = r.clock() - begin
        print("startup", data["startup_ns"] / 1e9, flush=True)
        data["serial"] = serial(runner)
        for w in check.WIDTHS:
            probe = Probe(runner, w, hashing=True)
            runner._preflight(probe)
            study.equal(
                probe.hashes, check.prefix_hashes(data["serial"], w), "serial state"
            )
            data["prefixes"][str(w)] = probe.hashes
            print("checked", w, flush=True)
        for i, method in enumerate(check.ORDER):
            blocks = []
            for w in check.WIDTHS:
                row = time_one(runner, w, method == "restart")
                blocks.append(row)
                print("timed", i, method, w, row["steps"], row["ns"] / 1e9, flush=True)
            data["runs"].append({"mode": method, "blocks": blocks})
        runner.enable_suffix(True, wide=True, series=True, double=True, quad=True)
        data["traces"] = r.runner_stamp(runner, tok)
        study.equal(data["traces"], base["traces"], "native answer, logits and state")
    data["verified"] = ev.fingerprint(data)
    check.audit(data, base, git=True)
    r.save(path, data)
    print("verified", data["verified"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for flag in ("root", "records", "out"):
        cli.add_argument(flag, type=Path)
    run(cli.parse_args())
