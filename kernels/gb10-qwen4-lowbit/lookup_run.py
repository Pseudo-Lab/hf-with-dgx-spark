"""Paired prompt-lookup experiment on the complete Qwen4 text model."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import AutoTokenizer

import dash_run as dash
import evidence as ev
import lookup_check as check
import ranked_suffix_run as wide
import record as r
import retrieval_check
import search_check
import study


def select(runner, method):
    if method == "reference":
        return
    active = method != "mtp"
    runner.enable_suffix(
        active,
        wide=active,
        series=active,
        double=active,
        quad=active,
        octet=active,
        prompt_lookup=method in ("lookup", "wide", "edit", "guard"),
        prompt_lookup_127=method in ("wide", "edit", "guard"),
        repeat_edits=method in ("edit", "guard"),
        guard_edits=method == "guard",
    )


def measure(
    root, records, folder, mode, *, expanded=False, repeats=False, guards=False
):
    native = mode == "reference"
    dst = folder / (mode + ".json")
    ev.check(not dst.exists(), "Choose a new folder")
    base = ev.read(records / "reference.json")
    ev.validate(base, base)
    ctrl = None if native else ev.read(folder / "reference.json")
    if ctrl:
        check.audit(
            ctrl,
            base,
            None,
            git=True,
            expanded=expanded,
            repeats=repeats,
            guards=guards,
        )
    r.setup()
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    examples = check.workload(expanded=expanded, repeats=repeats, guards=guards)
    prompts = {k: r.q.encode(tok, v.prompt) for k, v in examples.items()}
    inputs = {k: p.input_ids[0].tolist() for k, p in prompts.items()}
    check.inputs(inputs, expanded=expanded, repeats=repeats, guards=guards)
    data = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    data.update(
        mode=mode,
        capacity=check.CAP,
        reference=None if native else ctrl["verified"],
        inputs=inputs,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        proof={},
        runs=[],
    )
    packages = None if native else dash.modules()
    model, ctx, _ = dash.prepare(
        root, data, native, capacity=check.CAP, packages=packages
    )
    plan = (
        ("reference",)
        if native
        else check.schedule(expanded=expanded, repeats=repeats, guards=guards)
    )
    with torch.inference_mode(), ExitStack() as stack:
        if native:
            runner = stack.enter_context(ctx)
            traces = r.native_stamp(model, tok)
        else:
            with packages[2].suffix.observe(split=True) as calls:
                runner = stack.enter_context(ctx)
            data["layout"] = wide.layout(runner, calls)
            print("capture", data["layout"], flush=True)
            check.ranked.placement(data["layout"], check.CAP)
            traces = r.runner_stamp(runner, tok)
        study.equal(traces, base["traces"], "Simple traces")
        data["traces"] = ev.fingerprint(traces)
        torch.cuda.reset_peak_memory_stats()
        for method in dict.fromkeys(plan):
            select(runner, method)
            observed = {}
            for k, x in prompts.items():
                ids = []
                proof = dash.proof(
                    model, runner, x, examples[k].limit, native, confirmed=ids
                )
                proof.update(ids=ids, decoded=tok.decode(ids, skip_special_tokens=True))
                if not native:
                    study.equal(
                        proof,
                        ctrl["proof"]["reference"][k],
                        "Full logits and committed state for " + k,
                    )
                observed[k] = proof
                print("proof", method, k, len(ids), flush=True)
            data["proof"][method] = observed
        for index, method in enumerate(plan):
            select(runner, method)
            cohort = {}
            for k in prompts if index < len(plan) / 2 else reversed(prompts):
                strategy = (
                    "mixer"
                    if method in ("answer", "lookup", "wide", "edit", "guard")
                    else method
                )
                row = dash.timed(
                    runner,
                    prompts[k],
                    examples[k].limit,
                    strategy,
                    data["proof"][method][k],
                )
                row["spans"] = [] if native else [list(x) for x in runner.prompt_spans]
                print(
                    method,
                    k,
                    round(check.dash.rate(row), 2),
                    len(row["spans"]),
                    flush=True,
                )
                cohort[k] = row
            data["runs"].append({"method": method, "samples": cohort})
        data["peak"] = torch.cuda.max_memory_allocated()
    data["verified"] = ev.fingerprint(data)
    r.save(folder / (mode + ".pending"), data)
    check.audit(
        data, base, ctrl, git=True, expanded=expanded, repeats=repeats, guards=guards
    )
    (folder / (mode + ".pending")).rename(dst)
    print("verified", data["verified"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "records", "folder"):
        p.add_argument(field, type=Path)
    p.add_argument("mode", choices=("reference", "mixer"))
    suite = p.add_mutually_exclusive_group()
    suite.add_argument("--expanded", action="store_true")
    suite.add_argument("--repeats", action="store_true")
    suite.add_argument("--guards", action="store_true")
    a = p.parse_args()
    measure(
        a.root,
        a.records,
        a.folder,
        a.mode,
        expanded=a.expanded,
        repeats=a.repeats,
        guards=a.guards,
    )
