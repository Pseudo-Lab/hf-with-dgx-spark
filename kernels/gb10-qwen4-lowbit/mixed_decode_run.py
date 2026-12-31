"""Same-process, two-graph trial of the W3/P4 experts on public GPUwerk inputs."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accuracy
import compact_mtp_run as compact
import dash_run
import draft_public_run as public
import evidence as ev
import expert_model_run as model
import mixed_decode_check as check
import ranked_panel_run as replay
import record as r
import retrieval_check
import search_check
import study


def selected(log):
    return [k for k in log if k.startswith("mixed_")]


def capture(api, d, runner, rows):
    active = {1: (runner.graph, runner.logits), **runner.blocks}
    ev.check(
        list(active) == [*range(1, 9), 16]
        and runner.block is runner.blocks[16]
        and not runner._wide_suffix
        and not runner._reuse_suffix
        and runner.head is None,
        "Expected MTP7 graphs",
    )
    alternate = {}
    with api.mixed_decode(), api.front.observe(graph_only=True) as names:
        alternate[1] = replay.single(runner, api)
        for n, block in runner.blocks.items():
            alternate[n] = type(block)(runner, n, runner.predictor.taps)
            runner._preflight(alternate[n])
    d["graphs"]["unrolled"] = selected(names)
    for key in check.ARMS:
        got = d["graphs"][key]
        expected = check.calls(rows, key)
        if got != expected:
            idx = next(
                (i for i, pair in enumerate(zip(got, expected)) if pair[0] != pair[1]),
                min(len(got), len(expected)),
            )
            raise ValueError(
                f"Different capture {key} at {idx}, {len(got)} vs {len(expected)}: {got[idx : idx + 3]} vs {expected[idx : idx + 3]}"
            )

    def choose(arm):
        group = {"base": active, "unrolled": alternate}[arm]
        runner.graph, runner.logits = group[1]
        runner.blocks = {n: v for n, v in group.items() if n != 1}
        runner.block = group[16]

    return choose


def compare(m, runner, tok, inputs, control, d, choose):
    _, native, _, ref = control
    d["short"] = {}
    for arm in check.ARMS:
        choose(arm)
        stamp = r.runner_stamp(runner, tok)
        study.equal(stamp, native["traces"], "Different short trace")
        d["short"][arm] = ev.fingerprint(stamp)
    d["requests"] = []
    for i, ((tag, x), expected) in enumerate(zip(inputs, ref["proof"], strict=True)):
        # One validation run per graph before starting this prompt's timers.
        # Copy all logits only here. No baseline recomputation inside timed calls.
        block = {"tag": tag, "checked": {}, "runs": []}
        order = check.sequence(i)
        for arm in order[:2]:
            choose(arm)
            proof = dash_run.proof(m, runner, x, check.cache.public.N, False)
            proof.update(input=accuracy.digest(x.input_ids[0].tolist()), tag=tag)
            events = public.events(runner, "mtp")
            study.equal(proof, expected, "Changed public output, logits or cache")
            study.equal(
                events, ref["run"]["timed"][i]["events"], "Changed public policy"
            )
            block["checked"][arm] = check.checks(proof, events)
        for arm in order:
            choose(arm)
            row = dash_run.timed(runner, x, check.cache.public.N, "mtp", expected)
            events = row.pop("events")
            study.equal(
                events, ref["run"]["timed"][i]["events"], "Changed timed policy"
            )
            row.update(
                arm=arm,
                tag=tag,
                schedule=ev.fingerprint(events),
                cache=ev.fingerprint(expected["cache"]),
            )
            block["runs"].append(row)
        d["requests"].append(block)
        print(
            "completed",
            tag,
            [round(t["total_ns"] / 1e6, 1) for t in block["runs"]],
            flush=True,
        )
    choose("base")


@torch.inference_mode()
def run(a):
    a.folder.mkdir(parents=True, exist_ok=True)
    dest = a.folder / (a.profile + ".json")
    pending = dest.with_suffix(".pending")
    ev.check(not dest.exists() and not pending.exists(), "Choose a fresh result path")
    r.setup()
    control = check.reference(a.inputs, a.profile, True)
    refs, _, stock, ref = control
    rows = refs["plans"]["plans"][a.profile]["stats"]["p4_counts"]
    api, rust, att, rms = dash_run.modules()
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    inputs = public.render(tok, a.source, stock)
    policy = check.cache.public.config("B")
    settings = check.cache.public.common.settings(check.cache.CONFIG, "rust")
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    path = a.private / "expert-cache" / (a.profile + ".safetensors")
    d.update(
        profile=a.profile,
        policy=policy,
        settings=settings,
        reference=ref["verified"],
        cache=study.file_hash(path),
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    study.equal(d["cache"], ref["cache"], "Portable cache digest")
    m = api.load_cache(a.root, path)
    api.prepare_(m)
    d["restored"] = model.decoded(api, m)
    study.equal(d["restored"], ref["restored"], "Changed expert operands")
    draft = api.load_mtp(
        a.root, depth=7, adaptive=True, binary=rust, projection_bits=(8, 4), **policy
    )
    d["layout"] = compact.projection(draft, policy["ko_prefix"])
    study.equal(d["layout"], ref["run"]["model"]["layout"], "Draft layout")
    torch.cuda.reset_peak_memory_stats()
    with ExitStack() as stack:
        with api.mixed_decode(False), api.front.observe(graph_only=True) as names:
            runner = stack.enter_context(
                api.decoder(
                    m,
                    att,
                    rms=rms,
                    router=True,
                    capacity=2048,
                    accelerated=True,
                    draft=draft,
                    retain_prefill=True,
                    **settings,
                )
            )
        d.update(graphs={"base": selected(names)}, prefill_bytes=runner.prefill_bytes)
        choose = capture(api, d, runner, rows)
        print("captured", a.profile, len(d["graphs"]["base"]), flush=True)
        compare(m, runner, tok, inputs, control, d, choose)
        d["peak"] = torch.cuda.max_memory_allocated()
    d["after"] = model.decoded(api, m)
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    result = check.audit(d, a.profile, control, True)
    pending.rename(dest)
    print("verified", result["combined"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "source", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    run(p.parse_args())
