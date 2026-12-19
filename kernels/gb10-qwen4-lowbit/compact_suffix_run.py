"""Isolate compact QSA in two independent sets of BF16 verification graphs."""

import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accuracy
import basalt_speed_run as step
import compact_suffix_check as check
import context_run as context
import dash_run
import evidence as ev
import long_answers_run
import record as r
import retrieval_check
import search_check
import study
import vector_draft_run as vectors

source = check.source


def capture(att, runner, data):
    log = data["capture"] = {}
    compact = {}
    ev.check(
        runner.head is None and set(runner.blocks) == set(check.WIDTHS),
        "Wrong verifier set",
    )
    for n, b in runner.blocks.items():
        with att.compact_suffix() as hits:
            block = type(b)(
                runner,
                n,
                runner.predictor.taps,
                expert_tile=b.expert_tile,
                attn_tile=b.attn_tile,
                rust_mixer=b.rust_mixer,
            )
        ev.check(len(set(hits)) == 1, "Missing compact QSA or changed query width")
        cap, d = hits[0]
        log[str(n)] = {"capacity": cap, "queries": d, "calls": len(hits)}
        study.equal(
            log[str(n)],
            check.capture()[str(n)],
            "Not all QSA calls used the compact graph",
        )
        runner._preflight(block)
        compact[n] = block
        print("captured", n, log[str(n)], torch.cuda.max_memory_allocated(), flush=True)
    return dict(zip(check.ARMS, (runner.blocks, compact), strict=True))


def trial(api, att, runner, tok, d, native):
    graphs = capture(att, runner, d)
    runner.enable_suffix(wide=True, series=True, double=True, quad=True, octet=True)
    targets = {k: source.outputs(native, k) for k in check.CASES}
    inputs = {}
    for k, (cap, task) in source.CASES.items():
        prompt = source.text.metadata(cap)[task]
        ids = r.q.encode(tok, source.text.prompt(cap, task)).input_ids
        ev.check(
            ids.shape == (1, prompt["length"])
            and accuracy.digest(ids[0].tolist()) == prompt["ids"],
            "Changed input IDs",
        )
        inputs[k] = (ids, source.text.MAXIMUM[task])
        d["cases"][k] = {"input": prompt, "proof": {}}

    def sample(mode, k, inspect):
        x, limit = inputs[k]
        gold = targets[k]

        def generate():
            if inspect:
                return step.verify_generation(runner, x, limit)
            return step.time_generation(runner, x, gold, limit)

        with vectors.select(runner, graphs[mode]):
            result, calls = long_answers_run.execute(api, att, k, "B", generate)
            trace = step.history(runner, check.MODE, gold["tokens"])
        if inspect:
            study.equal(result, gold, "Native reference changed")
            d["cases"][k]["proof"][mode] = {
                "output": result,
                "calls": calls,
                "trace": trace,
            }
            print(
                "proof",
                mode,
                k,
                gold["tokens"],
                trace["widths"],
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
        else:
            study.equal(
                trace, d["cases"][k]["proof"][mode]["trace"], "Changed verification"
            )
            result.update(mode=mode, case=k, calls=calls, trace=trace)
            d["runs"].append(result)
            print(
                "sample",
                mode,
                k,
                (result["last_ns"] - result["first_ns"]) / 1e6,
                result["total_ns"] / 1e6,
                flush=True,
            )

    for k in check.CASES:
        for mode in check.ARMS:
            sample(mode, k, True)
        check.result(k, d["cases"][k], targets[k])
    for mode, k in check.schedule():
        sample(mode, k, False)


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / "measure.json"
    tmp = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not tmp.exists(), "Use a fresh folder")
    refs = source.control(a)
    base, native = refs
    cfg = check.policy()
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    d.update(
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        config=cfg,
        native={k: v["verified"] for k, v in native.items()},
        cases={},
        runs=[],
    )
    api, binary, att, rms = dash_run.modules()
    torch.cuda.reset_peak_memory_stats()
    model = context.staged_model(api, a.root)
    api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    draft = api.load_mtp(
        a.root, binary=binary, projection_bits=tuple(cfg["bits"]), **cfg["draft"]
    )
    with (
        att.rust_window(),
        api.front.linked_bf16(),
        api.front.linked_state(),
        api.front.linked_vocab32(),
        api.front.linked_vocab128(),
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            capacity=cfg["capacity"],
            retain_prefill=True,
            draft=draft,
            window_limit=cfg["window"],
            **cfg["settings"],
        ) as runner,
    ):
        d["traces"] = ev.fingerprint(r.runner_stamp(runner, tok))
        ev.check(d["traces"] == ev.fingerprint(base["traces"]), "Changed BF16 traces")
        trial(api, att, runner, tok, d, native)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(tmp, d)
    print(check.audit(ev.read(tmp), refs, True)["all"], flush=True)
    tmp.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    check.args(p)
    p.set_defaults(git=True)
    run(p.parse_args())
