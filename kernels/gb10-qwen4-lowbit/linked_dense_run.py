"""Time all linked BF16 schedules after independent output and cache checks."""

import argparse
from collections import Counter
from importlib import import_module
from pathlib import Path

import torch
from transformers import AutoTokenizer

import basalt_dense_run as dense
import basalt_speed_run as base
import context_run as context
import dash_run
import evidence as ev
import linked_dense_check as check
import record as r
import retrieval_check
import search_check
import study
import vector_draft_run as vectors


def capture(api, runner, name):
    if name == "control":
        return runner.blocks, {}
    mod = import_module(api.__name__ + ".target")
    blocks = dict(runner.blocks)
    log = {}
    with (
        api.front.linked_bf16(name != "carry32"),
        api.front.linked_state(),
        api.front.linked_vocab32(),
        api.front.linked_vocab128(name in ("head128", "paired")),
    ):
        for w in check.WIDTHS:
            with api.front.observe(graph_only=True) as hits:
                block = mod.Block(
                    runner,
                    w,
                    runner.predictor.taps,
                    attn_tile=32,
                    expert_tile=32,
                    rust_mixer=True,
                )
            calls = dict(
                Counter(
                    hit
                    for hit in hits
                    if (
                        hit.startswith(("vocab", "bf16_"))
                        or hit in ("panel_joint", "panel_query", "carry16")
                    )
                )
            )
            if name == "paired":
                calls["paired_qsa"] = mod.pair_linked(block, runner.predictor.taps)
            print(
                "capture", name, w, calls, torch.cuda.max_memory_allocated(), flush=True
            )
            study.equal(
                calls, check.calls(name)[str(w)], "Missing linked BF16 operation"
            )
            runner._preflight(block)
            blocks[w] = block
            log[str(w)] = calls
    return blocks, log


def experiment(api, runner, tok, prompts, d, prior):
    runner.enable_suffix(
        wide=True, series=True, double=True, quad=True, octet=True, periodic=True
    )
    expected = prior["checked"][check.CONTROL]
    graphs = {}
    for name in check.MODES:
        graphs[name], calls = capture(api, runner, name)
        events = {}
        with vectors.select(runner, graphs[name]):
            for k, x in prompts.items():
                proof = base.proof(runner, x, k, tok)
                study.equal(proof, d["proof"][k], "Native result changed: " + k)
                hits = base.history(runner, check.CONTROL, proof["tokens"])
                events[k] = hits | {"proof": ev.fingerprint(proof)}
                study.equal(events[k], expected[k], "Different path: " + k)
                if name == "paired":
                    route = {
                        "history": [
                            list(row)
                            for row in zip(
                                runner.drafted,
                                runner.checked,
                                runner.accepted,
                                runner.copied,
                                strict=True,
                            )
                        ],
                        "cycles": list(runner.periodic_steps),
                        "paired": list(runner.paired_steps),
                    }
                    indices, _ = check.dispatch(route, hits, proof["tokens"], x.size(1))
                    check.check_path(route["paired"], indices)
                    d["route"][k] = route
                else:
                    ev.check(not runner.paired_steps, "Unrequested graph")
                print("exact", name, k, proof["tokens"], hits["widths"], flush=True)
        d["checks"][name] = {"capture": calls, "events": events}
    for j, name in enumerate(d["config"]["order"]):
        with vectors.select(runner, graphs[name]):
            for k in check.CASES if j < len(check.MODES) else check.CASES[::-1]:
                gold = d["proof"][k]
                row = base.timed(runner, prompts[k], gold, k)
                row.update(base.history(runner, check.CONTROL, gold["tokens"]))
                row["paired"] = list(runner.paired_steps)
                dense.log(d, row, name, k)


@torch.inference_mode()
def run(a):
    r.setup()
    raw = check.dense.bench.tokens(a.fixtures)
    fixtures = check.dense.bench.manifest(raw)
    ref, prior = check.previous(a.prior, a.records, True)
    study.equal(fixtures, ref["fixtures"], "Changed fixtures")
    a.folder.mkdir(exist_ok=True, parents=True)
    path = a.folder / "measure.json"
    pending = path.with_suffix(".pending")
    ev.check(not path.exists() and not pending.exists(), "Use a fresh result")
    cfg = check.policy()
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        config=cfg,
        fixtures=fixtures,
        reference=ref["verified"],
        prior=prior["verified"],
        storage=prior["storage"],
        target=ref["target"],
        proof=ref["proof"],
        runs=[],
        checks={},
        route={},
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    prompts = {
        k: torch.tensor([raw[k]], device="cuda", dtype=torch.long) for k in check.CASES
    }
    torch.cuda.reset_peak_memory_stats()
    api, binary, att, rms = dash_run.modules()
    model = context.staged_model(api, a.root)
    api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    draft = api.load_mtp(
        a.root, binary=binary, projection_bits=tuple(cfg["bits"]), **cfg["draft"]
    )
    with (
        att.rust_window(),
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
        ev.check(runner.head is None, "Expected a full head")
        study.equal(
            ev.fingerprint(r.runner_stamp(runner, tok)),
            d["target"],
            "Changed BF16 trace",
        )
        experiment(api, runner, tok, prompts, d, prior)
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(
        check.report(ev.read(pending), a.prior, a.records, True)["counts"], flush=True
    )
    pending.rename(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "fixtures", "prior", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    run(p.parse_args())
