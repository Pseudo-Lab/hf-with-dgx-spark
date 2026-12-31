"""Time Qwen4 narrow BF16 graphs after independent output and cache checks."""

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
import narrow_dense_check as check
import record as r
import retrieval_check
import search_check
import study
import vector_draft_run as vectors


def capture(api, runner, name):
    mod = import_module(api.__name__ + ".target")
    qkv = import_module(api.__name__ + ".qkv")
    blocks = dict(runner.blocks)
    log = {}
    device = torch.device("cuda", torch.cuda.current_device())
    with qkv.narrow(device, name == "narrow"):
        for width in check.WIDTHS:
            with api.front.observe(graph_only=True) as trace:
                block = mod.Block(runner, width, runner.predictor.taps)
            calls = dict(
                Counter(k for k in trace if k.partition(":")[0] in check.LAYERS)
            )
            print(
                "capture",
                name,
                width,
                calls,
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
            study.equal(
                calls, check.calls(name, width), "Different BF16 projection graph"
            )
            runner._preflight(block)
            blocks[width] = block
            log[str(width)] = calls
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
                study.equal(proof, d["proof"][k], "Native BF16 changed")
                hits = base.history(runner, check.CONTROL, proof["tokens"])
                events[k] = hits | {"proof": ev.fingerprint(proof)}
                study.equal(events[k], expected[k], "Verification history changed")
                print("exact", name, k, proof["tokens"], hits["widths"], flush=True)
        d["checks"][name] = {"capture": calls, "events": events}
    for name, k in check.timing_order():
        with vectors.select(runner, graphs[name]):
            gold = d["proof"][k]
            row = base.timed(runner, prompts[k], gold, k)
            row.update(base.history(runner, check.CONTROL, gold["tokens"]))
            dense.log(d, row, name, k)


@torch.inference_mode()
def run(a):
    r.setup()
    raw = check.dense.bench.tokens(a.fixtures)
    fixtures = check.dense.bench.manifest(raw)
    ref, prior = check.linked.previous(a.prior, a.records, True)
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
        proof={k: ref["proof"][k] for k in check.CASES},
        runs=[],
        checks={},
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
