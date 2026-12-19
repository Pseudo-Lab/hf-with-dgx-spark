"""Check INT8 attention across causal verification tiles, including rollbacks."""

import argparse
from collections import Counter
from importlib import import_module
from pathlib import Path

import torch
from transformers import AutoTokenizer

import basalt_speed_run as common
import dash_run
import evidence as ev
import linked_int8_check as check
import record as r
import retrieval_check
import search_check
import study
import vector_draft_run as vectors

base = check.baseline


def capture(api, runner, mode):
    if mode not in (
        *check.METHODS[2:],
        *check.LAYOUTS,
        "carry32",
        *check.QSA,
        "head128",
    ):
        return runner.blocks, {}
    mod = import_module(api.__name__ + ".target")
    blocks = dict(runner.blocks)
    trace = {}
    mixed = mode in (*check.VOCAB, "carry32")
    with (
        api.front.linked_attention("quad" if mode in (*check.QSA, "head128") else mode)
        if mode in (*check.LAYOUTS[1:], *check.QSA, "head128")
        else api.front.paired_panel(mixed, mixed=mixed),
        api.front.linked_vocab32(
            mode in (*check.LAYOUTS, "carry32", *check.QSA, "head128")
        ),
        api.front.linked_vocab128(mode == "head128"),
        api.front.linked_state(mode in ("carry32", *check.QSA, "head128")),
    ):
        for width in check.WIDTHS:
            with api.front.observe(graph_only=True) as calls:
                b = mod.Block(
                    runner,
                    width,
                    runner.predictor.taps,
                    attn_tile=32,
                    expert_tile=32,
                    rust_mixer=True,
                )
            trace[str(width)] = dict(
                Counter(
                    hit
                    for hit in calls
                    if "panel_i8_" in hit or hit.startswith("vocab") or hit == "carry16"
                )
            )
            if mode in check.HEAD:
                trace[str(width)]["paired_qsa"] = mod.pair_linked(
                    b, runner.predictor.taps
                )
            study.equal(
                trace[str(width)],
                check.calls(mode)[str(width)],
                "Unexpected causal INT8 projection count",
            )
            # Check all prefix lengths independently of the real prompts.
            runner._preflight(b)
            blocks[width] = b
            print(
                "capture",
                mode,
                width,
                trace[str(width)],
                torch.cuda.max_memory_allocated(),
                flush=True,
            )
    return blocks, trace


def experiment(
    api,
    att,
    runner,
    tensors,
    tok,
    d,
    anchor,
    prior,
    *,
    vocab=False,
    layouts=False,
    carry=False,
    qsa=False,
    head=False,
):
    methods = check.method_set(vocab, layouts, carry, qsa, head)
    plan = runner.w3_prefill_plan()
    graphs = {}
    gold = d["proof"]
    for mode in methods:
        graphs[mode], trace = capture(api, runner, mode)
        records = {}
        with vectors.select(runner, graphs[mode]):
            for k, x in tensors.items():
                with common.session(api, att, runner, plan, check.REPLAY[mode]):
                    p = common.verify_generation(
                        runner,
                        x,
                        check.limit(k),
                        structure=tok if k == "struct" else None,
                    )
                check.check_work(k, p, anchor)
                study.equal(
                    p, gold.setdefault(k, p), "Changed target " + mode + " " + k
                )
                events = common.history(runner, check.REPLAY[mode], p["tokens"])
                records[k] = {"events": events, "proof": ev.fingerprint(p)}
                if mode in check.HEAD:
                    records[k]["route"] = {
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
                else:
                    ev.check(not runner.paired_steps, "Unexpected pair selection")
                print(
                    "proof",
                    mode,
                    k,
                    p["tokens"],
                    events["periodic"],
                    events["widths"],
                    flush=True,
                )
        d["methods"][mode] = {"capture": trace, "events": records}
    check.replay(
        d["methods"],
        gold,
        prior,
        vocab=vocab,
        layouts=layouts,
        carry=carry,
        qsa=qsa,
        head=head,
    )
    for j, mode in enumerate(check.config(vocab, layouts, carry, qsa, head)["order"]):
        trials = []
        with vectors.select(runner, graphs[mode]):
            for k in check.CASES if j < len(methods) else check.CASES[::-1]:
                p = gold[k]
                with common.session(api, att, runner, plan, check.REPLAY[mode]):
                    row = common.time_generation(runner, tensors[k], p, check.limit(k))
                events = common.history(runner, check.REPLAY[mode], p["tokens"])
                study.equal(
                    events,
                    d["methods"][mode]["events"][k]["events"],
                    "Changed proposal history",
                )
                row.update(case=k, events=events)
                if qsa or head:
                    row["paired"] = list(runner.paired_steps)
                print(
                    "time",
                    j,
                    mode,
                    k,
                    round(check.timing(row, p["tokens"])["wall_tps"], 2),
                    flush=True,
                )
                trials.append(row)
        d["trials"].append({"mode": mode, "runs": trials})


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(parents=True, exist_ok=True)
    dst = a.folder / "pair.json"
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Pick a fresh folder")
    anchor, prior = check.control(a.inputs, True)
    _, source, _ = base.quality.target(a.inputs, base.PROFILE, True)
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    local = check.local.render(tok)
    study.equal(check.local.ledger(local), check.INPUTS, "Changed prompt IDs")
    items = {"struct": base.bench.tokens(a.fixtures)["struct"]} | local
    path = a.private / (base.PROFILE + ".safetensors")
    ev.check(study.file_hash(path) == source, "Wrong W3 cache")
    cfg = base.policy()
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        config=check.config(a.vocab, a.layouts, a.carry, a.qsa, a.head),
        source=source,
        anchor=prior["verified"],
        proof={},
        methods={},
        trials=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    if a.vocab:
        previous = check.previous(a.inputs, True)
        d["vocab_control"] = previous["verified"]
        d["proof"] = dict(previous["proof"])
    if a.head:
        previous = check.previous_qsa(a.inputs, True)
        d["head_control"] = previous["verified"]
        d["proof"] = dict(previous["proof"])
    if a.qsa:
        previous = check.previous_carry(a.inputs, True)
        d["qsa_control"] = previous["verified"]
        d["proof"] = dict(previous["proof"])
    if a.layouts or a.carry:
        previous = check.previous_vocab(a.inputs, True)
        d["carry_control" if a.carry else "layout_control"] = previous["verified"]
        d["proof"] = dict(previous["proof"])
    if a.carry:
        d["quad_control"] = check.previous_layouts(a.inputs, True)["verified"]
    torch.cuda.reset_peak_memory_stats()
    api, binary, att, rms = dash_run.modules()
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=True)
    draft = api.load_mtp(
        a.root, binary=binary, projection_bits=tuple(cfg["bits"]), **cfg["draft"]
    )
    tensors = {
        k: torch.tensor([v], device="cuda", dtype=torch.long) for k, v in items.items()
    }
    with (
        att.rust_window(),
        api.fused_residual(),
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
        api.fused_residual(False),
    ):
        ev.check(runner.head is None, "Unscreened target required")
        experiment(
            api,
            att,
            runner,
            tensors,
            tok,
            d,
            anchor,
            prior,
            vocab=a.vocab,
            layouts=a.layouts,
            carry=a.carry,
            qsa=a.qsa,
            head=a.head,
        )
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(
        check.report(
            ev.read(pending),
            a.inputs,
            True,
            vocab=a.vocab,
            layouts=a.layouts,
            carry=a.carry,
            qsa=a.qsa,
            head=a.head,
        )["totals"],
        flush=True,
    )
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "fixtures", "folder"):
        p.add_argument(name, type=Path)
    check.arguments(p)
    run(p.parse_args())
