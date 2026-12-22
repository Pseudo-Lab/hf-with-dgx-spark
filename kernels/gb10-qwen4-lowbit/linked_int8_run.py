"""Check INT8 attention across causal verification tiles, including rollbacks."""

import argparse
from collections import Counter
from contextlib import contextmanager, nullcontext
from importlib import import_module
from pathlib import Path

import basalt_speed_run as common
import dash_run
import evidence as ev
import linked_int8_check as check
import record as r
import retrieval_check
import search_check
import study
import torch
import vector_draft_run as vectors
from transformers import AutoTokenizer

base = check.baseline


@contextmanager
def pointer_projection(runner, mode, module):
    """In one benchmark arm, bind only the previous W4 head during capture.

    No mutation of the device function cache. The module stays resident
    until every comparison and the runner's context have completed.
    """
    if mode != "pointer":
        yield
        return
    from cuda.bindings import driver as cu
    from indexed_head_run import unpack

    fn = unpack(cu.cuModuleGetFunction(module, b"vocab4_d128"))
    binding = runner.front
    uses = []

    def launch(handle, *args, **kwargs):
        if handle is fn:
            uses.append(torch.cuda.is_current_stream_capturing())
        return binding[2](handle, *args, **kwargs)

    runner.front = (binding[0], binding[1] | {"vocab4_d128": fn}, launch)
    try:
        yield
        ev.check(
            uses == [False, False, True] * 2,
            "Expected two pointer-head graphs with two warmups each",
        )
    finally:
        runner.front = binding


@contextmanager
def previous_module(phase):
    if phase != "indexed":
        yield None
        return
    from cuda.bindings import driver as cu
    from indexed_head_check import previous
    from indexed_head_run import unpack

    old = unpack(cu.cuModuleLoadData(previous() + b"\0"))
    try:
        yield old
        torch.cuda.synchronize()
    finally:
        ev.check(
            cu.cuModuleUnload(old)[0] == cu.CUresult.CUDA_SUCCESS,
            "Module cleanup failed",
        )


def capture(api, runner, mode):
    if mode not in check.REPLAY or mode in check.METHODS[:2]:
        return runner.blocks, {}
    mod = import_module(api.__name__ + ".target")
    blocks = dict(runner.blocks)
    trace = {}
    mixed = mode in (*check.VOCAB, "carry32")
    layout = "column" if mode in (*check.ROWS, "pointer", "column32") else mode
    rows = mode in check.ROWS[1:]
    compact = mode in ("bands", "compact_fused")
    experts = layout in (*check.EXPERTS[1:], "reuse")
    with (
        api.front.linked_attention("quad" if mode in check.QUAD else mode)
        if mode in (*check.LAYOUTS[1:], *check.QUAD)
        else api.front.paired_panel(mixed, mixed=mixed),
        api.front.linked_vocab32(mode in (*check.LAYOUTS, "carry32", *check.QUAD)),
        api.front.linked_vocab128(
            mode in (*check.EXPERTS, *check.SHARED, "pointer") or rows
        ),
        api.front.linked_shared(mode in check.SHARED[1:] or rows),
        api.front.linked_rows("rope" if mode == "rope" else "fused")
        if rows
        else nullcontext(),
        api.front.linked_state(mode in ("carry32", *check.QUAD)),
        api.front.linked_experts(layout if experts else None),
    ):
        if compact:
            # The single-request CLI enables compact QSA on small blocks too.
            with runner.attention.compact_suffix():
                for n in sorted(k for k in blocks if k < 32):
                    sub = mod.Block(runner, n, runner.predictor.taps)
                    runner._preflight(sub)
                    blocks[n] = sub
        for width in check.WIDTHS:
            with (
                api.front.observe(graph_only=True) as calls,
                runner.attention.compact_suffix() if compact else nullcontext() as seen,
            ):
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
                    if "panel_i8_" in hit
                    or hit.startswith("vocab")
                    or hit
                    in (
                        "carry16",
                        "linked_gate",
                        "linked_down",
                        "linked_norm",
                        "linked_positions",
                    )
                    or (
                        experts
                        and (
                            hit in ("compact_tiles", "gather_tile_vectors")
                            or hit.startswith("w3")
                            and "_tiles_" in hit
                        )
                    )
                )
            )
            if compact:
                expected = width // 16 * 10
                study.equal(
                    seen,
                    [(runner.capacity, 16)] * (3 * expected),
                    "Incomplete QSA replay",
                )
                trace[str(width)]["compact_qsa"] = expected
            if mode in check.PAIRED:
                trace[str(width)]["paired_qsa"] = mod.pair_linked(
                    b, runner.predictor.taps
                )
            if width == 128 and mode == "bands":
                sizes = mod.partition_linked(b, runner.predictor.taps)
                trace[str(width)].update({f"band{w}": n for w, n in sizes.items()})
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
    phase="int8",
    module=None,
):
    methods = check.method_set(phase)
    plan = runner.w3_prefill_plan()
    graphs = {}
    gold = d["proof"]
    for mode in methods:
        with pointer_projection(runner, mode, module):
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
                if mode in check.PAIRED:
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
                        **(
                            {"groups": [list(v) for v in runner.qsa_groups]}
                            if mode == "bands"
                            else {}
                        ),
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
        phase=phase,
    )
    for j, mode in enumerate(check.config(phase)["order"]):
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
                if phase in ("head", "qsa", "experts", "shared", "indexed", "rows"):
                    row["paired"] = list(runner.paired_steps)
                if mode == "bands":
                    row["groups"] = [list(v) for v in runner.qsa_groups]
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
    d = r.named_environment(
        {n: retrieval_check.source(n) for n in sorted(check.sources(a.phase))}
    )
    d.update(
        config=check.config(a.phase),
        source=source,
        anchor=prior["verified"],
        proof={},
        methods={},
        trials=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    if a.phase == "vocab":
        previous = check.previous(a.inputs, True)
        d["vocab_control"] = previous["verified"]
        d["proof"] = dict(previous["proof"])
    if a.phase == "rows":
        previous = check.previous_indexed(a.inputs, True)
        d["indexed_control"] = previous["verified"]
        d["proof"] = dict(previous["proof"])
    if a.phase == "indexed":
        import indexed_head_check as head

        previous = check.previous_experts(a.inputs, True)
        ev.check(d["sources"][head.PTX] == head.NEW_HASH, "Use the indexed PTX")
        d["previous_ptx"] = head.OLD_HASH
        d["pointer_control"] = previous["verified"]
        d["proof"] = dict(previous["proof"])
    if a.phase == "shared":
        previous = check.previous_experts(a.inputs, True)
        d["shared_control"] = previous["verified"]
        d["proof"] = dict(previous["proof"])
    if a.phase == "experts":
        previous = check.previous_head(a.inputs, True)
        d["experts_control"] = previous["verified"]
        d["proof"] = dict(previous["proof"])
    if a.phase == "head":
        previous = check.previous_qsa(a.inputs, True)
        d["head_control"] = previous["verified"]
        d["proof"] = dict(previous["proof"])
    if a.phase == "qsa":
        previous = check.previous_carry(a.inputs, True)
        d["qsa_control"] = previous["verified"]
        d["proof"] = dict(previous["proof"])
    if a.phase in ("layouts", "carry"):
        previous = check.previous_vocab(a.inputs, True)
        d["carry_control" if a.phase == "carry" else "layout_control"] = previous[
            "verified"
        ]
        d["proof"] = dict(previous["proof"])
    if a.phase == "carry":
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
        previous_module(a.phase) as module,
        api.front.reuse_preflight() if a.phase == "rows" else nullcontext(),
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
            phase=a.phase,
            module=module,
        )
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(
        check.report(
            ev.read(pending),
            a.inputs,
            True,
            phase=a.phase,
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
