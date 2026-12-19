"""Pair PLE or DeltaNet A/B implementations across all single-request verifier widths."""

import argparse
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accuracy
import dash_inputs as spec
import dash_run as dash
import evidence as ev
import ple_check as check
import ranked_panel_run as replay
import record as r
import retrieval_check
import search_check
import study


def setup(root, packages, data, *, delta=False):
    api, binary, att, rms = packages
    model = api.load_lossless(root, dense="extended")
    api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    draft = api.load_mtp(
        root,
        depth=7,
        adaptive=True,
        binary=binary,
        projection_bits=(8, 4),
        wide_suffix=True,
        double_suffix=True,
        quad_suffix=True,
        expert_tile=32,
        rust_screen=True,
        octet_suffix=True,
        attn_tile=32,
        rust_mixer=True,
    )
    data["draft_bytes"] = draft.nbytes
    active = api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        accelerated=True,
        draft=draft,
        screen_head=True,
        screen_bits=4,
        rust_gate_kv=True,
        retain_prefill=True,
        capacity=2048,
        rust_ple=True,
        rust_delta=delta,
    )
    return model, active


def capture(api, runner, initial, tables=None):
    # Keep the same model, private buffers and head graphs. Change only
    # the selected pass while rebuilding each graph with the same geometry.
    fast = {1: (runner.graph, runner.logits), **runner.blocks}
    ref = {}
    if tables is None:
        runner.rust_ple = runner._captured_ple = False
    else:
        runner.delta = runner._captured_delta = None
    with api.front.observe(graph_only=tables is not None) as calls:
        ref[1] = replay.single(runner, api)
        for n, current in runner.blocks.items():
            block = type(current)(
                runner,
                n,
                runner.predictor.taps,
                expert_tile=current.expert_tile,
                attn_tile=current.attn_tile,
                rust_mixer=current.rust_mixer,
            )
            if n <= 8:
                runner.head.graphs.pop(n)
            runner._preflight(block)
            ref[n] = block
    ev.check(sorted(ref) == sorted(fast) == list(check.WIDTHS), "Missing widths")
    if tables is not None:
        import delta_check

        traces = {
            arm: [
                name for name in trace if name == "delta_ab" or name.startswith("ple_")
            ]
            for arm, trace in zip(delta_check.ARMS, (calls, initial), strict=True)
        }
        for arm, trace in traces.items():
            delta_check.histories(trace, arm)
        return dict(zip(delta_check.ARMS, (ref, fast), strict=True)), traces
    names = {}
    for mode, trace in (("serial", calls), ("ple", initial)):
        names[mode] = [v for v in trace if v.startswith("ple_")]
        check.histories(names[mode], mode)
    return {"serial": ref, "ple": fast}, names


def select(runner, modes, arm, tables=None):
    replay.activate(runner, modes, arm)
    if tables is None:
        runner.rust_ple = runner._captured_ple = arm == "ple"
    else:
        runner.delta = runner._captured_delta = tables if arm == "rust" else None


def block_probe(api, runner, inputs, confirmed):
    """Time isolated PLE with checkpoint weights and a fixed synthetic feature matrix."""
    import importlib

    lexical = importlib.import_module(api.__name__ + ".lexical")
    text = inputs.input_ids
    prefix = runner._prefill(text).cache
    runner._load(prefix, text.size(1))
    windows = [runner.private.get_conv_state(1, j) for j in (1, 2)]
    start = [x.clone() for x in windows]
    layer = runner.text.layers[1].ple
    gen = torch.Generator(device=runner.device).manual_seed(1177)
    features = torch.randn(
        (16, 1, 8192), device=runner.device, dtype=torch.bfloat16, generator=gen
    )
    tokens = text.new_tensor(confirmed[:16]).view(-1, 1)
    results = {}
    # Every replay is one invocation. The snapshots and result are
    # retained. Restore both inputs before each measured replay.
    side = torch.cuda.Stream(device=runner.device)
    side.wait_stream(runner.stream)

    def reset():
        for a, b in zip(windows, start, strict=True):
            a.copy_(b)

    for n in check.WIDTHS[:9]:
        pair = {}
        memo = {}

        def one(n=n):
            undo = [[] for _ in range(n - 1)]
            y = lexical.forward(runner, layer, features[:n], tokens[:n], undo)
            return [y, *windows, *(p for u in undo for _, p in u)]

        for arm in check.ARMS:
            runner.rust_ple = arm == "ple"
            graph = torch.cuda.CUDAGraph()
            side.wait_stream(runner.stream)
            with torch.cuda.stream(side):
                for _ in range(2):
                    reset()
                    one()
            runner.stream.wait_stream(side)
            with torch.cuda.graph(graph, stream=side):
                outputs = one()
            reset()
            graph.replay()
            pair[arm] = graph, outputs
            memo[arm] = replay.parts_hash(outputs)
        study.equal(memo["serial"], memo["ple"], "PLE rollback histories")
        clocks = []
        for i in range(20):
            for arm in check.ARMS[:: 1 if i % 2 == 0 else -1]:
                a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                reset()
                a.record()
                pair[arm][0].replay()
                b.record()
                clocks.append((arm, a, b))
        runner.stream.synchronize()
        # Check every graph again after changing both IDs and activations.
        tokens[n - 1] = 248044
        features[n - 1].neg_()
        changed = {}
        for arm, (graph, outputs) in pair.items():
            reset()
            graph.replay()
            changed[arm] = replay.parts_hash(outputs)
        study.equal(changed["serial"], changed["ple"], "Changed PLE rollback histories")
        tokens[n - 1] = confirmed[n - 1]
        features[n - 1].neg_()
        results[str(n)] = {
            "hashes": memo,
            "mutated": changed,
            "times_us": [[arm, a.elapsed_time(b) * 1000] for arm, a, b in clocks],
        }
        check.probe(n, results[str(n)])
    reset()
    runner.rust_ple = runner._captured_ple
    return results


def run(a):
    r.setup()
    if a.delta:
        import delta_check as study_check
        from delta_probe import measure
    else:
        study_check = check
    baseline = "ple" if a.delta else "mixer"
    base, old = study_check.prior(a.out, a.records, True)
    dest = a.out / ("delta.json" if a.delta else "ple.json")
    ev.check(not dest.exists(), "Expected a new paired experiment")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    ev.check(
        tok.encode("0123456789", add_special_tokens=False) == list(range(15, 25)),
        "Unexpected decimal IDs",
    )
    data = r.environment(
        [retrieval_check.source(n) for n in sorted(study_check.SOURCES)]
    )
    data.update(
        reference=old["verified"],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        prompts={},
        traces=ev.fingerprint(base["traces"]),
        widths=list(study_check.WIDTHS),
        proof={},
        probe64={},
        runs=[],
    )
    cases = {}
    for task, text in spec.prompts(a.prompts).items():
        inputs = r.q.encode(tok, text)
        cases[task] = inputs
        data["prompts"][task] = {
            "sha256": spec.digest(text),
            "ids": accuracy.digest(inputs.input_ids[0].tolist()),
            "length": inputs.input_ids.size(1),
        }
    study.equal(data["prompts"], old["prompts"], "prompt IDs")
    packages = dash.modules()
    api = packages[0]
    model, active = setup(a.root, packages, data, delta=a.delta)
    print("prepared", data["draft_bytes"], flush=True)
    with torch.inference_mode(), ExitStack() as stack:
        with api.front.observe(graph_only=a.delta) as initial:
            runner = stack.enter_context(active)
        print("active", initial.count("ple_grams"), flush=True)
        tables = runner.delta
        if a.delta:
            data["delta_bytes"] = runner.delta_bytes
            ev.check(tables is not None and tables.ready(), "Missing packed A/B")
        modes, data["captures"] = capture(api, runner, initial, tables)
        for arm in study_check.ARMS:
            select(runner, modes, arm, tables)
            study.equal(r.runner_stamp(runner, tok), base["traces"], "Qwen4 traces")
            result = {}
            confirmed = []
            for task, inputs in cases.items():
                result[task] = dash.proof(
                    model,
                    runner,
                    inputs,
                    spec.LIMITS[task],
                    False,
                    confirmed=confirmed if task == "code" else None,
                )
                study.equal(result[task], old["proof"][baseline][task], task + " proof")
                print("proof", arm, task, result[task]["tokens"], flush=True)
            data["proof"][arm] = result
            data["probe64"][arm] = dash.probe64(
                model, runner, cases["code"], result["code"]
            )
            study.equal(
                data["probe64"][arm], old["probe64"][baseline], "64-position probe"
            )
        data["probe"] = (
            measure(api, runner)
            if a.delta
            else block_probe(api, runner, cases["code"], confirmed)
        )
        for i, arm in enumerate(study_check.ORDER):
            select(runner, modes, arm, tables)
            row = {"method": arm, "rust_ple": runner.rust_ple, "samples": {}}
            if a.delta:
                row["rust_delta"] = runner.delta is not None
            for task, inputs in cases.items():
                runner.generate(inputs.input_ids, 32, streamer=None)
                sample = dash.timed(
                    runner, inputs, spec.LIMITS[task], "mixer", data["proof"][arm][task]
                )
                row["samples"][task] = sample
                print(i, arm, task, round(study_check.dash.rate(sample), 3), flush=True)
            blocks = [runner.blocks[w] for w in (16, 32, 64, 128)]
            row.update(
                expert_tiles=[b.expert_tile for b in blocks],
                attn_tiles=[b.attn_tile for b in blocks],
                rust_mixer=[b.rust_mixer for b in blocks],
            )
            data["runs"].append(row)
    data["verified"] = ev.fingerprint(data)
    study_check.audit(data, base, old, True)
    r.save(dest, data)
    print("verified", data["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "records", "prompts", "out"):
        p.add_argument(name, type=Path)
    p.add_argument(
        "--delta",
        action="store_true",
        help="Compare A/B projections with Rust PLE kept on in both arms",
    )
    run(p.parse_args())
