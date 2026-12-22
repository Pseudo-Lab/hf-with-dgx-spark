"""Run the same Qwen4 requests in two batches of 64 or one of 128."""

import argparse
import importlib
from pathlib import Path
from unittest.mock import patch

import torch

import accelerated
import accuracy
import batch128_check as check
import batch_check as batch
import batch_run as client
import boundary
import evidence as ev
import many_check as many
import many_run as trial
import record as r
import study
import summarize


def reference(a, tok, work, data, base):
    # Reuse the 64 existing traces. Compute the 64 disjoint ones in
    # separate serial Transformers calls with identical EOS suppression.
    model = r.b.load_model(a.root)
    study.equal(r.native_stamp(model, tok), base["traces"], "serial controls")
    data.update(selection=check.extra(), fixed=[])
    with torch.inference_mode():
        for j, x in enumerate(work):
            case = boundary.native(model, x, batch.COUNT)
            case["ids_sha256"] = accuracy.digest(x.input_ids[0].tolist())
            data["fixed"].append(case)
            print("reference", j + 1, case["prompt"], flush=True)


def prepare_chains(api, runner, width, step):
    from unittest.mock import patch

    batch_type = importlib.import_module(api.__name__ + ".batch").Batch
    prefill, single = runner._prefill, runner._step
    lengths = []
    positions = []

    def record_inputs(ids):
        lengths.append(ids.size(1))
        return prefill(ids)

    def record_steps(token):
        positions.append(runner.length)
        return single(token)

    separate = step in (0, 3)
    with (
        patch.object(runner, "_prefill", record_inputs),
        patch.object(runner, "_step", record_steps),
    ):
        group = batch_type(runner, width, expert_tile=32, _separate=separate)
    return group, {
        "setup": "separate" if separate else "chains",
        "lengths": lengths,
        "positions": positions,
    }


def measure(
    api,
    runner,
    data,
    work,
    fixed,
    *,
    tiles=0,
    chains=False,
    screen=False,
    attn=False,
    mixer=False,
):
    front = importlib.import_module(api.__name__ + ".front")
    policy = importlib.import_module(api.__name__ + ".prefill_group")
    for i, width in enumerate(check.ORDER):
        width = tiles or width
        tile = check.TILES[i] if tiles else 8
        accelerated.release()
        torch.cuda.reset_peak_memory_stats()
        start = r.clock()
        print("prepare", i, width, flush=True)
        setup = {}
        with front.observe() as captured:
            if chains:
                group, setup = prepare_chains(api, runner, width, i)
            elif screen or attn:
                group = runner.batch(
                    width,
                    expert_tile=32,
                    rust_screen=attn or check.TILES[i] == 32,
                    attn_tile=32 if mixer else check.ATTN[i] if attn else 16,
                    rust_mixer=mixer and check.MIXER[i],
                )
                setup = {
                    "panel": max(
                        group.head_sizes if group.rust_screen else group.part_sizes
                    )
                }
            else:
                group = runner.batch(width, expert_tile=tile)
        group.set_prefill_group(8)
        prep = (r.clock() - start) / 1e9
        schedule = check.groups(i, tiles=tiles)
        traces = []
        spans = []
        print("proof", i, width, prep, flush=True)
        with front.observe() as hits:
            for part in schedule:
                traces.extend(trial.proof(group, part, work, fixed))
                cuts = policy.spans(
                    [work[j].input_ids.size(1) for j in part], group.prefill_group
                )
                spans.append([b - a for a, b in cuts])
        wide_before = runner.head.wide_projected
        before = runner.head.projected
        timed = [client.timed(group, part, work, fixed) for part in schedule]
        row = {
            **setup,
            "step": i,
            "width": group.width,
            "combined": group.combine_experts,
            "prefill": group.prefill_group,
            "groups": spans,
            "plans": hits.count("prompt_plan"),
            "routed": hits.count("routed"),
            "setup_s": prep,
            "full": ev.fingerprint(traces),
            "screened": runner.head.projected - before,
            "timed": timed,
            "peak_bytes": torch.cuda.max_memory_allocated(),
            "reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        if mixer:
            row["rust_mixer"] = group.rust_mixer
            row["mixer_calls"] = [
                name for name in captured if name.startswith("mixer_")
            ]
        if attn:
            row["attn_tile"] = group.attn_tile
            row["panels"] = [name for name in captured if name.startswith("panel_")]
        if screen or attn:
            row["wide_projected"] = runner.head.wide_projected - wide_before
        if tiles:
            row["tile"] = group.expert_tile
            row["projections"] = [
                name.removeprefix("capture_")
                for name in captured
                if name.startswith("capture_")
            ]
        check.check_row(
            row,
            fixed,
            i,
            data["storage"]["total"],
            tiles=tiles,
            chains=chains,
            screen=screen,
            attn=attn,
            mixer=mixer,
        )
        data["runs"].append(row)
        print("timed", i, width, check.rates([row], width), flush=True)
        del group


def reroute(front, runner, up, down, x, hidden, ids, tile):
    # Gather once. Replay the gate/up and down projections using the
    # exact input of each, including the already-rounded SiLU product.
    mapped = front._gather(runner.front, ids, tile=tile)
    return (
        mapped,
        up.project(x, ids, mapped=mapped),
        down.project(hidden, ids, mapped=mapped),
    )


def independent(op, x, ids):
    table = op.restore()
    values = []
    for j, labels in enumerate(ids):
        inputs = (
            x[j : j + 1].expand(8, -1) if op.suffix == "up" else x[8 * j : 8 * j + 8]
        )
        values.append(torch.bmm(table[labels], inputs.unsqueeze(-1)).squeeze(-1))
    return torch.cat(values)


def layer_probe(front, runner, layer, saved):
    up, down = layer.mlp.experts.up, layer.mlp.experts.down
    x, ids = saved[up]
    hidden, again = saved[down]
    ev.check(
        torch.equal(ids, again)
        and tuple(ids.shape) == (128, 8)
        and bool(((ids >= 0) & (ids < 256)).all())
        and bool((ids.sort(dim=1).values.diff(dim=1) > 0).all()),
        "Bad layer routes",
    )
    reference = independent(up, x, ids), independent(down, hidden, ids)
    hist = torch.bincount(ids.flatten(), minlength=256).tolist()
    graphs = {}
    outputs = {}
    jobs = {}

    def equal_pair(result):
        for value, want in zip(result[1:], reference, strict=True):
            ev.check(
                torch.equal(value.view(torch.int16), want.view(torch.int16)),
                "Expert fragment changed a BF16 value",
            )

    for tile in (8, 32):
        args = (front, runner, up, down, x, hidden, ids, tile)
        equal_pair(reroute(*args))
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            outputs[tile] = reroute(*args)
        for value in outputs[tile][1:]:
            value.view(torch.int16).fill_(0x7FFF)
        graph.replay()
        equal_pair(outputs[tile])
        jobs[str(tile)] = int((outputs[tile][0][:, 0] >= 0).sum().item())
        graphs[tile] = graph
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = []
    for tile in check.REPLAY_ORDER:
        graph = graphs[tile]
        graph.replay()
        begin.record()
        for _ in range(check.REPEATS):
            graph.replay()
        end.record()
        end.synchronize()
        times.append([tile, begin.elapsed_time(end) * 1000 / check.REPEATS])
    for value in outputs.values():
        equal_pair(value)
    return {
        "histogram": hist,
        "jobs": jobs,
        "inputs": [accuracy.checksum(t) for t in (x, ids, hidden)],
        "outputs": [accuracy.checksum(t) for t in reference],
        "us": times,
    }


def probe(api, runner, data, work, fixed):
    # A fifth, instrumented graph never used for the four timing passes.
    print("collect last decode step", flush=True)
    accelerated.release()
    cls = importlib.import_module(api.__name__ + ".exponent").Exponents
    front = importlib.import_module(api.__name__ + ".front")
    saved = {}
    project = cls.project

    def record(w, x, ids, *, mapped=None):
        if torch.cuda.is_current_stream_capturing() and ids.numel() == 1024:
            ev.check(w not in saved, "Repeated projection in one graph")
            saved[w] = x.clone(), ids.reshape(128, 8).clone()
        return project(w, x, ids, mapped=mapped)

    with patch.object(cls, "project", record):
        group = runner.batch(128)
        group.set_prefill_group(8)
    ev.check(len(saved) == 80, "Expected two projections per layer")
    traces = trial.proof(group, list(range(128)), work, fixed)
    # The graph-owned records now hold the last verified decode step.
    del group
    accelerated.release()
    rows = []
    for i, layer in enumerate(runner.text.layers):
        rows.append(layer_probe(front, runner, layer, saved))
        print("layer", i, rows[-1]["jobs"], flush=True)
    data["probe"] = {"proof": ev.fingerprint(traces), "layers": rows}


def run(a):
    dest = a.out / (a.mode + ".json")
    ev.check(not dest.exists(), "Refusing to replace measurements")
    r.setup()
    base, target, answers = many.controls(a.records, a.holdout, True)
    old = ev.read(a.many / "reference.json")
    many.audit_reference(old, base, answers, True)
    collect = a.mode == "reference"
    chains = a.mode == "chains"
    screen = a.mode == "screen"
    mixer = a.mode == "mixer"
    attn = mixer or a.mode == "attention"
    tiles = {
        "tiles64": 64,
        "tiles128": 128,
        "chains": 128,
        "screen": 128,
        "attention": 128,
        "mixer": 128,
    }.get(a.mode, 0)
    prior = base if collect else target
    data = r.environment(
        [summarize.SOURCES.get(k, ev.HERE) / k for k in sorted(check.SOURCES)]
    )
    data.update(
        profile=prior["profile"],
        traces_sha256=ev.fingerprint(prior["traces"]),
        answers_sha256=answers["verified"],
        build={
            p.name: study.experiment.check_build(p)
            for p in (ev.HERE, summarize.ATTN, summarize.RMS)
        },
    )
    ids = check.extra() if collect else check.selected()
    tok, work = trial.inputs(a.root, answers, ids)
    ev.check(all(x.input_ids.size(1) >= 13 for x in work), "Unexpected short prompt")
    if collect:
        reference(a, tok, work, data, base)
    else:
        new = ev.read(a.out / "reference.json")
        check.reference(old, new, base, answers, True)
        data["references"] = [old["verified"], new["verified"]]
        fixed = old["fixed"] + new["fixed"]

        def capture(api, runner):
            measure(
                api,
                runner,
                data,
                work,
                fixed,
                tiles=tiles,
                chains=chains,
                screen=screen,
                attn=attn,
                mixer=mixer,
            )
            if tiles == 128 and not chains and not screen and not attn:
                probe(api, runner, data, work, fixed)

        trial.measured(a, tok, data, target, capture)
    data["verified"] = ev.fingerprint(data)
    if collect:
        check.reference(old, data, base, answers, True)
    else:
        check.report(
            data,
            old,
            new,
            base,
            target,
            answers,
            git=True,
            tiles=tiles,
            chains=chains,
            screen=screen,
            attn=attn,
            mixer=mixer,
        )
    r.save(dest, data)
    print("verified", data["verified"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "mode",
        choices=(
            "reference",
            "fixed",
            "tiles64",
            "tiles128",
            "chains",
            "screen",
            "attention",
            "mixer",
        ),
    )
    for name in ("root", "records", "private", "holdout", "many", "out"):
        cli.add_argument(name, type=Path)
    run(cli.parse_args())
