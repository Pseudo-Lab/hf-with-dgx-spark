"""Compare paired-channel and prior signed INT8 projections on one frozen decoder."""

import argparse
import importlib
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import AutoTokenizer

import compact_mtp_run as proposal
import dash_run as dash
import dual_attention_check as check
import evidence as ev
import ranked_panel_run as replay
import record as r
import retrieval_check
import search_check
import short_mixer_run as bench
import signed_probe
import study
import trace_check


def matrices(text, kind):
    for layer in text.layers:
        linear = layer.layer_type == "linear_attention"
        mod = layer.linear_attn if linear else layer.self_attn
        if kind == "qkv" and linear:
            yield mod.in_proj_qkv.packed, mod.in_proj_z.packed
        if kind == "query" and not linear:
            yield (mod.q_proj.packed,)
        if kind == "out":
            yield ((mod.out_proj if linear else mod.o_proj).packed,)


def replay_layer(api, runner, kind):
    """Time the entire set of layers. Keep weight layout preparation outside."""
    dual = importlib.import_module(api.__name__ + ".dual")
    signed = dual.signed
    k, m, layers, _ = check.SHAPES[kind]
    gen = torch.Generator(device=runner.device).manual_seed(check.SEED + k)
    inputs = []
    reference = []
    for row in matrices(runner.text, kind):
        x = torch.randn(
            8, 1, k, dtype=torch.bfloat16, device=runner.device, generator=gen
        )
        x[:, 0, ::97].fill_(-0.0)
        inputs.append((x, row))
        gold = []
        for w in row:
            dense = w.reference().view(-1, k)
            gold.append(
                torch.cat([torch.nn.functional.linear(t, dense) for t in x.split(1)])
            )
            del dense
        reference.append(tuple(gold))
    ev.check(len(inputs) == layers, "Unexpected model layout")
    stream = torch.cuda.Stream(device=runner.device)

    def project(mode, x, row):
        if mode == "dual" and dual.supports(x):
            return dual.project(runner.front, x, *[runner.signed.pair(w) for w in row])
        if kind != "query" and signed.supports(x):
            return signed.project(runner.front, x, *[runner.signed[w] for w in row])
        return tuple(signed.pairs.project(runner.front, x, w) for w in row)

    rows = []
    for n in range(1, 9):
        graphs = {}
        control = [tuple(y[:n] for y in ref) for ref in reference]
        for mode in check.ARMS:
            stream.wait_stream(runner.stream)
            with torch.cuda.stream(stream):
                direct = [project(mode, x[:n], row) for x, row in inputs]
            runner.stream.wait_stream(stream)
            signed_probe.identical(direct, control)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=stream):
                out = [project(mode, x[:n], row) for x, row in inputs]
            for y in out:
                for value in signed_probe.parts(y):
                    value.fill_(float("nan"))
            g.replay()
            signed_probe.identical(out, control)
            graphs[mode] = (g, out)
        torch.cuda.synchronize()
        stamps = []
        for key in check.COLD:
            mode = check.arm(key)
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            graphs[mode][0].replay()
            b.record()
            stamps.append((mode, a, b))
        torch.cuda.synchronize()
        for _, outputs in graphs.values():
            signed_probe.identical(outputs, control)
        rows.append(
            {
                "op": kind,
                "width": n,
                "layers": len(inputs),
                "outputs": sum(v.numel() for row in control for v in row),
                "hashes": [r.checksum(v) for row in control for v in row],
                "us": [[mode, a.elapsed_time(b) * 1000] for mode, a, b in stamps],
            }
        )
        print("layers", kind, n, m, check.gate(rows[-1], kind, n)["us"], flush=True)
        del g, out, graphs
    return rows


def counts(log):
    return [
        name for name in log if name.startswith(("sq_", "z_sq_", "dual_", "z_dual_"))
    ]


def compare(api, runner, d, inputs, ctrl):
    """Capture the control on exactly the same stream, model, draft and rollback state."""
    groups = {"dual": {1: (runner.graph, runner.logits), **runner.blocks}}
    ev.check(
        list(groups["dual"]) == list(range(1, 9)) and runner.head is None,
        "Expected all MTP7 target graphs",
    )
    d["cold"] = []
    for kind in check.SHAPES:
        d["cold"].extend(replay_layer(api, runner, kind))
    runner.rust_dual_attn = runner._captured_dual = False
    baseline = {}
    with api.front.observe(graph_only=True) as captured:
        baseline[1] = replay.single(runner, api)
        for n, block in runner.blocks.items():
            baseline[n] = type(block)(runner, n, runner.predictor.taps)
            runner._preflight(baseline[n])
    d["calls"]["signed"] = counts(captured)
    check.names(d["calls"])
    groups["signed"] = baseline

    def select(mode):
        group = groups[mode]
        runner.rust_dual_attn = runner._captured_dual = mode == "dual"
        runner.graph, runner.logits = group[1]
        runner.blocks = {n: v for n, v in group.items() if n != 1}
        runner.block = group[8]

    d["checked"] = {}
    for mode in check.ARMS:
        select(mode)
        proofs = {}
        events = {}
        for name, x in inputs.items():
            trace = r.trace_runner(runner, x)
            if name in ctrl["traces"]:
                study.equal(trace, ctrl["traces"][name], "Different independent trace")
            proofs[name] = check.common.mask(trace)
            events[name] = bench.schedule(runner)
        stamp = {"proof": ev.fingerprint(proofs), "schedule": ev.fingerprint(events)}
        study.equal(
            d.setdefault("proof", proofs),
            proofs,
            "Changed logits, scores, IDs or cache",
        )
        study.equal(
            d.setdefault("schedule", stamp["schedule"]),
            stamp["schedule"],
            "Changed MTP acceptance",
        )
        d["checked"][mode] = stamp
    study.equal(
        d["proof"], check.prior_data(d["profile"])["proof"], "Different previous proof"
    )
    d["trials"] = []
    for key in check.ORDER:
        mode = check.arm(key)
        select(mode)
        timed = []
        events = {}
        for name, x in inputs.items():
            ids, row = r.stream_runner(runner, x, 128)
            row.update(case=name, output_sha256=ev.fingerprint(ids))
            check.common.clock(row, d["proof"][name])
            timed.append(row)
            events[name] = bench.schedule(runner)
        schedule = ev.fingerprint(events)
        study.equal(schedule, d["schedule"], "Different timed draft history")
        d["trials"].append({"mode": mode, "timed": timed, "schedule": schedule})
        print("measured", mode, check.common.rates(timed), flush=True)
    select("dual")


@torch.inference_mode()
def run(a):
    r.setup()
    dst = a.folder / (a.profile + ".json")
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Choose a new output")
    cfg = dict(check.common.source.settings(a.profile, "rust"), rust_dual_attn=True)
    refs = check.common.source.references(a, a.profile)
    _, ctrl, _, sha = refs
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        control=ev.fingerprint(ctrl),
        cache=sha,
        seed_cold=check.SEED,
        settings=cfg,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    trace_check.environment(d, refs[0])
    api, rust, att, rms = dash.modules()
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    inputs = bench.prompts(tok, a.panel.parent)
    path = a.private / (a.profile + ".safetensors")
    study.equal(study.file_hash(path), sha, "Packed checkpoint")
    model = api.load_cache(a.root, path)
    api.prepare_(model, rust_w3=a.profile == "ring-mid")
    prefix = check.common.source.LARGE
    draft = api.load_mtp(
        a.root,
        depth=7,
        adaptive=True,
        binary=rust,
        projection_bits=(8, 4),
        ko_prefix=prefix,
    )
    d["draft"] = proposal.projection(draft, prefix)
    study.equal(
        d["draft"], check.common.source.layout(prefix), "Unexpected draft vocabulary"
    )
    torch.cuda.reset_peak_memory_stats()
    with ExitStack() as stack:
        with api.front.observe(graph_only=True) as calls:
            runner = stack.enter_context(
                api.decoder(
                    model,
                    att,
                    rms=rms,
                    router=True,
                    capacity=2048,
                    accelerated=True,
                    draft=draft,
                    retain_prefill=True,
                    **cfg,
                )
            )
        d.update(
            calls={"dual": counts(calls)},
            signed_bytes=runner.signed_bytes,
            prefill_bytes=runner.prefill_bytes,
        )
        study.equal(
            d["calls"]["dual"],
            check.expected(),
            "Wrong number or order of captured projections",
        )
        compare(api, runner, d, inputs, ctrl)
        d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    result = check.audit(d, a.profile, refs, True, check.prior_data(a.profile))
    print("verified", a.profile, result["model"]["total"], flush=True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.common.source.q.args(p)
    for name in ("root", "private", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    p.set_defaults(git=True)
    run(p.parse_args())
