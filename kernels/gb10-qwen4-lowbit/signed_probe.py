"""Cold-layer, full-precision score and same-run checks for the INT8 verifier."""

import importlib

import torch

import evidence as ev
import ranked_panel_run as replay
import record as r
import signed_check as check
import study


def parts(x):
    return x if isinstance(x, tuple) else (x,)


def identical(outputs, control):
    for got, ref in zip(outputs, control, strict=True):
        for a, b in zip(parts(got), parts(ref), strict=True):
            ev.check(
                a.shape == b.shape
                and torch.equal(a.view(torch.int16), b[: len(a)].view(torch.int16)),
                "INT8 projection bits changed",
            )


def cold(api, runner, widths, k):
    mod = importlib.import_module(api.__name__ + ".signed")
    rng = torch.Generator(device=runner.device).manual_seed(1554 + k)
    expected = []
    weights = []
    for layer in runner.text.layers:
        linear = layer.layer_type == "linear_attention"
        if k == 2048 and not linear:
            continue
        op = layer.linear_attn if linear else layer.self_attn
        if k == 2048:
            row = (op.in_proj_qkv.packed, op.in_proj_z.packed)
        else:
            row = ((op.out_proj if linear else op.o_proj).packed,)
        x = torch.randn(
            16, 1, k, dtype=torch.bfloat16, device=runner.device, generator=rng
        )
        gold = []
        for weight in row:
            dense = weight.reference().view(-1, k)
            gold.append(
                torch.cat([torch.nn.functional.linear(t, dense) for t in x.split(1)])
            )
            del dense
        expected.append(tuple(gold))
        weights.append((x, row))
    rows = []
    stream = torch.cuda.Stream(device=runner.device)
    for n in widths:
        control = [tuple(z[:n] for z in row) for row in expected]

        def step(arm, n=n):
            if arm == "lane":
                return [
                    tuple(mod.pairs.project(runner.front, x[:n], w) for w in row)
                    for x, row in weights
                ]
            return [
                mod.project(runner.front, x[:n], *[runner.signed[w] for w in row])
                for x, row in weights
            ]

        graphs = {}
        for arm in check.ARMS:
            stream.wait_stream(runner.stream)
            with torch.cuda.stream(stream):
                direct = step(arm)
            runner.stream.wait_stream(stream)
            identical(direct, control)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs = step(arm)
            for row in outputs:
                for tensor in parts(row):
                    tensor.fill_(float("nan"))
            graph.replay()
            identical(outputs, control)
            graphs[arm] = graph, outputs
        torch.cuda.synchronize()
        events = []
        for arm in check.ORDER:
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            graphs[arm][0].replay()
            b.record()
            events.append((arm, a, b))
        torch.cuda.synchronize()
        size = sum(v.numel() for row in control for v in row)
        digests = [r.checksum(v) for row in control for v in row]
        rows.append(
            {
                "k": k,
                "width": n,
                "layers": len(weights),
                "outputs": size,
                "hashes": digests,
                "us": [[arm, a.elapsed_time(b) * 1000] for arm, a, b in events],
            }
        )
        print("cold", k, n, check.gate(rows[-1], k, n)["speedup"], flush=True)
        del graphs, outputs, graph
    return rows


def compare(api, runner, tok, control, captures):
    signed = {1: (runner.graph, runner.logits), **runner.blocks}
    ev.check(
        list(signed) == list(range(1, 9)) and runner.head is None,
        "Expected all MTP7 target graphs",
    )
    tests = {
        "bytes": runner.signed_bytes,
        "captured": check.calls(captures),
        "cold": [],
    }
    check.expect(tests["captured"])
    for k, widths in check.WIDTHS.items():
        tests["cold"].extend(cold(api, runner, widths, k))

    # Keep the same model, activation buffers, expert dispatch and draft.
    # Capture the original lane kernels against the same rollback state.
    runner.rust_int8 = runner._captured_int8 = False
    lane = {}
    with api.front.observe(graph_only=True) as launches:
        lane[1] = replay.single(runner, api)
        for n, block in runner.blocks.items():
            lane[n] = type(block)(runner, n, runner.predictor.taps)
            runner._preflight(lane[n])
    tests["control_calls"] = check.calls(launches)
    ev.check(not tests["control_calls"], "Wrong INT8 baseline")
    groups = {"signed": signed, "lane": lane}

    def select(arm):
        g = groups[arm]
        runner.rust_int8 = runner._captured_int8 = arm == "signed"
        runner.graph, runner.logits = g[1]
        runner.blocks = {n: b for n, b in g.items() if n != 1}
        runner.block = g[8]

    tests["traces"] = {}
    tests["runs"] = []
    prompts = r.inputs(tok)
    for arm in check.ARMS:
        select(arm)
        t = r.runner_stamp(runner, tok)
        study.equal(t, control["traces"], "W3 graph variant")
        tests["traces"][arm] = t
    for i, arm in enumerate(check.REPLIES):
        select(arm)
        samples = {}
        for name, x in prompts.items():
            ids, timing = r.stream_runner(runner, x, 128)
            study.equal(ids, control["traces"][name]["output"], "Timed W3 reply")
            samples[name] = {"ids": ids, **timing}
        tests["runs"].append({"arm": arm, "samples": samples})
        print(
            "paired",
            i,
            arm,
            [round(e["decode_tok_s"], 2) for e in samples.values()],
            flush=True,
        )
    select("signed")
    check.table(tests, control)
    return tests
