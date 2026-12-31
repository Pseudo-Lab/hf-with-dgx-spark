"""Benchmark A/B across all checkpoint layers, rotating their weights each replay."""

from importlib import import_module

import torch

import accuracy
import delta_check as check
import evidence as ev


def measure(api, runner):
    ops = [
        layer.linear_attn
        for layer in runner.text.layers
        if layer.layer_type == "linear_attention"
    ]
    ev.check(
        len(ops) == 30 and runner.delta.ready(), "Expected resident DeltaNet weights"
    )
    gen = torch.Generator(device=runner.device).manual_seed(17239)
    side = torch.cuda.Stream(device=runner.device)
    x = torch.randn(
        30, 16, 2048, dtype=torch.bfloat16, device=runner.device, generator=gen
    )
    capture = import_module(api.__name__ + ".checks")._CAPTURING
    small = import_module(api.__name__ + ".small")

    def expected(inputs):
        return torch.stack(
            [
                torch.stack(
                    [
                        torch.cat(
                            [torch.nn.functional.linear(row, w) for row in seq.split(1)]
                        )
                        for w in (op.in_proj_a.weight, op.in_proj_b.weight)
                    ],
                    1,
                )
                for op, seq in zip(ops, inputs.unbind(), strict=True)
            ]
        )

    # The reference is evaluated only here. Each kernel and graph must agree
    # on both inputs, including a second replay with changed activations.
    replacement = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=gen)
    refs = [expected(source) for source in (x, replacement)]
    primary = x.clone()
    records = {}
    for n in range(1, 17):
        graphs = {}
        outputs = {}
        x.copy_(primary)
        for arm in check.ARMS:

            def run(arm=arm, n=n):
                return [
                    small.coefficients(op, x[i, :n])
                    if arm == "triton"
                    else runner.delta[op].project(x[i, :n])
                    for i, op in enumerate(ops)
                ]

            graph = torch.cuda.CUDAGraph()
            side.wait_stream(runner.stream)
            with torch.cuda.stream(side):
                for _ in range(2):
                    run()
            runner.stream.wait_stream(side)
            mark = capture.set(True)
            try:
                with torch.cuda.graph(graph, stream=side):
                    outputs[arm] = run()
            finally:
                capture.reset(mark)
            graphs[arm] = graph

        def inspect(idx, n=n, outputs=outputs, graphs=graphs):
            gold = refs[idx][:, :n].contiguous()
            hashes = {"torch": accuracy.checksum(gold)}
            for method in check.ARMS:
                for t in outputs[method]:
                    t.fill_(float("nan"))
                graphs[method].replay()
                result = torch.stack(outputs[method])
                ev.check(
                    torch.equal(result.view(torch.int16), gold.view(torch.int16)),
                    f"Different A/B output for {method} width {n}",
                )
                hashes[method] = accuracy.checksum(result)
            return hashes

        first = inspect(0)
        for _ in range(3):
            for arm in check.ARMS:
                graphs[arm].replay()
        events = []
        for arm in check.CLOCKS:
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            graphs[arm].replay()
            b.record()
            events.append((arm, a, b))
        runner.stream.synchronize()
        x.copy_(replacement)
        records[str(n)] = {
            "first": first,
            "changed": inspect(1),
            "times_us": [[arm, a.elapsed_time(b) * 1e3] for arm, a, b in events],
        }
        info = check.probe(n, records[str(n)])
        print("A/B", n, round(info["ratio"], 3), flush=True)
    return records
