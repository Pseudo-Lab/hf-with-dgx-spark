"""Compare exact FP32 score paths on captured, unchanging GB10 inputs."""

import argparse
from pathlib import Path

import torch

import accuracy
import evidence as ev
import index_order_run as proof
import index_speed_check as check
import record as r
import retrieval_check
import study
import summarize


def timed(graphs):
    for _ in range(3):
        for graph in graphs.values():
            graph.replay()
    torch.cuda.synchronize()
    events = []
    for order in check.ORDERS:
        for arm in order:
            a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(check.REPLAY):
                graphs[arm].replay()
            b.record()
            events.append((arm, a, b))
    torch.cuda.synchronize()
    times = {k: [] for k in graphs}
    for key, a, b in events:
        times[key].append(1000 * a.elapsed_time(b) / (check.REPLAY * check.CAPTURE))
    return times


def benchmark(mod, w, d):
    q = torch.randn((d, 1, 4, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((1, w, 128), device="cuda", dtype=torch.bfloat16)
    expected = torch.cat([proof.original(row[None], k) for row in q]).view(d, 4, w)
    graphs = {}
    out = {}
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    for key, fn in (
        ("split", mod._split),
        ("bmm", proof.original),
        ("rust", mod.scores),
    ):
        with torch.cuda.stream(side):
            for _ in range(3):
                fn(q, k)
        graph = torch.cuda.CUDAGraph()
        with mod.observe() as calls, torch.cuda.graph(graph, stream=side):
            for _ in range(check.CAPTURE):
                out[key] = fn(q, k).view_as(expected)
        if key == "rust":
            study.equal(calls, [(w, d)] * check.CAPTURE, "Missing Rust calls")
            launches = len(calls)
        graphs[key] = graph
    torch.cuda.current_stream().wait_stream(side)
    times = timed(graphs)
    hashes = {"single": accuracy.checksum(expected)}
    for key, graph in graphs.items():
        out[key].fill_(torch.nan)
        graph.replay()
        ev.check(
            torch.equal(proof.bits(out[key]), proof.bits(expected)),
            "Changed dot products",
        )
        hashes[key] = accuracy.checksum(out[key])
    data = {
        "groups": w,
        "queries": d,
        "fp32": expected.numel(),
        "q": accuracy.checksum(q),
        "keys": accuracy.checksum(k),
        "calls": launches,
        "hashes": hashes,
        "times_us": times,
    }
    print(check.trial(data, w, d), flush=True)
    return data


@torch.inference_mode()
def run(folder, records):
    path = folder / "index-speed.json"
    ev.check(not path.exists(), "Choose an empty directory")
    r.setup()
    proof_record = ev.read(folder / "index-rust.json")
    base = ev.read(records / "reference.json")
    data = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    mod = study.experiment.kernel().ranking
    data.update(
        build={
            p.name: study.experiment.check_build(p) for p in (ev.HERE, summarize.ATTN)
        },
        orders=[list(x) for x in check.ORDERS],
        capture=check.CAPTURE,
        replay=check.REPLAY,
        proof=proof_record["verified"],
        rows=[benchmark(mod, w, d) for w, d in check.cases()],
    )
    data["verified"] = ev.fingerprint(data)
    check.verify(data, base, proof_record, git=True)
    r.save(path, data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    args = p.parse_args()
    run(args.folder, args.records)
