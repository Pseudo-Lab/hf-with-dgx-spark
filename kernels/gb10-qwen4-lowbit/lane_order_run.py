"""Check whether selecting the last tied scalar table changes Qwen4 answers."""

import argparse
import gc
from pathlib import Path
from types import SimpleNamespace

import evidence as ev
import holdout
import lane_model_run as build
import lane_order_check as check
import many_run
import nested_run
import record as r
import torch


class Last:
    """Reverse the search, then map every canonical word back before packing."""

    def __init__(self, mod, levels):
        self.forward = mod.Encoder(levels)
        self.backward = mod.Encoder(levels.flip((0, 1)).contiguous())
        self.levels = self.forward.levels
        self.inverse = check.mask(self.forward.bits)

    def encode(self, x):
        # Reversing all 16 rows complements the tag in bit 3 of nibbles
        # zero through three. Complement only the active bits of each
        # symbol. The four-level lookup repeats the first four entries.
        return self.backward.encode(x).bitwise_xor_(self.inverse)

    def pack(self, words, *, padded):
        return self.forward.pack(words, padded=padded)


def check_synthetic(encoder, fit, b):
    records = check.probe(fit, b)
    enc = build.signed(encoder, fit, b)
    for row in records.values():
        x = (
            torch.tensor(row["bf16"], device="cuda", dtype=torch.int32)
            .short()
            .view(torch.bfloat16)
            .repeat(64)
            .view(-1, 4, 4, 2)
            .transpose(1, 2)
            .contiguous()
            .view(1, 1, 512)
        )
        for case, fn in (("first", enc.forward), ("last", enc)):
            raw = fn.encode(x)
            ev.check(
                raw.shape == (1, 1, 64)
                and raw.dtype == torch.int32
                and bool((raw == row[case]).all()),
                "Assignment disagrees on synthetic BF16 group",
            )
    return records


@torch.inference_mode()
def run(a):
    r.setup()
    b = a.bits
    a.folder.mkdir(parents=True, exist_ok=True)
    path = a.folder / f"panel{b}.json"
    pending = path.with_suffix(".pending")
    ev.check(not path.exists() and not pending.exists(), "Choose a fresh output")
    inputs = check.read(a.inputs, b, True)
    refs, base, cpu = inputs
    _, packages, nested, model, d = build.setup(a, check, b)
    d.update(
        control=base["verified"],
        cpu=cpu["verified"],
        policy={"bits": b, "tag": "last", "symbol": "last", "invert": check.mask(b)},
        answers=[],
    )
    tok, work = many_run.inputs(a.root, refs[1], check.INDICES)
    cases = list(holdout.questions(r.q))
    name = f"packed{b}"
    encoder = SimpleNamespace(Encoder=lambda t: Last(nested.lane_tables, t))
    d["probe"] = check_synthetic(encoder, refs[4], b)
    start = r.clock()
    fit = refs[4] | {"words": {str(b): check.sample(cpu, b)}}
    banks = build.prepare(a.root, encoder, fit, b, d, compact_only=True)
    d["prepare_ns"] = r.clock() - start
    check.qa.lane.matrices(
        d, refs[-1], compact_only=True, expected_sample=check.sample(cpu, b)
    )
    check.same_code(d, base, True)
    check.compare_weights(d, base, cpu, b)
    print("verified both CPU and GPU assignments", b, flush=True)
    gc.collect()
    torch.cuda.empty_cache()
    api, _, att, rms = packages
    # Same decoder as lane_quality_run.py, no drafts or panel batching.
    with (
        nested.activate(model, banks[name]),
        api.front.observe(graph_only=True) as launches,
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            capacity=2048,
            accelerated=True,
            retain_prefill=True,
            rust_gate_kv=True,
            rust_delta=True,
        ) as worker,
    ):
        ev.check(
            worker.predictor is None and worker.head is None, "Expected full vocabulary"
        )
        d["bytes"] = sum(t.nbytes for t in model.state_dict().values())
        d["calls"] = [
            k
            for k in launches
            if k.startswith(
                ("prefix2_", "prefix3_", "p4_", "lane25_", "lane35_", "lane40_")
            )
        ]
        ev.check(
            d["calls"] == check.qa.lane.calls(name)
            and d["bytes"] == check.qa.lane.size(name),
            "Different graph",
        )
        start = r.clock()
        for i in range(0, len(work), 25):
            batch = slice(i, i + 25)
            d["answers"].extend(
                nested_run.proof(worker, tok, work[batch], cases, check.INDICES[batch])
            )
            print(
                "checked",
                b,
                len(d["answers"]),
                sum(z["result"]["correct"] for z in d["answers"]),
                round((r.clock() - start) / 1e9, 1),
                flush=True,
            )
        d["validation_ns"] = r.clock() - start
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(check.report(ev.read(pending), inputs, True, b)["differences"], flush=True)
    pending.rename(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("bits", type=int, choices=(2, 3))
    run(p.parse_args())
