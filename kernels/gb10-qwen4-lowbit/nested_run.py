"""Check all Qwen4 routed weights in one process, without exporting a checkpoint."""

import argparse
import gc
import hashlib
import json
import struct
from importlib import import_module
from pathlib import Path

import torch

import accuracy
import dash_run as dash
import evidence as ev
import expert_model_run as grading
import holdout
import many_run
import nested_check as check
import record as r
import retrieval_check
import search_check
import study
import wiki_trace


def read(root, shards, layer, side, m, k):
    # One bounded, ordinary CPU read. No GPU access to a file mapping.
    key = f"model.language_model.layers.{layer}.mlp.experts.{side}"
    name = shards[key]
    ev.check(
        name == Path(name).name and name.endswith(".safetensors"), "Expected a shard"
    )
    cpu = torch.empty((256, m, k), dtype=torch.bfloat16, device="cpu")
    with (root / name).open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        ev.check(0 < n < 16 * 1024**2, "Invalid header size")
        row = json.loads(f.read(n))[key]
        lo, hi = row["data_offsets"]
        ev.check(
            row["shape"] == list(cpu.shape)
            and row["dtype"] == "BF16"
            and hi - lo == cpu.nbytes
            and lo >= 0,
            "Changed expert shape",
        )
        f.seek(8 + n + lo)
        data = memoryview(cpu.view(torch.uint8).numpy()).cast("B")
        ev.check(f.readinto(data) == cpu.nbytes, "Short expert read")
    return cpu, hashlib.sha256(data).hexdigest()


def prepare(root, nested, anchor, out, *, retain=None):
    """Repack on the fly. Optional single-width path owns only that width."""
    mod = nested.progressive
    levels = tuple(
        torch.tensor(anchor["books"][str(k)], dtype=torch.int16, device="cuda").view(
            torch.bfloat16
        )
        for k in (2, 3, 4)
    )
    lut = mod.dictionary(levels)
    shards = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    slab = torch.empty(16 * 2**20, dtype=torch.uint8)
    banks = {name: [] for name in (check.MODES if retain is None else (retain,))}
    out["matrices"] = []
    for i in range(40):
        for name, (m, k) in check.prefix.SHAPES.items():
            cpu, source = read(root, shards, i, name, m, k)
            x = cpu.cuda()
            del cpu
            start = r.clock()
            raw = mod.encode(x, lut)
            elapsed = r.clock() - start
            entry = {
                "layer": i,
                "side": name,
                "input": source,
                "packed": wiki_trace.digest(raw, slab),
                "encode_ns": elapsed,
            }
            if i == check.prefix.LAYER:
                entry["panel"] = {
                    "input": wiki_trace.digest(x[128:], slab),
                    "packed": wiki_trace.digest(raw[128:], slab),
                }
            del x
            start = r.clock()
            if retain is None:
                three = mod.load_prefix(raw, levels[1], 3)
                four = mod.load_prefix(raw, levels[2], 4)
                two = mod.share_two(three, levels[0])
                ev.check(
                    two.low.data_ptr() == three.low.data_ptr(), "Lost low-plane alias"
                )
                banks["p2"].append(two)
                banks["p3"].append(three)
                banks["p4"].append(four)
                banks["wide2"].append(nested.carrier(four, levels[0]))
                banks["wide3"].append(nested.carrier(four, levels[1]))
            else:
                width = check.MODES[retain]
                banks[retain].append(mod.load_prefix(raw, levels[width - 2], width))
            entry["tile_ns"] = r.clock() - start
            out["matrices"].append(entry)
            del raw
        if i % 5 == 4:
            print(
                "layers", i + 1, "allocated", torch.cuda.memory_allocated(), flush=True
            )
    return {k: list(zip(v[::2], v[1::2], strict=True)) for k, v in banks.items()}


def proof(worker, tok, work, cases, indices):
    rows = []
    slab = torch.empty(16 * 2**20, dtype=torch.uint8)
    for i, x in zip(indices, work, strict=True):
        ids = x.input_ids
        tokens, scores = worker.generate(
            ids, holdout.LIMITS[cases[i][0]], output_logits=True
        )
        length = ids.size(1) + len(tokens) - 1
        ev.check(
            length == worker.length == int(worker.position.item()),
            "Wrong final position",
        )
        row = grading.grade(cases[i], tok, tokens, ids, scores, slab)
        state = r.cache_stamp(r.from_runner(worker, length), length)
        rows.append({"index": i, "prompt": ids.size(1), "result": row, "cache": state})
        del scores
    return rows


def time_one(worker, x, stamp):
    timer = r.b.TokenTimer()
    start = r.clock()
    ids, _ = worker.generate(x.input_ids, 128, fixed=True, streamer=timer)
    end = r.clock()
    ev.check(len(timer.times) == 129 and ids == stamp["output"], "Wrong timed result")
    length = x.input_ids.size(1) + 127
    state = r.cache_stamp(r.from_runner(worker, length), length)
    study.equal(state, stamp["cache"], "Changed timed cache")
    return {
        "ns": end - start,
        "first_ns": timer.times[1] - start,
        "decode_ns": timer.times[-1] - timer.times[1],
        "output": accuracy.digest(ids),
        "state": ev.fingerprint(state),
    }


def evaluate(
    packages,
    nested,
    model,
    pairs,
    tag,
    expected,
    tok,
    work,
    cases,
    repeat,
    *,
    spec=check,
):
    api, _, att, rms = packages
    with nested.activate(model, pairs):
        target = sum(t.nbytes for t in model.state_dict().values())
        entry = {"mode": tag, "target_bytes": target, "runs": []}
        with (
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
                worker.predictor is None and worker.head is None, "Use every target row"
            )
            fixed = r.inputs(tok)
            entry["inputs"] = {
                k: accuracy.digest(x.input_ids[0].tolist()) for k, x in fixed.items()
            }
            traces = r.runner_stamp(worker, tok)
            keys = ("prefix2_", "prefix3_", "p4_", "lane25_", "lane35_", "lane40_")
            entry["calls"] = [k for k in launches if k.startswith(keys)]
            ev.check(
                entry["calls"] == spec.calls(tag), "Unexpected captured expert kernel"
            )
            entry["traces"] = traces
            if expected:
                study.equal(
                    traces, expected["traces"], "Wide representation changed scores"
                )
            if not repeat:
                answers = proof(worker, tok, work, cases, spec.INDICES)
                if expected:
                    study.equal(
                        answers,
                        expected["answers"],
                        "Wide representation changed answers",
                    )
                entry["answers"] = answers
            # Separate warmup from the timed region in either pass.
            worker.generate(fixed["short"].input_ids, 4, fixed=True)
            for order in (("short", "code"), ("code", "short")):
                entry["runs"].append(
                    {k: time_one(worker, fixed[k], traces[k]) for k in order}
                )
        return entry


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(exist_ok=True, parents=True)
    dst = a.folder / "result.json"
    pending = dst.with_suffix(".pending")
    ev.check(not dst.exists() and not pending.exists(), "Use a fresh directory")
    refs = check.references(a.inputs, True)
    _, base, _, sha, anchor, _ = refs
    tok, work = many_run.inputs(a.root, base, check.INDICES)
    cases = list(holdout.questions(r.q))
    path = a.private / "channel4.safetensors"
    ev.check(study.file_hash(path) == sha, "Unexpected non-expert model")
    d = r.environment([retrieval_check.source(n) for n in sorted(check.SOURCES)])
    d.update(
        source=sha,
        panel=base["verified"],
        inputs=holdout.INPUT_SHA,
        books=ev.fingerprint(anchor),
        capacity=2048,
        order=check.ORDER,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
        passes=[],
    )
    packages = dash.modules()
    api = packages[0]
    nested = import_module(api.__name__ + ".nested")
    torch.cuda.reset_peak_memory_stats()
    model = api.load_cache(a.root, path)
    api.prepare_(model)
    start = r.clock()
    banks = prepare(a.root, nested, anchor, d)
    d["prepare_ns"] = r.clock() - start
    check.matrices(d, refs[-1])
    torch.cuda.empty_cache()
    baseline = {}
    for index, name in enumerate(check.ORDER):
        width = int(name[-1])
        item = evaluate(
            packages,
            nested,
            model,
            banks[name],
            name,
            baseline.get(width),
            tok,
            work,
            cases,
            index >= len(check.MODES),
        )
        baseline.setdefault(width, item)
        d["passes"].append(item)
        print(
            "pass",
            index,
            name,
            item["target_bytes"],
            [x["short"]["ns"] for x in item["runs"]],
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print(check.audit(d, refs, True), flush=True)
    pending.rename(dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "private", "inputs", "folder"):
        p.add_argument(key, type=Path)
    run(p.parse_args())
