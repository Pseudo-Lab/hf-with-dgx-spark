"""Measure both Qwen4 layouts using a weight-only assignment and matched PLE controls."""

import argparse
import gc
from contextlib import nullcontext
from pathlib import Path

import accuracy
import evidence as ev
import holdout
import lane_model_run as build
import many_run
import mix23_model_check as check
import nested_run
import pair_model_run as trial
import ple_fit_run
import record as r
import study
import torch
import wiki_trace


def embedding(api, model, root, grams, bits, d):
    start = r.clock()
    layer = model.model.language_model.layers[1].ple.ple_embedding
    cached = layer.ngram_embedding
    ev.check(cached.bits == 3 and cached.trellis, "Incorrect embedding")
    device = cached.weight.device
    n = check.ple.tables.BLOCK
    reader = api.loader._Shards(root)
    if bits == 2:
        table = api.trellis.Table(n * 128, 2, device).eval()
    else:
        table = cached
    ev.check(
        sum(t.nbytes for t in table.state_dict().values()) == check.fit.ple(bits),
        "Unexpected PLE size",
    )
    d["shards"] = []
    for i in range(128):
        expected = check.packed(grams, i, bits)
        # Recheck each BF16 shard in both arms. W3 reuses the original
        # cached table, W2 refits the signed trellis on the current device.
        x = ple_fit_run.source(api, reader, i)
        row = {"shard": i, "source": accuracy.checksum(x)}
        offset = i * n
        if bits == 2:
            with api.rust_viterbi(True) as paths, api.rust_ple_fit(True) as fits:
                before = r.clock()
                table.fill(x, offset, signed_scales=True)
                row.update(
                    ns=r.clock() - before,
                    calls={"fit": dict(fits), "search": dict(paths)},
                )
        del x
        row["packed"] = {
            k: accuracy.checksum(t[offset : offset + n] if t.shape[0] == 128 * n else t)
            for k, t in table.state_dict().items()
        }
        study.equal(
            {k: row[k] for k in expected}, expected, "PLE differs from reference"
        )
        d["shards"].append(row)
        if (i + 1) % 32 == 0:
            print("PLE", bits, i + 1, flush=True)
    layer.ngram_embedding = table
    d["ple_ns"] = r.clock() - start
    check.embedding(d, grams, bits)


def encode(root, nested, inputs, arm, d, *, spec=check, per_matrix=False):
    _, _, _, books, plan, _, _ = inputs
    schedule = spec.schedule(plan, arm)
    start = r.clock()

    def encoder(k, v):
        return build.signed(
            nested.lane_tables,
            {"grids": {"2": v}},
            2,
            walsh=k != "same",
            sign128=k in ("cross128", "84"),
        )

    # A signed encoder allocates a BF16 lookup for the complete input domain.
    # Keep at most one temporary per-matrix encoder alive on this path.
    tables = (
        {}
        if per_matrix
        else {k: encoder(k, v) for k, v in books.items() if k in schedule}
    )
    shards = ev.read(root / "model.safetensors.index.json")["weight_map"]
    banks = {t: [] for t in spec.TAGS}
    buf = torch.empty(16 * 2**20, dtype=torch.uint8)
    d["matrices"] = []
    for i, key in enumerate(schedule):
        for side, m, k in check.fit.GEOMETRY:
            enc = encoder(key, books[i, side]) if per_matrix else tables[key]
            host, source = nested_run.read(root, shards, i, side, m, k)
            x = host.cuda()
            del host
            before = r.clock()
            raw = enc.encode(x)
            elapsed = r.clock() - before
            del x
            row = {
                "input": source,
                "layer": i,
                "side": side,
                "encode_ns": elapsed,
                "canonical": wiki_trace.digest(raw, buf),
                "stores": {},
            }
            for tag, bank in banks.items():
                before = r.clock()
                w = enc.pack(
                    raw,
                    padded=tag == "wide2",
                    **({"radix84": True} if tag == "packet2" else {}),
                )
                ns = r.clock() - before
                build.complete(
                    enc.levels,
                    raw,
                    w,
                    walsh=key != "same",
                    sign128=key in ("cross128", "84"),
                )
                row["stores"][tag] = {
                    "ns": ns,
                    "bytes": w.low.nbytes,
                    "values": 256 * m * k,
                    "sha256": wiki_trace.digest(w.low, buf),
                }
                bank.append(w)
            d["matrices"].append(row)
            del raw, enc
        if (i + 1) % 5 == 0:
            print("encoded", arm, i + 1, torch.cuda.memory_allocated(), flush=True)
    d["prepare_ns"] = r.clock() - start
    spec.conversion(d, inputs, arm)
    return {k: list(zip(v[::2], v[1::2], strict=True)) for k, v in banks.items()}


@torch.inference_mode()
def run(
    a,
    *,
    spec=check,
    per_matrix=False,
    load_banks=None,
    launch_policy=None,
    token_policy=None,
):
    r.setup()
    arm = a.arm
    a.folder.mkdir(exist_ok=True, parents=True)
    dest = a.folder / (arm + ".json")
    pending = dest.with_suffix(".pending")
    ev.check(not pending.exists() and not dest.exists(), "Choose a fresh destination")
    inputs = spec.references(a.inputs, True)
    refs, _, _, _, plan, grams, _ = inputs
    _, packages, nested, model, d = build.setup(a, spec, 2, refs=refs)
    tok, work = many_run.inputs(a.root, refs[1], spec.base.panel.INDICES)
    cases = list(holdout.questions(r.q))
    d.update(**spec.identities(inputs, arm), passes=[])
    api, _, att, rms = packages
    embedding(api, model, a.root, grams, int(arm[-1]), d)
    if load_banks is None:
        banks = encode(a.root, nested, inputs, arm, d, spec=spec, per_matrix=per_matrix)
    else:
        ev.check(not per_matrix, "Use a single weight converter")
        banks = load_banks(a, nested, inputs, d)
    for tag in spec.ORDER:
        gc.collect()
        torch.cuda.empty_cache()
        with (
            nullcontext() if launch_policy is None else launch_policy(nested, inputs),
            (
                nested.lane_tables.single_route_tables(tag in ("packed2", "packet2"))
                if token_policy is None
                else token_policy(nested, tag)
            ),
            nested.activate(model, banks[tag], grouped=True),
            api.front.observe(graph_only=True) as calls,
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
                worker.predictor is None and worker.head is None,
                "Expected full vocabulary",
            )
            width = sum(t.nbytes for t in model.state_dict().values())
            study.equal(
                width, spec.storage(plan, arm, tag)["bytes"], "Unexpected model size"
            )
            stamp = trial.stamp(calls)
            study.equal(
                stamp,
                spec.base.prompt.stamp(spec.calls(plan, arm, tag, grouped=False)),
                "Wrong decode route",
            )
            entry = trial.evaluate(
                worker,
                api,
                tok,
                work,
                cases,
                tag,
                d["passes"],
                None,
                prefill=spec.calls(plan, arm, tag, grouped=True),
            )
            entry.update(bytes=width, decode=stamp)
            print("pass", arm, tag, spec.base.prompt.metrics(entry["runs"]), flush=True)
            d["passes"].append(entry)
        del worker
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print("quality", spec.audit(d, inputs, arm, True)["quality"]["bf16"], flush=True)
    pending.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "private", "inputs", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("--arm", choices=check.ARMS, required=True)
    run(p.parse_args())
