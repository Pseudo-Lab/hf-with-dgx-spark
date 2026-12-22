"""Exercise the packed W4 target under the original Qwen4 MTP proposal."""

import hashlib
from contextlib import ExitStack
from pathlib import Path

import basalt_speed_run as speed
import evidence as ev
import record as r
import torch


def expect(doc, record, kind):
    original = dict(record)
    ev.check(
        original.pop("verified") == ev.fingerprint(original), "Broken scalar proof"
    )
    for field in (
        "model",
        "revision",
        "build",
        "sources",
        "weights",
        "split",
        "host",
        "gpu",
        "torch",
        "cuda",
        "seed",
    ):
        ev.check(doc[field] == record[field], f"Changed control {field}")
    doc["scalar"] = record["verified"]
    doc["mtp_source"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    doc["mode"] = kind


def probe(pack, work, cases, rows, tok, record, doc):
    runner = work.runner
    proof = record["proofs"][0]
    replies = []
    for i, p in zip(pack.SMOKE, proof, strict=True):
        x = pack.encode(tok, cases[i], rows[i])
        result = speed.verify_generation(runner, x, record["limit"])
        work.absorb()
        ev.check(
            i == p["index"] and x.size(1) == p["prompt"] and result == p["proof"],
            "New MTP token, logit or cache",
        )
        replies.append(result)
        print("matched", i, result["tokens"], flush=True)
    doc["proof"] = replies
    doc["timed"] = []
    for _ in range(4):
        for p in proof[-2:]:
            i = p["index"]
            x = pack.encode(tok, cases[i], rows[i])
            timings = speed.time_generation(runner, x, p["proof"], record["limit"])
            work.absorb()
            doc["timed"].append({"index": i, **timings})


def complete(pack, work, cases, base, tok, record, doc, dest):
    runner = work.runner
    buf = torch.empty(64 * 2**20, dtype=torch.uint8, device="cpu")
    doc["rows"] = []
    start = r.clock()
    for i, case in enumerate(cases):
        item, cached, dt, n = pack.one(work, tok, case, base["results"][i], buf)
        ev.check(
            not runner.copied
            and not runner.branch_events
            and not runner.periodic_steps,
            "Unexpected proposal source",
        )
        ev.check(
            item == record["results"][i]
            and cached == record["cache"][i]
            and n == record["prompts"][i],
            f"MTP changed question {i}",
        )
        doc["rows"].append(
            {
                "index": i,
                "prompt": n,
                "digest": ev.fingerprint([item, cached]),
                "seconds": dt,
                "checked": list(runner.checked),
                "drafted": list(runner.drafted),
                "accepted": list(runner.accepted),
            }
        )
        if (i + 1) % 25 == 0:
            print("checked", i + 1, round((r.clock() - start) / 1e9, 3), flush=True)
            r.save(dest.with_suffix(".partial"), doc)
    ev.check(len(doc["rows"]) == 450, "Missing answers")


def trial(pack, work, cases, base, tok, meta, api, binary, a):
    ev.check(a.match and a.match.is_file(), "Select the scalar comparison")
    record = ev.read(a.match)
    expect(meta, record, a.mode)
    runner = work.runner
    draft = api.load_mtp(
        a.root, depth=7, adaptive=True, binary=binary, projection_bits=(8, 4)
    )
    ev.check(
        draft.kind == "mtp"
        and draft.depth == 7
        and draft.adaptive
        and not any((draft.wide_suffix, draft.compact_graphs, draft.rust_screen)),
        "Unexpected proposal model",
    )
    with work.use(tuple(a.split)), ExitStack() as stack:
        # Attach only after the W4 graph has replaced the original target.
        # _attach verifies every accepted prefix against that single-step
        # W4 graph, including all cache views, at every supported width.
        runner._rust_screen = False
        work.building = True
        try:
            runner._attach(draft, stack)
        finally:
            work.building = False
        widths = list(range(2, 9))
        ev.check(
            list(runner.blocks) == widths
            and runner._ready()
            and runner.minimum == 2
            and runner.predictor is not None
            and work.history == pack.LAYERS * 7
            and work.multi
            == [(n, i) for n in widths for _ in range(3) for i in pack.LAYERS],
            f"Incomplete target capture {len(work.multi)} {len(work.history)}",
        )
        meta.update(
            depth=7,
            bits=[8, 4],
            draft_bytes=draft.nbytes,
            preflight={
                "widths": widths,
                "prefixes": sum(widths),
                "layers": len(work.multi),
            },
        )
        print("preflight", meta["preflight"], flush=True)
        work.history.clear()
        work.multi.clear()
        if a.mode == "mtp-smoke":
            probe(pack, work, cases, base["results"], tok, record, meta)
        else:
            complete(pack, work, cases, base, tok, record, meta, a.output)
        ev.check(
            not work.multi and not work.steps and not work.history,
            "Unexpected recapture",
        )
        torch.cuda.synchronize()
