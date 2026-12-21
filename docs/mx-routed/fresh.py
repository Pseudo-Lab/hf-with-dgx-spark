"""Apply the frozen W4 MTP rule to the separate 10-subject split.

The 450-case scalar proof fixes the checkpoint and source. Its answers are
never used for selection or grading here. Use subject_run's streaming timer
without collecting logits. Three independent proof passes are untimed.
"""

import sys
from pathlib import Path
from unittest.mock import patch

import new_subjects as draw
import subject_check
import subject_run as panel
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import choice
import full
import mtp
import policy
import streaming
from full import ev, require


def trace(r):
    return {name: list(getattr(r, name)) for name in ("drafted", "checked", "accepted")}


@torch.inference_mode()
def evaluate(pack, work, cases, base, tok, record, doc, dest):
    r = work.runner
    root = Path(sys.argv[sys.argv.index("--root") + 1])
    plan = ev.read(draw.PLAN)
    items = draw.validate(plan)
    tokenizer, rows = panel.inputs(root, plan)
    require(
        [tok.encode(s, add_special_tokens=False) for s in "ABCD"]
        == [[n] for n in policy.LETTERS],
        "Letter IDs",
    )
    require(
        r.head is None
        and r.minimum == 2
        and r.capacity == 2048
        and r._flex is None
        and not r.predictor.taps
        and r.predictor.tiers is None
        and not r.predictor.compact_graphs
        and not r._reuse_suffix
        and all(
            getattr(b, "bands", None) is None and getattr(b, "paired", None) is None
            for b in r.blocks.values()
        ),
        "Wrong policy",
    )
    sampler = streaming.Stream(r, work.state, work.accept)
    doc.update(
        mode="fresh",
        selection=draw.DIGEST,
        letters=list(policy.LETTERS),
        script={
            f: full.sha(HERE / f)
            for f in ("choice.py", "policy.py", "streaming.py", "fresh.py")
        },
        helpers={
            m.__name__: full.sha(Path(m.__file__)) for m in (draw, subject_check, panel)
        },
        rows=[],
    )
    print("proof", len(rows), flush=True)
    for i, (x, gold) in enumerate(rows):
        proof = panel.proof(tokenizer, None, r, x, gold, native=False)
        work.absorb()
        history = trace(r)
        trials = {}
        with patch.object(r, "_sample", sampler):
            for name in ("usual", "later"):
                sampler.enabled = name == "later"
                other = panel.proof(tokenizer, None, r, x, gold, native=False)
                work.absorb()
                require(proof == other, f"Proof mismatch at {i}, {name}")
                if not sampler.deferred:
                    require(trace(r) == history, "Changed control proposals")
                trials[name] = {
                    "proof": ev.fingerprint(other),
                    "first": sampler.first,
                    "deferred": sampler.deferred,
                    "primed": sampler.primed,
                    **trace(r),
                }
        doc["rows"].append(
            {"index": i, "answer": proof, "controls": trials, "timed": []}
        )
        if (i + 1) % 100 == 0:
            pack.r.save(dest.with_suffix(".partial"), doc)
            print("verified", i + 1, flush=True)

    with patch.object(r, "_sample", sampler):
        warm = []
        for i in (0, 1, 100, 101):
            x, gold = rows[i]
            proof = doc["rows"][i]["answer"]
            for name in ("usual", "later"):
                sampler.enabled = name == "later"
                t = panel.timed(r, x, False)
                work.absorb()
                subject_check.validate_row(proof, t, items[i], gold)
                warm.append({"index": i, "policy": name, "result": t})
        doc.update(warm=warm)
        start = pack.r.clock()
        for i, (x, gold) in enumerate(rows):
            item = doc["rows"][i]
            for name in policy.schedule(i, True):
                sampler.enabled = name == "later"
                t = panel.timed(r, x, False)
                work.absorb()
                subject_check.validate_row(item["answer"], t, items[i], gold)
                control = item["controls"][name]
                require(
                    sampler.first == control["first"]
                    and sampler.deferred is control["deferred"]
                    and sampler.primed is control["primed"]
                    and all(v == control[k] for k, v in trace(r).items()),
                    "Changed proposal during streaming",
                )
                item["timed"].append(
                    {"policy": name, "control": ev.fingerprint(control), "result": t}
                )
            if (i + 1) % 100 == 0:
                pack.r.save(dest.with_suffix(".partial"), doc)
                print(
                    "streamed",
                    i + 1,
                    round((pack.r.clock() - start) / 1e9, 2),
                    flush=True,
                )
    require(
        len(doc["rows"]) == 1000
        and not work.multi
        and not work.history
        and not work.steps,
        "Dropped answers",
    )


if __name__ == "__main__":
    require(__debug__ and sys.argv[sys.argv.index("--mode") + 1] == "mtp", "Use MTP")
    with (
        patch.object(full.Workload, "capture", choice.retain_tail),
        patch.object(mtp, "complete", evaluate),
    ):
        full.main()
