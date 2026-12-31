"""Counterbalanced W4 generation, including full-logit and final-cache controls."""

import importlib
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import full
import mtp
import policy
from full import ev, require

capture = full.Workload.capture


def retain_tail(work):
    # The stock scalar graph keeps only logits. Keep its already computed
    # hidden vector alive as well. Do not add a second forward pass.
    runner = work.runner
    lib = importlib.import_module(type(runner).__module__)
    require(
        lib.__name__.endswith(".stream") and tuple(lib._EOS) == policy.EOS,
        "Expected pinned stream",
    )

    def body():
        logits, x, _, _ = lib.target.forward(runner, runner.token)
        require(
            x.numel() == 8192 and x.dtype == torch.bfloat16 and x.is_contiguous(),
            "Unexpected hidden tensor",
        )
        work.state = x
        return logits

    with patch.object(runner, "_body", body):
        capture(work)
    work.accept = lib.accepted


def paired(pack, work, cases, base, tok, record, doc, dest):
    r = work.runner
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
        "Use the recorded target and MTP only",
    )
    letters = [tok.encode(s, add_special_tokens=False) for s in "ABCD"]
    require(
        letters == [[i] for i in policy.LETTERS], "Expected the four single token IDs"
    )
    buf = torch.empty(64 * 2**20, dtype=torch.uint8, device="cpu")
    sampler = policy.Sampler(r, work.state, work.accept)
    idx = Counter()
    doc.update(
        mode="letter",
        policy={f: full.sha(HERE / f) for f in ("choice.py", "policy.py")},
        letters=list(policy.LETTERS),
        rows=[],
        warm=[],
    )

    def answer(i):
        answer, cache, dt, n = pack.one(work, tok, cases[i], base["results"][i], buf)
        require(
            answer == record["results"][i]
            and cache == record["cache"][i]
            and n == record["prompts"][i],
            f"Changed W4 answer, logits or cache at {i}",
        )
        return {
            "digest": ev.fingerprint([answer, cache]),
            "seconds": dt,
            "drafted": list(r.drafted),
            "checked": list(r.checked),
            "accepted": list(r.accepted),
        }

    # Exercise both paths and compare the simplified control with the
    # unmodified Stream._sample method before collecting paired measurements.
    for i in (0, 12, 66, 250, 251):
        native = answer(i)
        with patch.object(r, "_sample", sampler):
            sampler.enabled = False
            same = answer(i)
            for k in ("drafted", "checked", "accepted"):
                require(native[k] == same[k], "Unexpected control proposals")
            sampler.enabled = True
            delayed = answer(i)
        doc["warm"].append(
            {
                "index": i,
                "native": native,
                "control": same,
                "later": delayed,
                "first": sampler.first,
            }
        )
        print("warm", i, sampler.deferred, sampler.primed, flush=True)

    with patch.object(r, "_sample", sampler):
        start = pack.r.clock()
        for i, case in enumerate(cases):
            key = case[0]
            seq = policy.schedule(idx[key], key == "kmmlu")
            idx[key] += 1
            samples = []
            for name in seq:
                sampler.enabled = name == "later"
                row = answer(i)
                samples.append(
                    {
                        **row,
                        "policy": name,
                        "first": sampler.first,
                        "deferred": sampler.deferred,
                        "primed": sampler.primed,
                    }
                )
            doc["rows"].append({"index": i, "samples": samples})
            if (i + 1) % 25 == 0:
                pack.r.save(dest.with_suffix(".partial"), doc)
                print(
                    "matched",
                    i + 1,
                    round((pack.r.clock() - start) / 1e9, 2),
                    flush=True,
                )
    require(
        len(doc["rows"]) == 450
        and not work.multi
        and not work.history
        and not work.steps,
        "Missing requests",
    )


if __name__ == "__main__":
    require(
        __debug__
        and "--mode" in sys.argv
        and sys.argv[sys.argv.index("--mode") + 1] == "mtp",
        "Only the MTP test is supported",
    )
    with (
        patch.object(full.Workload, "capture", retain_tail),
        patch.object(mtp, "complete", paired),
    ):
        full.main()
