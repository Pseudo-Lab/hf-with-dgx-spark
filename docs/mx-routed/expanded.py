"""Independent W4 reference pass for all 450 held-out requests.

Expand experts for PyTorch grouped_mm and bmm. This command exists only for
offline validation. It is never imported by the optimized decoder.
"""

import argparse
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import full as harness
from full import ev, holdout, r, require


def replay(work, tok, cases, base, scalar, meta, output):
    buf = torch.empty(64 * 2**20, dtype=torch.uint8, device="cpu")
    active = []
    meta.update(
        mode="expanded",
        reference_source=harness.sha(Path(__file__)),
        scalar=scalar["verified"],
        rows=active,
    )
    with work.use("expanded"):
        start = r.clock()
        for i, case in enumerate(cases):
            actual, cache, elapsed, n = harness.one(
                work, tok, case, base["results"][i], buf
            )
            target = scalar["results"][i]
            require(n == scalar["prompts"][i], f"Prefix length changed at {i}")
            require(
                actual == target, f"Different result or full-vocabulary logits at {i}"
            )
            require(cache == scalar["cache"][i], f"State changed at {i}")
            active.append(
                {
                    "index": i,
                    "prompt": n,
                    "seconds": elapsed,
                    "digest": ev.fingerprint([actual, cache]),
                }
            )
            if (i + 1) % 25 == 0:
                print("matched", i + 1, round((r.clock() - start) / 1e9, 2), flush=True)
                r.save(output.with_suffix(".partial"), meta)
    require(len(active) == 450, "Incomplete expanded control")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "private", "weights", "inputs", "assembler", "output", "match"):
        parser.add_argument("--" + key, type=Path, required=True)
    a = parser.parse_args()
    require(
        __debug__
        and a.root.name == harness.REVISION
        and not a.output.exists()
        and not a.output.with_suffix(".partial").exists(),
        "Select a fresh reference run",
    )
    r.setup()
    scalar = ev.read(a.match)
    raw = dict(scalar)
    require(raw.pop("verified") == ev.fingerprint(raw), "Corrupt scalar control")
    meta = r.environment(
        [
            HERE / f
            for f in (
                "full.py",
                "grouped.py",
                "device.rs",
                "device.ptx",
                "host_cache.py",
            )
        ]
    )
    meta["build"] = {
        p.name: harness.speed.study.experiment.check_build(p)
        for p in harness.dash_run.search_check.BUILDS
    }
    host = a.private / "ring-mid.safetensors"
    meta.update(
        weights=harness.manifest(a.weights),
        split=[2, 1],
        host=harness.shared_weights(host),
    )
    require(
        meta["host"] == harness.HOST
        and all(scalar[k] == v for k, v in meta.items())
        and scalar["profile"] == "inline4",
        "Use the same model, build, weights, runtime and layout",
    )
    tok = harness.AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    cases = list(holdout.questions(r.q))
    base = ev.read(a.inputs / "holdout/reference.json")
    require(
        len(cases) == 450
        and base["protocol"] == scalar["protocol"]
        and holdout.validate(scalar, base) == scalar["summary"],
        "Invalid source questions",
    )
    print("load", meta["weights"], flush=True)
    api, _, att, rms = harness.dash_run.modules()
    model = api.load_cache(a.root, host)
    api.prepare_(model, rust_w3=True)
    dev = harness.Device(a.assembler)
    try:
        with api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            draft=None,
            retain_prefill=True,
            screen_head=False,
            capacity=2048,
        ) as runner:
            work = harness.Workload(runner, dev, a.weights)
            replay(work, tok, cases, base, scalar, meta, a.output)
            torch.cuda.synchronize()
            work.graphs.clear()
            del work
    finally:
        dev.close()
    meta["peak"] = torch.cuda.max_memory_allocated()
    meta["verified"] = ev.fingerprint(meta)
    r.save(a.output, meta)
    print("expanded", meta["verified"], meta["peak"], flush=True)


if __name__ == "__main__":
    main()
