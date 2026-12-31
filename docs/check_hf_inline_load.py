"""Load the local attention card by version and revision in an empty Hub cache.

Run with python -IB and --model to test the full BF16 checkpoint on GB10.
Without it this script checks the preserved evidence with the standard library.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOW = ROOT / "kernels/gb10-qwen4-lowbit"
sys.path[:0] = [str(HERE), str(LOW)]
import check_hf_snapshot as hub
import evidence as ev
import trace_check

NAME = "gb10-qwen4-attention"
PINS = ("version", "revision")
OUT = ev.OUT.parent / "hf-inline-load.json"
SOURCE = (
    "docs/check_hf_snapshot.py",
    "docs/check_hf_inline_load.py",
    "kernels/gb10-qwen4-attention/CARD.md",
    "kernels/gb10-qwen4-attention/compile.sh",
    "kernels/gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/device.ptx",
    "kernels/gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/fused.py",
    "kernels/gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/chunk_scan.py",
    "kernels/gb10-qwen4-attention/torch-ext/gb10_qwen4_attention/integration.py",
    "kernels/gb10-qwen4-lowbit/record.py",
    "kernels/gb10-qwen4-lowbit/accuracy.py",
    "kernels/gb10-rmsnorm-gated/quality.py",
    "kernels/gb10-rmsnorm-gated/benchmark_model.py",
)
CASES = {"short": 49, "code": 847}
EXPECTED = "04ab7e0645825d529ac10403469510b69133d8880499e9565826370bb515f3f6"


def files(git=None):
    if git is not None:
        ev.check(re.fullmatch("[0-9a-f]{40}", git), "Invalid provenance")
    result = {}
    for path in SOURCE:
        blob = (
            (ROOT / path).read_bytes()
            if git is None
            else subprocess.check_output(["git", "show", f"{git}:{path}"], cwd=ROOT)
        )
        result[path] = hashlib.sha256(blob).hexdigest()
    return result


def anchor():
    ref = ev.read(ev.OUT / "reference.json")
    ev.validate(ref, ref)
    ev.check(ev.fingerprint(ref["traces"]) == EXPECTED, "Changed BF16 baseline")
    return ref


def validate(d, git):
    ev.check(
        d["verified"]
        == ev.fingerprint({k: v for k, v in d.items() if k != "verified"}),
        "Changed run",
    )
    ref = anchor()
    trace_check.environment(d, ref)
    sha = d["build"]
    ev.check(
        re.fullmatch("[0-9a-f]{40}", sha)
        and d["repository"] == hub.ORG + "/" + NAME
        and d["files"].keys() == hub.NAMES.keys()
        and all(type(v) is int and v > 3 for v in d["files"].values())
        and set(d["sources"]) == set(SOURCE)
        and d["traces"] == ref["traces"]
        and d["restored"] == d["forward"]
        and set(d["forward"]) == set(CASES)
        and set(d["loads"]) == set(PINS),
        "Unexpected Hub test configuration or native output",
    )
    for v in d["sources"].values():
        ev.sha(v)
    if git:
        ev.check(files(sha) == d["sources"], "Changed source")
    for mode, arm in d["loads"].items():
        ev.check(
            arm["pin"] == (1 if mode == "version" else sha)
            and arm["forward"] == d["forward"]
            and arm["traces"] == ref["traces"]
            and set(arm["counts"]) == set(CASES),
            "Changed selector, generation or card output",
        )
        for case, n in CASES.items():
            hits = (
                {"prepare": {"fused_delta_inline": 30}, "scan": {"delta_scan": 30}}
                if n >= 256
                else {"prepare": {}, "scan": {}}
            )
            ev.check(
                arm["counts"][case] == {"card": hits, "generation": hits},
                "Missing launch or wrong fallback",
            )
    final = prompt = 0
    for key, n in CASES.items():
        x = d["forward"][key]
        ev.check(x["length"] == n and x["shape"] == [1, 1, ev.V], "Incomplete forward")
        ev.sha(x["logits"])
        prompt += ev.cache_size(x["cache"], n)
        final += ev.cache_size(ref["traces"][key]["cache"], n + 127)
    return {
        "ids": 256,
        "logits": 256 * ev.V,
        "scores": 256 * ev.V,
        "cache": final,
        "card_logits": len(CASES) * ev.V,
        "card_cache": prompt,
    }


def measure(path, staged):
    import record as r
    import torch
    from transformers import AutoTokenizer

    import kernels

    r.setup()
    ref = anchor()
    repo, snapshot, _ = staged[NAME]
    d = r.environment([])
    d.update(
        repository=repo,
        build=snapshot.name,
        files={k: s[2] for k, s in staged.items()},
        sources=files(),
        loads={},
    )
    trace_check.environment(d, ref)
    tok = AutoTokenizer.from_pretrained(
        path / "tokenizer-compat", local_files_only=True
    )
    samples = r.inputs(tok)
    model = r.b.load_model(path)

    def forward(x):
        y = model(**x, use_cache=True, logits_to_keep=1)
        n = x.input_ids.size(1)
        ev.check(torch.isfinite(y.logits).all(), "Non-finite card output")
        return {
            "shape": list(y.logits.shape),
            "length": n,
            "logits": r.checksum(y.logits.float()),
            "cache": r.cache_stamp(r.cached(y.cache), n),
        }

    with torch.inference_mode():
        d["forward"] = {k: forward(x) for k, x in samples.items()}
        d["traces"] = {k: r.trace_native(model, x) for k, x in samples.items()}
        ev.check(d["traces"] == ref["traces"], "Unexpected native generation")
        print("native", ev.fingerprint(d["traces"]), flush=True)
        for mode, pin in zip(PINS, (1, snapshot.name), strict=True):
            kernel = kernels.get_kernel(repo, **{mode: pin}, trust_remote_code=[repo])
            ev.check(
                Path(kernel.__file__).resolve()
                == snapshot / "build" / hub.VARIANT / "__init__.py",
                "Wrong kernel location",
            )
            arm = d["loads"][mode] = {
                "pin": pin,
                "counts": {},
                "forward": {},
                "traces": {},
            }
            with kernel.optimize(model):
                for label, x in samples.items():
                    hits = arm["counts"][label] = {}
                    for scope, field, operation in (
                        ("card", "forward", forward),
                        ("generation", "traces", lambda t: r.trace_native(model, t)),
                    ):
                        with (
                            kernel.fused_delta_prepare(inline_decay=True) as prepared,
                            kernel.rust_scan() as scanned,
                        ):
                            row = operation(x)
                        arm[field][label] = row
                        hits[scope] = {"prepare": dict(prepared), "scan": dict(scanned)}
                        print(mode, scope, label, hits[scope], flush=True)
                        ev.check(
                            row == d[field][label],
                            "Different " + field + " in " + mode + "/" + label,
                        )
        d["restored"] = {k: forward(x) for k, x in samples.items()}
    d["verified"] = ev.fingerprint(d)
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path)
    p.add_argument("--record", type=Path)
    p.add_argument("--git", action="store_true")
    a = p.parse_args()
    if a.model:
        ev.check(
            a.record and not a.record.exists() and a.model.is_dir(),
            "Use a fresh --record and a local model",
        )
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp).resolve() / "hub"
            staged = hub.stage(hub.PACKAGES, cache)
            hub.offline(tmp, cache)
            data = measure(a.model, staged)
            result = validate(data, a.git)
        with a.record.open("x") as fp:
            json.dump(data, fp, indent=2, allow_nan=False)
            fp.write("\n")
    else:
        result = validate(ev.read(a.record or OUT), a.git)
    print(result)


if __name__ == "__main__":
    main()
