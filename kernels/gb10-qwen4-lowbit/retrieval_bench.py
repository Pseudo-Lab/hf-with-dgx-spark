"""Compare shortlist projections on native BF16 inputs, never using the oracle in timed graphs."""

import argparse
import importlib.util
from pathlib import Path

import kernels
import torch
import torch.nn.functional as F
from safetensors import safe_open

import accuracy
import evidence as ev
import head_bench as head
import head_check
import record as r
import retrieval_check as audit
import study


def oracle():
    """Import only the independent arithmetic in the sibling kernel's test tree."""
    spec = importlib.util.spec_from_file_location("retrieval_oracle", audit.ORACLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.expected


def project_all(project, x, d):
    # Always retain a complete width-d call, including the last partial block.
    y = []
    for i in range(0, len(x), d):
        j = min(i + d, len(x))
        y.append(project(x[j - d : j])[i - j :])
    return torch.cat(y)


def winners(scores):
    y = scores.clone()
    y[:, list(r.EOS)] = -torch.inf
    return y.argmax(-1)


def quality(approx, ref):
    result = {}
    target = winners(ref)
    y = approx.clone()
    y[:, list(r.EOS)] = -torch.inf
    result["same_first"] = int((y.argmax(-1) == target).sum())
    for k in audit.SIZE:
        ids = y.topk(k, dim=-1, sorted=False).indices
        result[str(k)] = int((ids == target[:, None]).any(-1).sum())
    return result


@torch.inference_mode()
def benchmark(args):
    r.setup()
    if args.output.exists():
        raise ValueError("Use a new retrieval measurement")
    original = ev.read(args.records / "reference.json")
    traces = original["traces"]
    with safe_open(args.inputs, framework="pt", device="cuda:0") as file:
        study.equal(
            file.metadata()["reference"],
            ev.fingerprint(traces),
            "native activation provenance",
        )
        x = file.get_tensor("inputs")
    ev.check(
        x.shape == (256, 2048) and x.is_contiguous() and x.dtype == torch.bfloat16,
        "Expected the fixed Qwen 4 activations",
    )
    result = r.environment([audit.source(k) for k in sorted(audit.SOURCES)])
    result.update(
        build={p.name: study.experiment.check_build(p) for p in audit.BUILDS},
        inputs=accuracy.checksum(x),
        logits=[],
        samples=[],
        sizes={},
        oracles={},
    )
    api, rust = [kernels.get_local_kernel(p / "build") for p in audit.BUILDS]
    reader = api.loader._Shards(args.root)
    w = reader.tensor("lm_head.weight", (ev.V, 2048), torch.bfloat16).cuda()
    gold = head.individual(x, w)
    for name, z in zip(("short", "code"), gold.split(128), strict=True):
        digest = accuracy.checksum(z.float())
        study.equal(digest, traces[name]["raw_sha256"], "native projection")
        result["logits"].append(digest)
    w2 = api.rough.Rough(w)
    one = {f"w1g{g}": rust.BinaryDraft(w, group=g) for g in audit.GROUP}
    result["sizes"] = {
        "bf16": w.nbytes,
        "w2": w2.nbytes,
        **{k: p.nbytes for k, p in one.items()},
    }
    methods = {
        "bf16": lambda z: F.linear(z, w),
        "w2": w2.project,
        **{k: p.project for k, p in one.items()},
    }
    expected = oracle()
    independent = {}
    for g in audit.GROUP:
        key = f"w1g{g}"
        z = torch.cat([expected(x, chunk, g) for chunk in w.split(8192)], dim=1)
        independent[key] = z
        result["oracles"][key] = accuracy.checksum(z)
    for d in audit.WIDTHS:
        scores = {}
        for name, f in methods.items():
            out = project_all(f, x, d)
            ev.check(torch.isfinite(out).all(), "Non-finite retrieval score")
            if name in one and not torch.equal(
                head.bits(out), head.bits(independent[name])
            ):
                raise ValueError("CUDA Rust W1A8 differs from unfolded arithmetic")
            scores[name] = {
                "sha256": accuracy.checksum(out),
                "quality": quality(out, gold),
            }
        us = head.run_events(methods, [x[i : i + d] for i in head_check.STARTS])
        result["samples"].append({"width": d, "scores": scores, "us": us})
        print("verified", d, us.keys(), flush=True)
    result["verified"] = ev.fingerprint(result)
    audit.validate(result, original, git=True)
    r.save(args.output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "inputs", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--records", type=Path, default=ev.OUT)
    benchmark(p.parse_args())
