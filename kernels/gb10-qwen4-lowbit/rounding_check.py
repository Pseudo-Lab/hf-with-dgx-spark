"""Isolate rounding in the GB10 draft, independently of target verification.

Default mode checks public records offline. Measurement reads the pinned
earlier PTX from local Git history only after checking its SHA-256.
"""

import argparse
import hashlib
import subprocess
from pathlib import Path

import evidence as ev
import head_check
import retrieval_check as retrieval
import summarize

BEFORE = "e482396c5829bb1acb811e270b137994e7bad282"
OLD = "398fa5b9906e0020c401b372465be03b4109d55f8a322d1c0a056863c6d7f07e"
NEW = "a8c636d595e1576942b059641f9ca793998ebcf71dfd60fc3e5d7fc490e9d749"
FILE = retrieval.RUST / "torch-ext/gb10_binary_draft/device.ptx"
WIDTHS = range(1, 9)


def prior():
    key = f"{BEFORE}:{FILE.relative_to(ev.ROOT).as_posix()}"
    blob = subprocess.check_output(["git", "cat-file", "blob", key], cwd=ev.ROOT)
    ev.check(hashlib.sha256(blob).hexdigest() == OLD, "Unexpected historical PTX")
    return blob


def validate(record, proof, *, git):
    ev.check(
        record["verified"]
        == ev.fingerprint({k: v for k, v in record.items() if k != "verified"}),
        "Edited rounding report",
    )
    ev.check(
        record["retrieval"] == proof["verified"]
        and record["inputs"] == proof["inputs"],
        "Different inputs",
    )
    ev.check(
        record["ptx"] == [OLD, NEW] and record["before"] == BEFORE, "Unexpected modules"
    )
    if git:
        prior()
        origin = proof["build"][retrieval.RUST.name]["kernel"]["commit"]
        ev.check(
            summarize.historical(origin, FILE) == NEW, "Different compiled device code"
        )
    ev.check(
        record["script"] == summarize.digest(Path(__file__).read_bytes()),
        "Different diagnostic script",
    )
    ev.check(set(record["variants"]) == {"w1g128", "w1g256"}, "Group coverage")
    for g in (128, 256):
        key = f"w1g{g}"
        x = record["variants"][key]
        ev.check((x["rows"], x["columns"]) == (256, ev.V), "Score matrix")
        for k, limit in [
            ("step_changes", 256 * 2048 // g),
            ("int_changes", 256 * 2048),
            ("score_changes", 256 * ev.V),
            ("top1_changes", 256),
            ("top128_set_changes", 256),
        ]:
            ev.check(type(x[k]) is int and 0 <= x[k] <= limit, k)
        ev.check(
            x["step_changes"] and x["int_changes"] and x["score_changes"],
            "No boundary witness",
        )
        hist = x["changed_per_row"]
        ev.check(
            len(hist) == 256
            and all(type(n) is int and 0 <= n <= ev.V for n in hist)
            and sum(hist) == x["score_changes"],
            "Score delta",
        )
        ev.check(
            max(x["top1_changes"], x["top128_set_changes"]) <= sum(n > 0 for n in hist),
            "Rank delta",
        )
        ev.check(len(x["scores"]) == len(WIDTHS), "Missing widths")
        for expected, pair in zip(WIDTHS, x["scores"], strict=True):
            ev.check(pair["width"] == expected, "Wrong row block")
            ev.sha(pair["old"])
            ev.check(
                pair["old"] == x["scores"][0]["old"] and pair["old"] != pair["new"],
                "Prior module did not reproduce",
            )
            ev.check(pair["new"] == proof["oracles"][key], "Not bit-exact to W1A8")
        print(
            key,
            x["step_changes"],
            x["int_changes"],
            x["score_changes"],
            sum(n > 0 for n in hist),
            x["top1_changes"],
            x["top128_set_changes"],
        )


def run_variant(api, old, op, x, g, gold):
    import torch
    from cuda.bindings import driver as cu

    import accuracy
    import record as r
    import retrieval_bench as bench

    stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
    launch = api.dispatch._launch

    def inputs(t, code):
        n = len(t) * (2048 // g)
        q = t.new_empty(t.shape, dtype=torch.int8)
        step = t.new_empty(n, dtype=torch.float32)
        bias = t.new_empty(n, dtype=torch.int32)
        launch(code[f"input{g}"], n, 32, stream, t, q, step, bias)
        return q, step, bias

    def old_project(t):
        y = t.new_empty((len(t), op.rows))
        launch(
            old[f"rank{g}_{len(t)}"],
            op.rows // 32,
            64,
            stream,
            op.words,
            op.scales,
            *inputs(t, old),
            y,
        )
        return y

    a = x.float().abs().reshape(len(x), -1, g)
    peak = a.amax(-1).flatten()
    steps = [
        (peak / torch.full_like(peak, 127.0)).clamp_min(1e-12),
        (peak / 127).clamp_min(1e-12),
    ]

    def count(mask):
        return int(mask.sum().item())

    old_q, old_step, _ = inputs(x, old)
    new_q, new_step, _ = inputs(x, op._code)
    ev.check(
        torch.equal(old_step, steps[0]) and torch.equal(new_step, steps[1]),
        "Incorrect scale calculation",
    )
    for q, step in [(old_q, old_step), (new_q, new_step)]:
        codes = (a / step.view(len(x), -1, 1) + 0.5).floor().clamp_max(127)
        ev.check(
            torch.equal(q, (codes.view_as(x) * x.sign()).to(torch.int8)), "Integer code"
        )
    entry = {
        "rows": len(x),
        "columns": op.rows,
        "step_changes": count(old_step != new_step),
        "int_changes": count(old_q != new_q),
        "scores": [],
    }
    for width in WIDTHS:
        before = bench.project_all(old_project, x, width)
        after = bench.project_all(op.project, x, width)
        ev.check(
            torch.equal(after.view(torch.int16), gold.view(torch.int16)),
            "Incorrect current score",
        )
        entry["scores"].append(
            {
                "width": width,
                "old": accuracy.checksum(before),
                "new": accuracy.checksum(after),
            }
        )
        if width == 1:
            changed = before.view(torch.int16) != after.view(torch.int16)
            entry["score_changes"] = count(changed)
            entry["changed_per_row"] = changed.sum(1).tolist()
            for values in (before, after):
                values[:, list(r.EOS)] = -torch.inf
            entry["top1_changes"] = count(before.argmax(-1) != after.argmax(-1))
            sets = [
                t.topk(128, dim=-1, sorted=False).indices.sort(-1).values
                for t in (before, after)
            ]
            entry["top128_set_changes"] = count((sets[0] != sets[1]).any(-1))
    return entry


def measure(checkpoint, activations, proof):
    import kernels
    import torch
    from cuda.bindings import driver as cu
    from safetensors import safe_open

    import accuracy
    import record as r
    import retrieval_bench as bench

    r.setup()
    with torch.inference_mode():
        with safe_open(activations, framework="pt", device="cuda:0") as file:
            x = file.get_tensor("inputs")
        ev.check(
            x.shape == (256, 2048)
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and accuracy.checksum(x) == proof["inputs"],
            "Different native states",
        )
        low, binary = [kernels.get_local_kernel(p / "build") for p in retrieval.BUILDS]
        ptx = (retrieval.RUST / "build/torch-cuda/device.ptx").read_bytes()
        ev.check(
            summarize.digest(ptx) == NEW,
            "Use the corrected binary package from the measurement commit",
        )
        weights = (
            low.loader._Shards(checkpoint)
            .tensor("lm_head.weight", (ev.V, 2048), torch.bfloat16)
            .cuda()
        )
        result = {
            "retrieval": proof["verified"],
            "inputs": proof["inputs"],
            "ptx": [OLD, NEW],
            "before": BEFORE,
            "script": summarize.digest(Path(__file__).read_bytes()),
            "variants": {},
        }
        check = binary.dispatch._checked
        blob = prior()
        mod = check(cu.cuModuleLoadData(blob + b"\0"))
        try:
            oracle = bench.oracle()
            for g in (128, 256):
                op = binary.prepare_binary_draft(weights, group=g)
                functions = {
                    name: check(cu.cuModuleGetFunction(mod, name.encode()))
                    for name in op._code
                }
                gold = torch.cat([oracle(x, w, g) for w in weights.split(8192)], dim=1)
                key = f"w1g{g}"
                ev.check(
                    accuracy.checksum(gold) == proof["oracles"][key],
                    "Independent reference drift",
                )
                result["variants"][key] = run_variant(binary, functions, op, x, g, gold)
        finally:
            torch.cuda.synchronize()
            check(cu.cuModuleUnload(mod))
    result["verified"] = ev.fingerprint(result)
    return result


def main(args):
    proof = ev.read(args.folder / "retrieval.json")
    retrieval.validate(proof, ev.read(args.records / "reference.json"), git=args.git)
    dest = args.folder / "rounding.json"
    if args.measure:
        import record as r

        ev.check(not dest.exists(), "Use a new directory")
        data = measure(*args.measure, proof)
        validate(data, proof, git=True)
        r.save(dest, data)
    else:
        validate(ev.read(dest), proof, git=args.git)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?", default=head_check.DST)
    cli.add_argument("--records", type=Path, default=ev.OUT)
    cli.add_argument("--git", action="store_true")
    cli.add_argument(
        "--measure",
        type=Path,
        nargs=2,
        metavar=("CHECKPOINT", "ACTIVATIONS"),
        help="Run both PTX modules on GB10. Requires local Git history.",
    )
    main(cli.parse_args())
