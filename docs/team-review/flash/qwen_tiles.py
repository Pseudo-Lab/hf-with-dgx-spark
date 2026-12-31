"""Compare FlashAttention output offline on real Qwen4 activations, without replacing SDPA."""

import argparse
import importlib
import json
import sys
from pathlib import Path

import flash_plan as p
import flash_run as run
import torch
from safetensors.torch import load_file

NAMES = ("dao_full", "tile_64x64", "tile_128x32", "tile_64x32")


def load(root):
    for k, h in p.FILES.items():
        p.require(p.sha(root / k) == h, "Unexpected PR code")
    sys.path.insert(0, str(root))
    sweep = importlib.import_module("sweep")
    p.require(Path(sweep.__file__).resolve() == root / "sweep.py", "Wrong sweep")
    raw, timed, info = sweep.setup_methods("eager")
    p.require(
        {k: v["sha256"] for k, v in info.items()} == p.INTERFACES
        and info["dao_full"]["commit"] == p.DAO
        and sys.modules["hf_bundle"].HF_SNAPSHOT == p.HUB,
        "Changed implementation",
    )
    layout = p.methods({"shape": [256], "mask": "dense"})
    for causal in (False, True):
        hf, dao = sweep.policy_tiles(256, 256, causal)
        p.require(hf == (128, 64) and dao == (64, 64), "Unexpected SM12 policies")
    for name, item in layout.items():
        size = sweep.shared_bytes(256, 256, item["mn"])
        p.require(
            size == item["bytes"] and (size <= p.BUDGET) == (name in NAMES),
            "Mismatched capacity",
        )
    return raw, timed, layout


def metrics(out, ref, control):
    p.require(torch.isfinite(out).all().item(), "Nonfinite attention")
    delta = run.differences(out, control)
    return {
        "hash": run.fingerprint(out),
        "mismatches": delta,
        "max_abs": (out.float() - control.float()).abs().max().item(),
        "fp64_relative": (
            (out.double() - ref).norm() / ref.norm().clamp_min(1e-12)
        ).item(),
    }


def evaluate(data, causal, raw, timed):
    q, k, v, y = (data[t] for t in ("q", "k", "v", "y"))
    p.require(
        k.shape == v.shape
        and q.shape == y.shape
        and q.shape[2:] == (16, 256)
        and k.shape[2:] == (2, 256),
        "GQA layout",
    )
    inputs = (q, k, v, causal)
    expected, lse = run.full(inputs)
    summary = {
        "ref": metrics(y, expected, y),
        "fp64": run.fingerprint(expected),
        "lse64": run.fingerprint(lse),
        "count": y.numel(),
        "trials": {},
    }
    same = None
    for name in NAMES:
        out, norm = raw[name](*inputs, True)
        direct = timed[name](*inputs)
        trial = metrics(direct, expected, y)
        trial.update(
            requested=metrics(out, expected, y),
            lse=run.fingerprint(norm),
            lse_max=(norm.double() - lse).abs().max().item(),
            between_modes=run.differences(out, direct),
        )
        if same is None:
            same = direct.clone()
        trial["from_dao"] = run.differences(direct, same)
        # Check graph replay after corrupting the last output, outside model execution.
        graph = run.run_graph(timed[name], inputs)
        trial["replays"] = [run.fingerprint(run.replay(*graph)) for _ in range(2)]
        del graph
        p.require(trial["replays"] == [trial["hash"]] * 2, "Stale replay")
        summary["trials"][name] = trial
    return summary


@torch.inference_mode()
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("pr", "folder", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    p.require(
        not args.output.exists() and torch.cuda.get_device_capability() == (12, 1),
        "Use GB10 and a new file",
    )
    doc = json.loads((args.folder / "capture.json").read_bytes())
    p.require(
        doc["verified"] == p.digest({k: v for k, v in doc.items() if k != "verified"}),
        "Changed capture",
    )
    p.require(
        str(torch.__version__) == doc["torch"]
        and torch.cuda.get_device_name() == doc["gpu"],
        "Hardware mismatch",
    )
    raw, timed, layout = load(args.pr.resolve())
    report = {
        "capture": doc,
        "layout": layout,
        "interfaces": p.INTERFACES,
        "pr": p.FILES,
        "hub": p.HUB,
        "dao": p.DAO,
        "collector": p.sha(Path(__file__)),
        "rows": [],
    }
    for name, case in doc["cases"].items():
        for slot, meta in enumerate(case["layers"]):
            if "tensors" not in meta:
                p.require(
                    meta["phase"] == "prefill" and meta["different_mask"] > 0,
                    "Missing record",
                )
                continue
            batch = load_file(
                args.folder / name / f"{slot}.safetensors", device="cuda:0"
            )
            expected = meta["tensors"]
            p.require(
                {k: run.fingerprint(v) for k, v in batch.items()} == expected,
                "Changed inputs",
            )
            row = evaluate(batch, meta["phase"] == "prefill", raw, timed)
            p.require(
                {k: run.fingerprint(v) for k, v in batch.items()} == expected,
                "Modified inputs",
            )
            row.update(case=name, slot=slot)
            report["rows"].append(row)
            print(
                name,
                slot,
                row["count"],
                [v["mismatches"] for v in row["trials"].values()],
                flush=True,
            )
    report["verified"] = p.digest(report)
    run.save(args.output, report)


if __name__ == "__main__":
    main()
