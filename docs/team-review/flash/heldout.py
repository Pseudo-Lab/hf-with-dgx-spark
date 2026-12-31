"""Preregistered followup + dense cases. Reuse the same flash_run and flash_check."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import flash_check as check
import flash_plan as p

HERE = Path(__file__).resolve().parent
require = p.require
SEEDS = [12113, 12641, 13127, 13619, 14207]
FILES = {
    "inputs/followup.json": "eb2192e04ebf71640109c60ce7b26e0b607f4ce76fce34cf2c830425746c87cf",
    "inputs/dense.json": "0e3c3507a3f6312fa47eeb30b998c6032211057603ffb8b79b20d00ae3b8c2ba",
    **{k: v for k, v in p.FILES.items() if k.endswith(".py")},
}
MANIFEST = "9b4d789760eb2c453d078b13adb0ed514c3087298c3ce8ea272ddb6e109cdfd7"
SOURCES = {
    "flash_check.py": "fc3d0768a7a4f1d0fe86ffef8c6f4c1b3e6b95d0fc72f79fc938805aa80e0b95",
    "flash_plan.py": "086429a876f08d6b40858fd72b8dedfc90fc5c5570ed28e59f107cb1622f603d",
    "flash_run.py": "bacbebaae27f7f76e7100f25869a241295c850f8e1a6fbe737eb1d73b7d06fcd",
}
BASE_METHODS = p.methods


def methods(c):
    d = c["shape"][-1]
    # Align every Q, K and V row to a multiple of sixteen elements.
    table = BASE_METHODS({**c, "shape": [max(64, d)]})
    for info in table.values():
        m, n = info["mn"]
        info["bytes"] = 2 * ((d + 15) // 16 * 16) * (m + 2 * n)
    return table


def verify_cases(cases):
    require(
        p.digest(cases) == MANIFEST and len(cases) == 44, "Expected both entire lists"
    )
    for c in cases:
        b, q, k, h, g, d, v = c["shape"]
        require(
            c["split"] == "holdout" and h % g == 0 and d == v and d % 8 == 0,
            "Wrong shape",
        )
        require(
            c["dtype"] in ("bf16", "fp16") and c["mask"] in ("dense", "causal"),
            "Changed input",
        )
        require(
            0 < b * q * k * h <= 120_000_000 and 0 < d <= 192,
            "Trial exceeds size limit",
        )
        width = 128 if d <= 64 else 64
        require(
            {"hf_stock", f"tile_128x{width}", f"tile_64x{width}"} <= set(c["methods"]),
            "Not in original study",
        )
    return cases


def select(pr):
    for name, pin in FILES.items():
        require(p.sha(pr / name) == pin, "Unexpected benchmark source")
    cases = []
    for stem in ("followup", "dense"):
        d = json.loads((pr / "inputs" / (stem + ".json")).read_bytes())
        require(d["seeds"] == SEEDS, "Wrong seeds")
        cases.extend(d["cases"])
    return verify_cases(cases)


def scope(cases):
    verify_cases(cases)
    for f, sha in SOURCES.items():
        require(p.sha(HERE / f) == sha, "Unexpected shared implementation")
    return patch.multiple(
        p,
        FILES=FILES,
        SEEDS=SEEDS,
        IDS=[c["id"] for c in cases],
        methods=methods,
        verify_cases=verify_cases,
        select=select,
    )


def summarize(doc):
    require(doc["extension"] == p.sha(Path(__file__)), "Wrong input adapter")
    cases = [r["case"] for r in doc["rows"]]
    with scope(cases):
        summary = check.summarize(doc)
    require(
        summary["all"]["trials"] == 1515 and summary["skipped"] == 49,
        "Capacity mismatch",
    )
    return summary


def full(inputs):
    import torch

    q, k, v, causal = inputs
    b, m, h, d = q.shape
    n, g = k.shape[1:3]
    require(h % g == 0 and k.shape == v.shape, "Unsupported reference")

    def kv(x):
        return x.transpose(1, 2).double().repeat_interleave(h // g, dim=1)

    # Compute every FP64 row, including empty rows in rectangular causal masks.
    kk = kv(k).transpose(-1, -2)
    vv = kv(v)
    out = torch.empty((b, m, h, d), device=q.device, dtype=torch.float64)
    lse = torch.empty((b, h, m), device=q.device, dtype=torch.float64)
    cols = torch.arange(n, device=q.device)
    for start in range(0, m, 128):
        end = min(m, start + 128)
        logits = q[:, start:end].transpose(1, 2).double() @ kk
        logits.mul_(d**-0.5)
        if causal:
            rows = torch.arange(start, end, device=q.device)
            logits.masked_fill_(cols[None, :] > rows[:, None] + n - m, -torch.inf)
        lse[:, :, start:end] = logits.logsumexp(-1)
        empty = max(0, min(end, m - n) - start) if causal else 0
        weights = logits.softmax(-1)
        if empty:
            weights[:, :, :empty].zero_()
        out[:, start:end] = (weights @ vv).transpose(1, 2)
    require(torch.isfinite(out).all().item(), "Invalid FP64 values")
    return out, lse


def errors(out, lse, reference, dtype):
    import torch

    want, norm = reference
    require(
        out.shape == want.shape and out.dtype == dtype and out.device == want.device,
        "Wrong output",
    )
    require(
        lse.dtype == torch.float32
        and lse.shape == norm.shape
        and lse.device == norm.device,
        "Wrong LSE",
    )
    masked = torch.isneginf(norm)
    require(torch.equal(torch.isneginf(lse), masked), "Missing or spurious empty row")
    if masked.any().item():
        require(
            torch.count_nonzero(out.transpose(1, 2)[masked]).item() == 0,
            "Nonzero masked output",
        )
    relative = ((out.double() - want).norm() / want.norm().clamp_min(1e-12)).item()
    diff = (lse.double() - norm).masked_fill_(masked, 0).abs().max().item()
    limit = 0.008 if dtype == torch.bfloat16 else 0.001
    require(0 <= relative < limit and 0 <= diff < 0.03, "Failed FP64 check")
    return {"relative_l2": relative, "max_lse_difference": diff}


def run(root, dest):
    import flash_run as runner

    cases = select(root)

    def write(path, doc):
        doc["extension"] = p.sha(Path(__file__))
        if "verified" in doc:
            doc["verified"] = p.digest(
                {k: v for k, v in doc.items() if k != "verified"}
            )
        save(path, doc)

    save = runner.save
    with (
        scope(cases),
        patch.multiple(runner, full=full, errors=errors, save=write),
        patch.object(sys, "argv", ["flash_run.py", str(root), str(dest)]),
    ):
        runner.main()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pr-directory", type=Path, help="Run on GB10 with the pinned PR"
    )
    parser.add_argument("--folder", type=Path, default=HERE)
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    path = a.folder / "heldout.json"
    report = a.folder / "heldout-summary.json"
    if a.pr_directory:
        require(
            a.write
            and not any(
                x.exists() for x in [path, report, path.with_suffix(".partial")]
            ),
            "Use an empty output directory with --write",
        )
        run(a.pr_directory, path)
    summary = summarize(json.loads(path.read_bytes()))
    if a.write:
        report.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    require(
        p.digest(summary) == p.digest(json.loads(report.read_bytes())), "Stale summary"
    )
    print(summary["cases"], summary["all"]["trials"], summary["timed_exact"])


if __name__ == "__main__":
    main()
