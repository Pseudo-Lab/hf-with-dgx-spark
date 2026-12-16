"""Check W3 public panel IDs, scores, cache bytes, proposals and reversal timings."""

import argparse
import json
from pathlib import Path

import evidence as ev
import greedy_check
import public_panel as panel
import retrieval_check
import search_check
import w3_check as w3

OUT = w3.OUT
# Preserve the letters from w3_check. D and C have the same MTP7 draft.
ORDER = "DCCD"
SOURCES = w3.SOURCES | {
    "w3_public_run.py",
    "w3_public_check.py",
    "public_suite.py",
    "public_local.py",
    "public_panel.py",
    "matchup.py",
    "community_summary.py",
    "quick_suite.py",
}
COLUMNS = (
    "tag",
    "ids_sha256",
    "output_sha256",
    "output_tokens",
    "stop",
    "checked",
    "drafted",
    "matched",
    "single_steps",
)


def controls(folder, records, git):
    model, natural, original = w3.prior(
        folder / "h16-answers", folder / "parity-model", records, git
    )
    trial = ev.read(folder / "w3-mma" / "crossover.json")
    table = w3.verify(trial, model, natural, original, git)
    ev.check(
        table.encode() == (folder / "w3-mma" / "summary.csv").read_bytes(),
        "Stale fixed results",
    )
    stock = ev.read(folder / "public-reference.json")
    ev.check(
        stock["verified"]
        == ev.fingerprint({k: v for k, v in stock.items() if k != "verified"})
        and stock["traces_sha256"]
        == ev.fingerprint(ev.read(records / "reference.json")["traces"]),
        "Wrong public baseline",
    )
    return model, trial, stock


def crosscheck(first, timed):
    ev.check(len(first) == len(timed) == 24, "Missing requests")
    for a, b in zip(first, timed, strict=True):
        ev.sha(a["logits"])
        ev.check(
            all(a[k] == b[k] for k in COLUMNS),
            "Different IDs or draft decisions between passes",
        )
        ev.cache_size(a["state"], b["prompt_tokens"] + a["output_tokens"] - 1)
    return w3.core.proposals.proposals(first, 7, mtp_auto=True)


def partial(runs, model, trial, stock):
    for i, (key, row) in enumerate(zip(ORDER[: len(runs)], runs, strict=True)):
        ev.check(row["index"] == i and row["method"] == key, "Wrong public order")
        w3.setup(row)
        ev.check(
            row["storage"] == w3.core.layout(model, True)
            and row["traces"] == ev.fingerprint(model["traces"])
            and row["prefill_bytes"] == greedy_check.RESIDENT,
            "Changed W3 placement or traces",
        )
        if i < 2:
            ev.check(
                row["weights"] == trial["runs"][i]["weights"], "Changed input to MMA"
            )
            ev.check(
                row["full"] == runs[0]["full"],
                "Different scores, cache or choices on the public panel",
            )
        else:
            ev.check(not ({"weights", "full"} & row.keys()), "Unexpected score replay")
        panel.scores(stock["public"], [row["public"]])
        crosscheck(runs[0]["full"], row["public"]["samples"])


def verify(data, model, trial, stock, git):
    retrieval_check.provenance(data, model, SOURCES, git, builds=w3.core.BUILDS)
    runs = data["runs"]
    ev.check(
        len({b["kernel"]["commit"] for b in data["build"].values()}) == 1
        and len(runs) == len(ORDER)
        and data["fixed"] == trial["verified"]
        and data["cache"] == model["cache"]["sha256"]
        and data["baseline"] == stock["verified"],
        "Unpaired W3 public trial",
    )
    partial(runs, model, trial, stock)
    first = runs[0]["full"]
    result = {
        "verification": {
            "requests": len(first),
            "positions": sum(x["output_tokens"] for x in first),
            "logits": sum(x["output_tokens"] * ev.V for x in first),
            "cache_elements": sum(
                v["elements"] for x in first for v in x["state"].values()
            ),
            "proposals": crosscheck(first, runs[0]["public"]["samples"]),
            "proof_sha256": ev.fingerprint(first),
        },
        "individual": [search_check.aggregate(r["public"]["samples"]) for r in runs],
    }
    samples = {}
    for name, key in (("triton", "D"), ("rust", "C")):
        samples[key], result[name] = panel.scores(
            stock["public"], [r["public"] for r in runs if r["method"] == key]
        )
    result["end_to_end_ratio"] = panel.contrasts(samples["C"], samples["D"])
    result["decode_ratio"] = panel.contrasts(
        samples["C"],
        samples["D"],
        metric=lambda rows: search_check.aggregate(rows)["decode_tok_s"],
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=OUT)
    p.add_argument("--panel", type=Path, default=OUT.parent)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    data = verify(
        ev.read(a.folder / "public.json"), *controls(a.panel, a.records, a.git), a.git
    )
    body = json.dumps(data, indent=2, allow_nan=False) + "\n"
    path = a.folder / "public-summary.json"
    if a.write:
        path.write_text(body)
    ev.check(path.read_bytes() == body.encode(), "Stale W3 public summary")
    print(
        "Verified W3 scores and state, 24 prompts, 96 timings",
        data["verification"]["logits"],
    )


if __name__ == "__main__":
    main()
