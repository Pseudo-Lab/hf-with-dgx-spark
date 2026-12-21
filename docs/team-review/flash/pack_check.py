"""Check original compilation separately from the two PackGQA alternatives."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import flash_check as base
import flash_plan as p
import heldout as h
import pack_repeat as run

require = p.require
HERE = Path(__file__).resolve().parent
POSITIONS = (2, 3, 5, 6, 14, 28, 34, 40)
FAILURE = "cute.copy predicate ((8),(1)) vs (1,(1))"


def cases(docs):
    require(set(docs) == set(run.ARMS), "Missing control run")
    by_arm = {key: [row["case"] for row in doc["rows"]] for key, doc in docs.items()}
    require(
        len(by_arm["stock"]) == 36 and len(by_arm["probe"]) == 8, "Coverage changed"
    )
    earlier, later = iter(by_arm["stock"]), iter(by_arm["probe"])
    full = [next(later if i in POSITIONS else earlier) for i in range(1, 45)]
    h.verify_cases(full)
    for arm, records in by_arm.items():
        require(
            p.digest(records) == p.digest(run.partition(full, arm)),
            "Missing, reordered or mislabeled cases",
        )
    return full


def header(docs):
    base_fields = {
        "pr_sources": h.FILES,
        "interfaces": p.INTERFACES,
        "torch": "2.14.1+cu130",
        "cuda": "13.0",
        "gpu": "NVIDIA GB10",
        "dao": p.DAO,
        "hf": p.HUB,
        "depth": p.DEPTH,
        "sources": {k: p.sha(HERE / k) for k in ("flash_plan.py", "flash_run.py")},
    }
    for arm, doc in docs.items():
        require(
            p.digest({k: v for k, v in doc.items() if k != "verified"})
            == doc["verified"],
            "Measurement digest mismatch",
        )
        expected = {**base_fields, "retry": run.stamp(arm)}
        observed = {k: v for k, v in doc.items() if k not in {"rows", "verified"}}
        require(
            p.digest(expected) == p.digest(observed), "Environment or source changed"
        )


def one(doc, selected):
    def confirm(data):
        require(p.digest(data) == p.digest(selected), "Different subset")
        return data

    with patch.object(p, "verify_cases", confirm):
        summary = base.summarize(doc)

    passed = []
    for row in summary["rows"]:
        timing = row["timing"]
        exact = all(
            row["methods"][name][k] == len(h.SEEDS)
            for name in timing["mean_us"]
            for k in ("same", "same_native", "same_lse")
        )
        faster = all(
            min(timing[k]["halves"]) > 1 for k in ("hf_to_64", "row_128_to_64")
        )
        row.update(exact=exact, faster=faster)
        if exact and faster:
            passed.append(row["id"])
    summary["passed"] = passed
    return summary


def compare(probe, unpacked, ported):
    keys = ("no_lse", "native", "lse")

    def counts():
        return {k: 0 for k in (*keys, "all", "samples")}

    every, public, dao = counts(), counts(), counts()
    combinations = 0
    details = []
    for original, off, fix in zip(probe, unpacked, ported, strict=True):
        case = original["case"]
        allowed = {
            k
            for k, v in h.methods(case).items()
            if k != "dao_full" and v["bytes"] <= p.BUDGET
        }
        require(
            len(original["proof"]) == 1 and "timing" not in original,
            "Expected compilation probe only",
        )
        item = original["proof"][0]
        require(
            item["seed"] == h.SEEDS[0] and item["qkv"] == off["proof"][0]["qkv"],
            "Changed compile input",
        )
        require(
            item["methods"] == dict.fromkeys(allowed, FAILURE),
            "Reassess successes or other compiler diagnostics",
        )
        combinations += len(allowed)
        current = counts()
        for left, right in zip(off["proof"], fix["proof"], strict=True):
            for k in ("seed", "qkv", "fp64"):
                require(left[k] == right[k], "Changed control or input")
            for name, a in left["methods"].items():
                b = right["methods"][name]
                equal = {k: a[k] == b[k] for k in keys}
                targets = [dao] if name == "dao_full" else [every]
                if name == "hf_stock":
                    targets.extend([public, current])
                for dest in targets:
                    dest["samples"] += 1
                    for field, same in equal.items():
                        dest[field] += int(same)
                    dest["all"] += int(all(equal.values()))
        details.append({"id": case["id"], "public": current, "blocked": len(allowed)})
    require(
        combinations == 45
        and every["samples"] == 225
        and public["samples"] == 40
        and dao["samples"] == dao["all"] == 40,
        "Wrong scope or changed independent control",
    )
    return {
        "hf_calls_rejected": combinations,
        "all_hf": every,
        "public_hf": public,
        "dao": dao,
        "rows": details,
    }


def summary(docs):
    full = cases(docs)
    header(docs)
    result = {}
    with h.scope(full):
        for arm, n in (("stock", 1250), ("unpacked", 265), ("ported", 265)):
            rec = one(docs[arm], run.partition(full, arm))
            require(
                rec["all"]["trials"] == n
                and rec["cases"] * 5 * 8 == n + 5 * rec["skipped"],
                "Budget changed",
            )
            result[arm] = rec
    controls = compare(
        *(docs[name]["rows"] for name in ("probe", "unpacked", "ported"))
    )
    controls["source"] = docs["probe"]["verified"]
    result["cross"] = controls
    return result


def load(folder):
    return {k: json.loads((folder / (k + ".json")).read_bytes()) for k in run.ARMS}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=HERE)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = summary(load(args.folder))
    target = args.folder / "pack-summary.json"
    if args.write:
        target.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    require(
        p.digest(data) == p.digest(json.loads(target.read_bytes())), "Outdated summary"
    )
    print(
        "rejected",
        data["cross"]["hf_calls_rejected"],
        "HF cross check",
        data["cross"]["public_hf"],
    )
    for name in ("stock", "unpacked", "ported"):
        row = data[name]
        print(name, row["all"]["trials"], len(row["passed"]), "/", row["cases"])


if __name__ == "__main__":
    main()
