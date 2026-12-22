"""Keep the historical stock run, and pair it with an isolated, unchanged repeat."""

import argparse
import json
from pathlib import Path

import accelerated_summary as acc
import evidence as ev
import matchup
import quick_suite


def reconcile(early, repeat, control, git):
    for doc in (early, repeat):
        acc.original_public(doc, control, git)
    ev.check(early["sources"] == repeat["sources"], "Different benchmark drivers")
    ev.check(early["verified"] != repeat["verified"], "Expected a separate measurement")
    a = early["public"]
    b = repeat["public"]
    acc.compare_public(b, a, True)
    quick_suite.compare(repeat["quick"], early["quick"])
    return {
        "first": early["verified"],
        "isolated": repeat["verified"],
        "public": matchup.compare_rows(a, b),
        "quick": acc.community.quick(repeat["quick"]),
        "isolated_over_first": matchup.paired(b, a),
    }


def report(root, repeat, git):
    data = matchup.collect(git=git)
    early = ev.read(root / "public-reference.json")
    fresh = ev.read(repeat)
    result = reconcile(early, fresh, ev.read(ev.OUT / "reference.json"), git)
    matched = {}
    for label, item in sorted(data["modes"].items()):
        if item["kind"] != "original" or label == matchup.STOCK:
            continue
        doc = ev.read(root / item["file"])
        acc.compare_public(doc["public"], fresh["public"], True)
        if "quick" in doc:
            quick_suite.compare(doc["quick"], fresh["quick"])
        matched[label] = matchup.paired(doc["public"], fresh["public"])
    ev.check(
        {matchup.KREW + "lossless-plus/" + s for s in ("plain", "mtp2", "dfauto")}
        <= matched.keys(),
        "Incomplete comparison",
    )
    result["against_isolated"] = matched
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "record", nargs="?", type=Path, default=matchup.ROOT / "public-isolated.json"
    )
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    doc = report(matchup.ROOT, a.record, a.git)
    summary = a.record.parent / "public-repeat.json"
    body = json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if a.write:
        summary.write_text(body)
    ev.check(summary.read_bytes() == body.encode(), "Stale repeat report")
    print("Isolated stock", doc["public"]["decode"], doc["public"]["wall"])
    for name, tm in doc["against_isolated"].items():
        print(name, tm["decode_tok_s"]["median"], tm["e2e_tok_s"]["median"])


if __name__ == "__main__":
    main()
