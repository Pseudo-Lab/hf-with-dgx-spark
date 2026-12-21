"""Extend the inert app comparison with the same-file maintenance outcomes."""

import base64
from pathlib import Path

import audit
import audit_handoff
import handoff
import tasks


def include(data, root: Path, source: Path, standalone: bool):
    repaired = audit_handoff.summarize(root, source)
    audit.check(
        repaired == audit.load(root / "summary.json"),
        "Check maintenance evidence first",
    )

    def add(path, mime):
        if not standalone:
            return "gb10-01/product-updates/" + path
        return (
            "data:"
            + mime
            + ";base64,"
            + base64.b64encode((root / path).read_bytes()).decode("ascii")
        )

    audit.check(
        audit_handoff.replay_csv(repaired) == (root / "replays.csv").read_bytes(),
        "Missing or stale replay table",
    )
    data["repeatCsv"] = add("replays.csv", "text/csv;charset=utf-8")
    import button_check

    details = source / "button-check.json"
    button_check.validate(source, details)
    data["byName"] = {}
    for rec in audit.load(details):
        params = rec["source"]
        key = "/".join((params["arm"], params["case"], str(params["turn"])))
        title = "button/" + key + "/"
        data["byName"][key] = {
            "total": len(rec["passed"]),
            "passed": sum(rec["passed"].values()),
            "failures": list(rec["failures"]),
            "lookups": rec["lookups"],
        }
        for form in ("mobile", "desktop"):
            path = button_check.location(source, params) / (form + ".png")
            url = "gb10-01/products/" + path.relative_to(source).as_posix()
            if standalone:
                url = "data:image/png;base64," + base64.b64encode(
                    path.read_bytes()
                ).decode("ascii")
            data["images"][title + form] = url
    audit.check(
        audit_handoff.bf16_csv(source, root) == (root / "bf16-pairs.csv").read_bytes(),
        "Changed BF16 paired ledger",
    )
    data["pairedCsv"] = add("bf16-pairs.csv", "text/csv;charset=utf-8")
    import precision

    evidence = root / "precision"
    precision.validate(source, root, evidence)
    digits = precision.variants(source)
    table = {
        arm: {release: {} for release in precision.LABELS} for arm in precision.ARMS
    }
    for item in audit.load(evidence / "measurements.json"):
        arm, release, p = item["arm"], item["stage"], item["digits"]
        record = item["result"]
        table[arm][release][p] = {
            moment: record[moment + "_check"] for moment in ("entered", "reloaded")
        }
        if record["image"]:
            data["images"]["clock/" + arm + "/" + release] = add(
                f"precision/{arm}-{release}.png", "image/png"
            )
    data["precision"] = {
        "seconds": {p: [x[2] for x in entries] for p, entries in digits.items()},
        "observations": table,
    }
    data["updates"] = repaired
    data["issues"] = handoff.SPEC
    for label in ("before", *repaired["arms"]):
        for c in tasks.CASES:
            key = label + "/" + c
            site = key + "/" if label == "before" else key + "/browser/"
            quality = (
                repaired["before"][c]
                if label == "before"
                else repaired["arms"][label]["cases"][c]["quality"]
            )
            if quality["document"] is None:
                continue
            for view in ("desktop", "mobile"):
                data["images"]["update/" + key + "/" + view] = add(
                    site + view + ".png", "image/png"
                )
            if label != "before":
                data["sources"]["update/" + key] = add(
                    key + "/response.txt", "text/plain;charset=utf-8"
                )
