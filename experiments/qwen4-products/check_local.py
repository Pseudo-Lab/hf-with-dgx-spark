"""Check recorded local-file interactions independently from the product score."""

import json
import re
from pathlib import Path

import audit
import tasks


def verify(root: Path, summary):
    rows = json.loads((root / "direct.json").read_bytes())
    wanted = [(k, c) for k in audit.ARMS for c in tasks.CASES]
    audit.check([(e["arm"], e["case"]) for e in rows] == wanted, "Missing local check")
    for row in rows:
        item = summary["arms"][row["arm"]]
        final = item["cases"][row["case"]][-1]
        audit.check(
            row["document"] == final["document"] and row["turn"] == final["turn"],
            "Incorrect local file",
        )
        if not final["complete"]:
            audit.check(
                set(row) == {"arm", "case", "turn", "document"}, "Missing HTML credited"
            )
            continue
        audit.check(row["chrome"] == final["chrome"], "Different Chrome")
        for s in ("mobile", "persist", "names", "day"):
            trial = row[s]
            audit.check(
                (trial["stage"] == "complete") == (trial["failure"] is None),
                "Inconsistent local result",
            )
            for v in (trial["stage"], trial["failure"]):
                audit.check(
                    v is None or re.fullmatch("[a-z0-9-]+", v), "Unknown reason"
                )
        mobile = row["mobile"]
        if mobile["buttons"] is None:
            audit.check(mobile["failure"] is not None, "No controls")
        else:
            audit.check(
                len(mobile["buttons"]) == 3
                and all(
                    all(
                        type(b[k]) is int and b[k] >= 0
                        for k in ("width", "height", "lines")
                    )
                    and all(type(b[k]) is bool for k in ("fullyVisible", "scrollable"))
                    for b in mobile["buttons"]
                ),
                "Incorrect mobile sample",
            )
    trace = next(r for r in rows if r["arm"] == "channel4" and r["case"] == "trip")
    if root.resolve() == audit.FOLDER.resolve() or any(root.glob("local-*")):
        verify_diagnostics(root, trace)
    return len(rows)


def verify_diagnostics(root, trace):
    """Validate the published traces without changing the first reported outcome."""
    audit.check(
        trace["persist"] == {"stage": "persist", "failure": "row-list"},
        "Unexpected original result",
    )
    audit.check(
        audit.sha(root / "local-spot.txt")
        == "dc0c06ef0f1edfa3252b8c37e0a298f66c73e2327c4ef29db68986de7cd8e0d9",
        "Original trace changed",
    )
    ok = {"rows": 3, "match": True, "stored": 3, "stored_match": True}
    modes = ("file", "web", "pause")
    for label, digest in (
        ("origin", "c91117e3cd812cdba2ffd3310622a630ac2c7ec2504469b6504dbfecbc8df88f"),
        ("plain", "15b268b53c04dff86880e3b64a3f5576a454d826bf54d57f0b68bc98c9acd834"),
    ):
        path = root / ("local-" + label + ".json")
        audit.check(audit.sha(path) == digest, "First reload trace changed")
        d = audit.load(path)
        audit.check(
            d["document"] == trace["document"] and len(d["trials"]) == 24,
            "Wrong diagnostic inputs",
        )
        for i, t in enumerate(d["trials"]):
            n, j = divmod(i, 3)
            audit.check(
                t
                == {
                    "round": n,
                    "mode": modes[(n + j) % 3],
                    "chrome": trace["chrome"],
                    "before": ok if label == "origin" else None,
                    "after": ok,
                    "issues": [],
                },
                "Wrong first reload result",
            )


if __name__ == "__main__":
    import button_check

    button_check.validate(audit.FOLDER, audit.FOLDER / "button-check.json")
    print(
        "Checked",
        verify(audit.FOLDER, audit.load(audit.FOLDER / "summary.json")),
        "local deliveries.",
    )
