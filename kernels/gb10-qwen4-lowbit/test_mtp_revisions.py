"""A replay with identical proposal events must have no measured difference."""

import copy
import sys
from pathlib import Path

import evidence as ev
import mtp_revisions_check as check


def main(folder):
    d = ev.read(folder / "short.json")
    arms = []
    for i, rev in enumerate(check.ORDER):
        arm = copy.deepcopy(d["rounds"][1 if i < 2 else 2])
        arm["verified"] = copy.deepcopy(d["rounds"][1]["verified"])
        arm.update(
            mode=check.MODE,
            revision=rev,
            capture=check.w.capture(check.MODE),
            factor_bytes=30 * 2 * 16 * 32 * 260 * 4,
        )
        for item in arm["verified"] + arm["runs"]:
            item["attention"]["mixer"] = {}
        arms.append(arm)
    history = {
        row["index"]: (row["events"], row["series_blocks"]) for row in arms[0]["runs"]
    }

    def run():
        return check.compare(
            arms, tuple(check.w.ctx.BANDS["short"]), d["proof"], history
        )

    rows = run()
    assert all(row["same_events"] for row in rows)
    totals = check.aggregate(rows)
    assert totals[check.REVS[0]] == totals[check.REVS[1]]
    for ref, key, change in (
        (arms[1], "revision", check.REVS[0]),
        (arms[3]["verified"][0], "proof", "0" * 64),
        (arms[3]["runs"][0], "events", []),
        (arms[2], "factor_bytes", 0),
    ):
        old = ref[key]
        ref[key] = change
        try:
            run()
        except ValueError:
            pass
        else:
            raise AssertionError(key)
        ref[key] = old


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else check.OUT.parent / "staged-gate")
