"""After-the-fact comparison on the same GPUwerk text IDs and 512-token budget.

The primary accuracy evidence remains the 450-question panel. Different
weights and accepted drafts preclude attributing this gap to a kernel.
The dedicated record checks run separately in verify.py.
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import draft_public_check as draft
import draft_public_gap as gap
import evidence as ev
import expert_cache_check as cache
import public_panel as panel


def read_runs(root, name, base):
    records = [ev.read(root / name / (arm + ".json")) for arm in cache.ARMS]
    rows = []
    for arm, record in zip(cache.ARMS, records, strict=True):
        panel.fingerprint(record)
        ev.check(
            record["profile"] == name
            and record["mode"] == arm
            and record["baseline"] == draft.STOCK
            and record["run"]["key"] == "B"
            and record["run"]["method"] == "mtp"
            and record["run"]["policy"] == draft.config("B"),
            "Wrong public run",
        )
        draft.validate_proof(record["proof"], base, False)
        run = record["run"]
        rendered, _ = draft.rates(run, base, record["proof"])
        panel.matchup.compare_rows(base, rendered)
        for row, t in zip(rendered["samples"], run["timed"], strict=True):
            row.update(rounds=len(t["events"]), matched=sum(x[2] for x in t["events"]))
            ev.check(
                row["rounds"] + row["matched"] in (510, 511), "Unexpected last step"
            )
            rows.append(row)
    cache.pair(*records)
    return rows


def pairs(arms):
    # The peer ran once. Pair one sample per tag for token equality, not timing.
    for key, rows in arms.items():
        ev.check(
            len(rows) == (24 if key == "hibana" else 48), "Wrong number of repeats"
        )
        panel.prompts(rows)
        if len(rows) == 48:
            for a, b in zip(rows[:24], rows[24:], strict=True):
                ev.check(
                    a["output_sha256"] == b["output_sha256"]
                    and a["rounds"] == b["rounds"]
                    and a["matched"] == b["matched"],
                    "Inconsistent repeated output or rounds",
                )
    contrasts = {}
    for x, y in combinations(arms, 2):
        left, right = arms[x], arms[y]
        same = 0
        for a, b in zip(left[:24], right[:24], strict=True):
            ev.check(all(a[k] == b[k] for k in panel.matchup.IDS), "Different prompts")
            ev.sha(a["output_sha256"])
            ev.sha(b["output_sha256"])
            same += a["output_sha256"] == b["output_sha256"]
        contrasts[f"{x}/{y}"] = {**gap.compare(left, right), "same_outputs_24": same}
    return contrasts


def calculate(root, folder):
    ref = ev.read(root / "public-reference.json")
    panel.fingerprint(ref)
    ev.check(ref["verified"] == draft.STOCK, "Unexpected baseline")
    base = ref["public"]
    saved = ev.read(root / "draft-public/channel4.json")
    panel.fingerprint(saved)
    draft.validate_proof(saved["proof"], base, False)
    arms = {k: read_runs(folder, k, base) for k in cache.model.PROFILES}
    arms["channel4"] = gap.local(saved, base)["B"]
    arms["hibana"] = gap.peer(root / "community/hibana-fast-12.json", base)
    return {
        "rows": {k: gap.groups(v) for k, v in arms.items()},
        "contrasts": pairs(arms),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=cache.OUT)
    p.add_argument("--inputs", type=Path, default=panel.ROOT)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    d = calculate(a.inputs, a.folder)
    raw = json.dumps(d, sort_keys=True, indent=2, allow_nan=False) + "\n"
    target = a.folder / "gap.json"
    if a.write:
        target.write_text(raw, encoding="utf-8")
    ev.check(target.read_bytes() == raw.encode(), "Changed expert comparison")
    for key, value in d["rows"].items():
        print(key, value["total"])
