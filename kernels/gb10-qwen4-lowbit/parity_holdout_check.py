"""Regrade the paired parity checkpoints on the existing 450-question panel."""

import argparse
import csv
import io
import json
from pathlib import Path

import answer_effects
import evidence as ev
import final_summary
import holdout
import paired
import parity_inventory as inv
import parity_model_check as model

OTHERS = ("reference", "channel-4", "coupled-4")
CONTRASTS = (("reference", inv.BASE), *((k, inv.CODED) for k in (*OTHERS, inv.BASE)))


def summary(panel, seconds, *, repeats=paired.REPEATS, pairs=CONTRASTS):
    contrasts = paired.compare_pairs(panel, pairs, repeats)
    changes = []
    for a, b in pairs:
        for task in holdout.LIMITS:
            rows = answer_effects.compare(
                [r for r in panel[a] if r["task"] == task],
                [r for r in panel[b] if r["task"] == task],
            )
            (result,) = [
                row
                for row in contrasts
                if row["baseline"] == a
                and row["candidate"] == b
                and row["metric"] == task
            ]
            ev.check(
                all(rows[k] == result[k] for k in ("n", "lost", "gained")),
                "Grade mismatch",
            )
            changes.append(dict(baseline=a, candidate=b, **rows))
    table = []
    for k, entries in panel.items():
        for task in (*holdout.LIMITS, "all"):
            chosen = [
                (r, t)
                for r, t in zip(entries, seconds[k], strict=True)
                if task in ("all", r["task"])
            ]
            n = len(chosen)
            first = [r for r in panel["reference"] if task in ("all", r["task"])]
            elapsed = sum(t for r, t in chosen)
            tokens = sum(r["length"] for r, t in chosen)
            before = [(r, x) for (r, _), x in zip(chosen, first, strict=True)]
            table.append(
                {
                    "profile": k,
                    "task": task,
                    "n": n,
                    "correct": sum(r["correct"] for r, _ in chosen),
                    "gained": sum(r["correct"] and not x["correct"] for r, x in before),
                    "lost": sum(x["correct"] and not r["correct"] for r, x in before),
                    "exact_output": sum(
                        r["output_sha256"] == x["output_sha256"] for r, x in before
                    ),
                    "exact_logits": sum(
                        r["logits_sha256"] == x["logits_sha256"] for r, x in before
                    ),
                    "finished": sum(r["eos"] for r, _ in chosen),
                    "tokens": tokens,
                    "elapsed_s": elapsed,
                    "tokens_per_s": tokens / elapsed,
                }
            )
    report = {
        "changes": changes,
        "tests": contrasts,
        "sample": {"draws": repeats, "seed": paired.SEED},
    }
    return table, report


def report(folder, records, previous, *, git, write=False, regrade=None):
    base = ev.read(previous / "reference.json")
    panel = {}
    seconds = {}
    for k in (*OTHERS, *inv.NAMES):
        new = k in inv.NAMES
        data = ev.read((folder / "answers450" if new else previous) / (k + ".json"))
        control = ev.read((folder if new else records) / (k + ".json"))
        ev.check(
            data["profile"] == k and data["protocol"] == base["protocol"],
            "Changed evaluation",
        )
        final_summary.audit(data, base, control, git)
        if new:
            ev.check(
                data["engine"] == "classic"
                and data["cache"] is True
                and data["build"] == control["build"],
                "Unmatched full-model build or engine",
            )
            if regrade is not None:
                final_summary.regrade(*regrade, data)
        panel[k] = data["results"]
        seconds[k] = data["seconds"]
    values, detail = summary(panel, seconds)
    return save(folder, values, detail, write)


def save(folder, values, detail, write):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(values[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(values)
    for name, body in (
        ("grade.csv", stream.getvalue()),
        ("changes.json", json.dumps(detail, indent=2, allow_nan=False) + "\n"),
    ):
        path = folder / "answers450" / name
        if write:
            path.write_text(body)
        ev.check(path.read_bytes() == body.encode(), "Stale answer table " + name)
    return stream.getvalue()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=model.OUT)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--previous", type=Path, default=final_summary.DEST)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--regrade", type=Path, nargs=2, metavar=("ROOT", "PRIVATE"))
    a = p.parse_args()
    print(
        report(
            a.folder, a.records, a.previous, git=a.git, write=a.write, regrade=a.regrade
        ),
        end="",
    )
