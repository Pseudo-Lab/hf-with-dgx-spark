"""Bind the offline queue view to 2,700 validated integer timing traces."""

import argparse
import json

import evidence as ev
import queue_ahead_check as queue

TARGET = queue.OUT.parents[1] / "queue-ahead.html"
START = '<script id="times" type="application/json">'
END = "</script>"


def records(raw, summary):
    out = {}
    for i, (win, run) in enumerate(zip(queue.ORDER, raw["runs"], strict=True)):
        reverse = i >= 3
        ev.check(run["window"] == win and run["reverse"] is reverse, "Wrong order")
        rows = out.setdefault(str(win), [])
        for key, n in (("kmmlu", 250), ("math", 200)):
            task = run["tasks"][key]
            items = task["items"]
            ev.check(
                len(items) == n and all(x["tokens"] >= 2 for x in items),
                "Unexpected queue size or one-token response",
            )
            queue.check_events(items, win, task["total_ns"])
            for x in items:
                times = [x[k] for k in ("first_ns", "second_ns", "last_ns")]
                ev.check(
                    all(type(t) is int and 0 < t < 2**53 for t in times),
                    "Invalid integer duration",
                )
                rows.append(times)
    for key, rows in out.items():
        for i, label in enumerate(["first", "second", "last", "gap"]):
            seq = [t[i] if i != 3 else t[1] - t[0] for t in rows]
            for p in [50, 95]:
                expected = summary[key][f"{label}_p{p}_ms"]
                ev.check(
                    queue.percentile(seq, p / 100) / 1e6 == expected,
                    "Stale queue percentile",
                )
    return out


def render(source, rows):
    ev.check(source.count(START) == 1, "Missing duration data block")
    before, rest = source.split(START)
    ev.check(END in rest, "Unclosed duration data block")
    _, after = rest.split(END, 1)
    return (
        before
        + START
        + "\n"
        + json.dumps(rows, separators=(",", ":"))
        + "\n"
        + END
        + after
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    rows = records(
        ev.read(queue.OUT / "channel4.json"), ev.read(queue.OUT / "summary.json")
    )
    view = render(TARGET.read_text(), rows)
    if args.write:
        TARGET.write_text(view)
    ev.check(view == TARGET.read_text(), "Rebuild the offline queue view")
    print("Verified", sum(map(len, rows.values())), "queue records")


if __name__ == "__main__":
    main()
