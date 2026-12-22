"""Verify DFlux commit-length sensitivity from the published measurement ledger."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import dflux_check as duo
import dflux_decision as decision
import evidence as ev
import retrieval_check
import search_check

SOURCE = decision.SOURCE | {"dflux_window_check.py", "dflux_window_run.py"}
OUT = duo.OUT.parent / "dflux-window"
SIZE = {"hidden": 10240, "fc": 2048, "key": 5120, "value": 5120, "guess": 7, "prob": 7}
FIELDS = tuple(SIZE)


def lengths(events):
    duo.schedule(events, "C")
    return [1] + [m + 1 for _, m in events[:-1]]


def windows(rows, n=duo.N):
    ev.check(len(rows) == n - 2, "Missing positions")
    result = []
    for i, (run, data) in enumerate(rows):
        raw = bytes.fromhex(data)
        ev.check(
            type(run) is int
            and 0 <= run <= min(n - 2 - i, 7)
            and len(raw) == 28
            and raw.hex() == data,
            "Changed match length or probability encoding",
        )
        prob = struct.unpack("<7f", raw)
        ev.check(all(0 <= x <= 1 for x in prob), "Bad confidence")
        result.append((prob, run))
    return result


def evidence(item, sig):
    h = item["hashes"]
    ev.check(
        tuple(sorted(h)) == tuple(sorted(SIZE)) and item["target"] == sig,
        "Different target or missing tensors",
    )
    for x in h.values():
        ev.sha(x)
    return h


def survey(c, prior, arm, sig):
    item = c["survey"]
    h = evidence(item, sig)
    ev.check(
        item["events"]
        == [[decision.probe(i, duo.N - 1 - i), 0] for i in range(duo.N - 2)],
        "Changed probe",
    )
    values = windows(item["rows"])
    raw = b"".join(bytes.fromhex(data) for _, data in item["rows"])
    ev.check(h["prob"] == hashlib.sha256(raw).hexdigest(), "Different one-step score")
    if arm == "A":
        ev.check(
            h["guess"] == prior["guesses"]
            and item["rows"] == [row[1:3] for row in prior["rows"]],
            "Missing prior DFlux survey",
        )
    return values


def compare(item, full, values, price):
    events = item["events"]
    sizes = lengths(events)
    index = 0
    anchors = []
    owner = []
    for n in sizes:
        index += n
        anchors.append(index - 1)
        owner.extend([n] * n)
    ev.check(
        index <= len(values) and set(item["comparison"]) == set(SIZE),
        "Invalid context extent",
    )
    out = {
        "schedule": duo.schedule(events, "C"),
        "matches_replay": decision.path(values, price) == events,
        "fields": {},
    }
    ev.check(type(out["matches_replay"]) is bool, "Invalid replay")
    for k, size in SIZE.items():
        ref, counts = item["comparison"][k]
        ev.sha(ref)
        source = sizes if k in ("guess", "prob") else owner
        ev.check(
            len(counts) == len(source)
            and all(type(x) is int and 0 <= x <= size for x in counts)
            and (ref == item["hashes"][k]) == (not any(counts)),
            "Inconsistent row deltas",
        )
        if len(counts) == len(values):
            ev.check(ref == full["hashes"][k], "Different survey tensor")
        if k == "prob":
            raw = b"".join(bytes.fromhex(full["rows"][i][1]) for i in anchors)
            ev.check(
                ref == hashlib.sha256(raw).hexdigest(), "Inconsistent anchor scores"
            )
        groups = {}
        for n, x in zip(source, counts, strict=True):
            g = groups.setdefault(str(n), [0, 0, 0])
            g[0] += 1
            g[1] += int(x > 0)
            g[2] += x
        out["fields"][k] = {
            "rows": len(counts),
            "changed": sum(x > 0 for x in counts),
            "elements": sum(counts),
            "by_width": groups,
        }
    return out


def proof(c, prior, arm, serial, name, prices):
    sig = decision.signature(serial, name)
    values = survey(c, prior, arm, sig)
    ev.check(set(c["proof"]) == set(map(str, prices)), "Incomplete qualification")
    output = {}
    for price, label in zip(prices, "AB", strict=True):
        item = c["proof"][str(price)]
        h = evidence(item, sig)
        if arm == "A":
            old = prior["proof"][label]
            ev.check(
                old["events"] == item["events"]
                and h["guess"] == old["candidate"]["ids"]
                and h["prob"] == old["candidate"]["confidence"],
                "Changed prior variable-width proposal",
            )
        output[str(price)] = compare(item, c["survey"], values, price)
    return output


def audit(d, folder, p, git):
    base, ctrl, sha, serial = duo.controls(folder, p, git)
    retrieval_check.provenance(d, base, SOURCE, git, builds=search_check.BUILDS)
    prior = ev.read(folder / "dflux-decision" / (p + ".json"))
    decision.audit(prior, folder, p, git)
    prices = {name: [8, c["prices"]["B"]] for name, c in prior["cases"].items()}
    runs = d["runs"]
    ev.check(
        d["capacity"] == 2048
        and d["profile"] == p
        and d["policy"] == duo.policy("C")
        and d["cache"] == sha == d["after"]
        and d["settings"] == duo.previous.settings(p)
        and d["options"] == duo.previous.options(p)
        and d["control"] == ev.fingerprint(ctrl["traces"])
        and d["serial"] == serial["verified"]
        and d["original"] == prior["original"]
        and d["decision"] == prior["verified"]
        and d["prices"] == prices
        and [d["prompts"][k] for k in duo.CASES] == list(duo.previous.IDS)
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1
        and len(runs) == len(decision.ORDER)
        and "".join(x["arm"] for x in runs) == decision.ORDER,
        "Wrong model, reference or timing order",
    )
    summaries = {}
    history = {}
    for i, u in enumerate(runs):
        a = u["arm"]
        b = a == "B"
        ev.check(
            u["control"] == d["control"]
            and set(u["cases"]) == set(duo.CASES)
            and all(
                duo.positive(u[k])
                for k in (
                    "allocated",
                    "setup_ns",
                    "peak",
                    "draft_bytes",
                    "paths",
                    "graphs",
                )
            )
            and u["draft_bytes"] == runs[0]["draft_bytes"] < u["allocated"] <= u["peak"]
            and u["graphs"] == u["paths"] == (1 if b else 8)
            and type(u["windows"]) is int
            and u["windows"] == int(b),
            "Incorrect graph or footprint",
        )
        if i < 2:
            summaries[a] = {
                "cases": {},
                "total_ns": [0, 0],
                "allocated": [],
                "setup_ns": [],
                "peak": [],
            }
            history[a] = u["cases"]
        s = summaries[a]
        for k in ("allocated", "setup_ns", "peak"):
            s[k].append(u[k])
        for name, c in u["cases"].items():
            target = serial["blocks"][name]["target"]
            if i < 2:
                s["cases"][name] = proof(
                    c, prior["cases"][name], a, serial, name, prices[name]
                )
            else:
                ev.check(not c["proof"] and "survey" not in c, "Repeated diagnostic")
            ev.check(
                set(c["timed"]) == set(map(str, prices[name])), "Missing timed cases"
            )
            for cost, t in c["timed"].items():
                item = history[a][name]["proof"][cost]
                ev.check(
                    t["events"] == ev.fingerprint(item["events"])
                    and t["cache"] == ev.fingerprint(target["cache"])
                    and t["output"] == target["output"]
                    and all(
                        duo.positive(t[k]) for k in ("first_ns", "last_ns", "total_ns")
                    )
                    and t["first_ns"] < t["last_ns"] <= t["total_ns"],
                    "Changed timing, schedule or cache",
                )
                s["total_ns"][i // 2] += t["total_ns"]
                row = s["cases"][name][cost]
                row.setdefault("ns", []).append(t["total_ns"])
    for s in summaries.values():
        s["rate"] = 8 * duo.N * 1e9 / sum(s["total_ns"])
    a, b = (summaries[k]["total_ns"] for k in "AB")
    return {
        "arms": summaries,
        "pct": 100 * (sum(a) / sum(b) - 1),
        "halves": [100 * (x / y - 1) for x, y in zip(a, b, strict=True)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=OUT)
    parser.add_argument("--inputs", type=Path, default=OUT.parent)
    parser.add_argument("--git", action="store_true")
    parser.add_argument("--write", action="store_true")
    a = parser.parse_args()
    result = {}
    builds = set()
    for p in duo.PROFILES:
        d = ev.read(a.folder / (p + ".json"))
        builds.add(ev.fingerprint(d["build"]))
        result[p] = audit(d, a.inputs, p, a.git)
        print(p, result[p]["pct"])
    ev.check(len(builds) == 1, "Different kernel packages")
    path_out = a.folder / "summary.json"
    body = json.dumps(result, allow_nan=False, indent=2, sort_keys=True) + "\n"
    if a.write:
        path_out.write_bytes(body.encode())
    ev.check(path_out.read_bytes() == body.encode(), "Changed summary")
