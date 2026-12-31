"""Preserve the failed direct-mapping trial. Never substitute its diagnostics for time."""

import argparse
import json

import evidence as ev
import expert_pages_check as pages

OUT = ev.OUT.parent / "expert-pages"
COMMIT = "ffb788ebf84f20ad4b37db3a79d7467ba9f79611"
FAILURE = "a56a9a5349580b3b40165bd8fd5481ed504bb0c6669b226fd99a137b134ce67e"
ARMS = {"retry": 5, "case-5": 5, "case-3": 3, "case-2": 2}


def differences(d, ref):
    result = [k for k in ("ids", "shape", "logits", "scores") if d[k] != ref[k]]
    result.extend(
        "cache." + k for k in ref["cache"] if d["cache"][k] != ref["cache"][k]
    )
    return result


def positions(records, bad, restored, truth):
    ev.check([q["index"] for q in records] == bad, "Missing page counts")
    words = total_pages = 0
    for r in records:
        i = r["index"]
        n = r["changed"]
        off = r["offset"]
        size = 1 << (29 if i % 2 else 30)
        ev.check(
            r["repeated"] == restored[i]
            and r["expected"] == truth[i]
            and 0 <= off < pages.PAGE
            and off % 8 == 0
            and 0
            <= r["min_page"]
            <= r["max_page"]
            < (size + off + pages.PAGE - 1) // pages.PAGE
            and 0 < r["pages"] <= r["max_page"] - r["min_page"] + 1
            and r["pages"] <= n <= r["pages"] * (pages.PAGE // 2)
            and 0 <= r["same_upper"] <= n
            and 0 <= r["same_lower"] <= n - r["same_upper"]
            and 0 <= r["actual_zero"] <= n
            and "preview" not in r,
            "Different restoration, count or unexpected raw data",
        )
        words += n
        total_pages += r["pages"]
    return words, total_pages


def diagnose(name, d, clean, ref, truth):
    slot = ARMS[name]
    failed = pages.ORDER[slot] == "C"
    ev.check(
        d["slot"] == slot
        and d["active"] is (name != "retry")
        and d["name"] == "256"
        and len(d["cases"]) == 1
        and len(d["probe"]) == (2 if failed and d["active"] else 0),
        "Changed replay protocol",
    )
    ev.sha(d["collector_sha256"])
    p = d["cases"][0]
    pages.model.old.scan.rows.proof(p, 256)
    expected = (
        [
            "logits",
            "scores",
            *[
                "cache." + k
                for k in ("conv", "recurrent", "keys", "values", "groups", "tail")
            ],
        ]
        if failed
        else []
    )
    ev.check(
        d["diff"] == differences(p, ref) == expected, "Different failure signature"
    )
    for trial in d["probe"]:
        ev.check(
            trial == {"diff": d["diff"], "proof": p, "cache": d["cache"]},
            "Nonrepeatable generation",
        )
    first = {}
    ev.check(d["cache"].keys() == p["cache"].keys(), "Missing cache")
    for k, cache in d["cache"].items():
        ev.check(len(cache) == p["cache"][k]["tensors"], "Missing cache tensor")
        for h in cache:
            ev.sha(h)
        unequal = [
            i
            for i, (v, w) in enumerate(zip(cache, clean["cache"][k], strict=True))
            if v != w
        ]
        ev.check(bool(unequal) == ("cache." + k in expected), "Different cache group")
        if unequal:
            first[k] = unequal[0]
    for h in d["matrices"]:
        ev.sha(h)
    bad = [
        i for i, (x, y) in enumerate(zip(d["matrices"], truth, strict=True)) if x != y
    ]
    ev.check(bool(bad) == failed, "Missing expert failure")
    detail = d["positions"]
    ev.check(bool(detail) == (failed and d["active"]), "Different investigation scope")
    result = {
        "slot": slot,
        "changed_matrices": bad,
        "first_changed_tensor": first,
        "reruns": len(d["probe"]),
    }
    if detail:
        n, m = positions(detail, bad, d["matrices"], truth)
        result.update(changed_elements=n, affected_pages=m)
    return result


def study(a):
    folder = a.folder
    fail = ev.read(folder / "failure.json")
    ev.check(
        ev.fingerprint(fail) == FAILURE
        and fail["slot"] == 5
        and fail["key"] == "256"
        and fail["error"].endswith("ValueError: Different BF16 output\n")
        and fail["postmortems"].keys() == ARMS.keys()
        and not (folder / "5.json").exists()
        and not (folder / "5.pending").exists(),
        "Do not replace the original failure with a later sample",
    )
    imports = ev.read(folder / "imports.json")
    runs = pages.imports(imports, a)
    ev.check(
        {v["kernel"]["commit"] for v in imports["build"].values()} == {COMMIT},
        "Incorrect build",
    )
    refs = pages.control(a)
    good = []
    for i, arm in enumerate(pages.ORDER):
        if i == fail["slot"]:
            continue
        d = ev.read(folder / f"{i}.json")
        ev.check(
            d["build"] == imports["build"]
            and d["page_size"] == pages.PAGE
            and "compared" not in d,
            "Different experiment",
        )
        pages.proof(d["population"], arm)
        pages.model.validate(d, i, refs, a.git, pages.options(i), pages.SOURCES)
        good.append(i)
    truth = [x["checkpoint"] for x in pages.base.reference(a)[1]["experts"]]
    reference = refs[1]["cases"]["256"]["proof"]
    docs = {k: ev.read(folder / f"{k}.json") for k in ARMS}
    report = {}
    for k, d in docs.items():
        ev.check(ev.fingerprint(d) == fail["postmortems"][k], "Changed diagnostic")
        report[k] = diagnose(k, d, docs["case-3"], reference, truth)
    return {
        "completed_slots": good,
        "failed_slot": 5,
        "resident_trials": len(runs),
        "diagnostics": report,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    pages.args(p)
    p.set_defaults(folder=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = study(a)
    raw = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    path = a.folder / "incident.json"
    if a.write:
        path.write_text(raw)
    ev.check(path.read_text() == raw, "Changed diagnostic summary")
    print("7/8 starts, slot 5 excluded, 640 resident trials and 4 diagnostics verified")


if __name__ == "__main__":
    main()
