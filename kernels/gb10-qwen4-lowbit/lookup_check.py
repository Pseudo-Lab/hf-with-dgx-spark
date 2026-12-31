"""Validate exact logits and every span copied from the local request."""

import argparse
import csv
import io
from pathlib import Path
from statistics import median

import dash_check as dash
import engines
import evidence as ev
import lookup_tasks as tasks
import ranked_suffix_check as ranked
import retrieval_check
import search_check

CAP = 4096
EXPECTED = {
    "letter": [293, "ac572272121cf355106d02ed60603da265cddf75a982d65af50dc515c3f091d5"],
    "korean": [228, "978b4b5c59f133b41441c0214a07a7f9f03042df48e89766b1016bdfc8387e08"],
    "python": [311, "805d39853bc0001c29aa9892207e0c95c7d884cdec6c7dee8859a33341a1a00e"],
    "csv": [332, "5b7fd2afba64a4d1a5e739d10bc0f8c53ed7e940ddffc06dc40d68683030ee3d"],
    "rewrite": [
        224,
        "fbce2346888ea302ae9df9d7846caf207041d433ea8d050a65480f2f27e9715b",
    ],
    "free": [54, "57499440c89c1c00b00dc9e7ef3f745c48a645497f4c2084cf09cf1992d70eaf"],
}
ADDITIONAL = {
    "ferry": [171, "34e56b13376227697f2ac070b2ba731c0faeeabd9f84e5c28326b27176edf956"],
    "library": [
        228,
        "b0ff7635c2211e601513cc169217d0c7e9d8bea8f9c5da3b2ae6016b60aaa509",
    ],
    "yaml": [203, "095d97f4b2cf57c2608411a7949f3318a50d7855b999ac57baeb6eeaf7c1b501"],
    "ledger": [309, "f58e71bca17d72a30aab0a5f29e8a77ccfc6a850eb2d51e1efc597a83ab42e6a"],
    "rename": [189, "81d5daf79b3f1bc61324f3585dcd33fe06e2c03261871957905b8a1b17e777fd"],
    "digest": [224, "0ebcb3fd9de4d69b93df320756dee68c90f5913de3ebfddf7210488f0dd39144"],
}
EXPANDED_PLAN = ("answer", "lookup", "wide", "wide", "lookup", "answer") * 2
SOURCES = ranked.SOURCES | {
    "engines.py",
    "lookup_tasks.py",
    "lookup_run.py",
    "lookup_check.py",
}
PLAN = ("mtp", "answer", "lookup", "lookup", "answer", "mtp")
OUT = ev.OUT.parent / "lookup"


GUARDED = {
    "partial": [
        363,
        "53010c4cfdf0237143987ab1fbc934ef873c243487218cede98a738e857cd27c",
    ],
    "stock": [333, "29e9eb780dba36e46e3c46e6f9371591573ef14a56bfa55e9b5a57f1f9acb661"],
    "window": [422, "e31bdcf99fcad020e018483ad4ec55313bdd546f44ebb3d2bb005aa0873981eb"],
    "route": [320, "99cc4f02a37b54818cb3457b5fd6dffa4b40c0ae6fc33c758f36522e8ae76050"],
    "odd": [318, "ae859e5e816b3ddb07bc43f644864bd86b751f536a14f87ca457164144a35844"],
    "ends": [319, "1ddfa25fbd825a36880fdae34cfad0191196d0376fb69f95e70e6149cb505731"],
    "stock_all": [
        323,
        "75b2cf5d69c64100d946da447c0defb25ad08d42674e1594d5e6350caf23c8c0",
    ],
    "area": [355, "beaeedbc7ece55d9c0fe93d8e746f1c1a5325927a2882fc842c0d0f9cab9528e"],
}

REPEATED = {
    "ledger": [309, "f58e71bca17d72a30aab0a5f29e8a77ccfc6a850eb2d51e1efc597a83ab42e6a"],
    "rename": [189, "81d5daf79b3f1bc61324f3585dcd33fe06e2c03261871957905b8a1b17e777fd"],
    "rooms": [301, "d0e378ac1d43e62ffe142b3e475b11b6e6edd66324b66f59f000e2b6436c760a"],
    "servers": [
        313,
        "eeae604ded6f5a767d515ddf2550ed4bd799c9c6620757dbcc32ffe6e14476f5",
    ],
    "passes": [291, "4a2e443f958479d1d83860834ffbc2563d27156e8e2d87c7e816dd782da95a2e"],
    "area": [355, "beaeedbc7ece55d9c0fe93d8e746f1c1a5325927a2882fc842c0d0f9cab9528e"],
    "archive": [
        1213,
        "5ba025152e6aa9a3940fe3e84558728d8d767e223bf6910583d94261e69cd052",
    ],
    "partial": [
        363,
        "53010c4cfdf0237143987ab1fbc934ef873c243487218cede98a738e857cd27c",
    ],
    "digest": [224, "0ebcb3fd9de4d69b93df320756dee68c90f5913de3ebfddf7210488f0dd39144"],
}


def substituted(offer, source, start, verified, *, guard=False):
    """Reconstruct one local edit by independent alignment of two suffixes."""
    x = source[:start]
    y = verified
    common = 0
    for a, b in zip(reversed(x), reversed(y)):
        if a != b:
            break
        if a >= 248044:
            return offer
        common += 1
        if common == 128:
            return offer
    ev.check(common >= 4, "Invalid substitution anchor")
    options = []
    for a in range(1, 5):
        for b in range(1, 5):
            i = len(x) - common - a
            j = len(y) - common - b
            if min(i, j) < 4 or x[i] == y[j]:
                continue
            if (
                list(x[i - 4 : i]) != list(y[j - 4 : j])
                or max(x[i - 4 : i + a]) >= 248044
                or max(y[j : j + b]) >= 248044
            ):
                continue
            options.append((a + b, list(x[i : i + a]), list(y[j : j + b])))
    options.sort()
    if not options or len(options) > 1 and options[0][0] == options[1][0]:
        return offer
    _, old, new = options[0]
    if guard:
        suffix = list(y[-common:])
        if any(suffix[t : t + len(old)] == old for t in range(len(suffix))):
            return offer
    original = list(offer)
    out = []
    while original:
        count = len(old) if original[: len(old)] == old else 0
        out.extend(new if count else original[:1])
        del original[: max(1, count)]
    return next(
        (out[:n] for n in (127, 63, 31, 15, 7) if n <= min(len(offer), len(out))), offer
    )


def repeat_counts(row, prompt, ids, limit, *, guard=False):
    """Compare the edited proposal with the unedited one at the same boundaries."""
    changes = better = worse = gain = loss = 0
    spans = dict(row["spans"])
    prefix = 1
    for step, (_, width, used, _) in enumerate(row["events"]):
        if step in spans:
            original = span_check(
                prompt,
                ids[:prefix],
                width,
                spans[step],
                limit - prefix - 1,
                wide=True,
                raw=True,
            )
            altered = substituted(
                original, prompt, spans[step], ids[:prefix], guard=guard
            )
            if altered != original:
                changes += 1
                same = 0
                for a, b in zip(original, ids[prefix:]):
                    if a != b:
                        break
                    same += 1
                better += int(used > same)
                worse += int(used < same)
                gain += max(used - same, 0)
                loss += max(same - used, 0)
        prefix += 1 + used
    return {
        "edited_blocks": changes,
        "improved_blocks": better,
        "worsened_blocks": worse,
        "extra_accepted": gain,
        "missed_accepts": loss,
    }


def workload(*, expanded=False, repeats=False, guards=False):
    ev.check(sum((expanded, repeats, guards)) <= 1, "Choose a single lookup suite")
    if guards:
        return tasks.exceptions()
    if repeats:
        return tasks.substitutions()
    return tasks.expanded() if expanded else tasks.cases()


def schedule(*, expanded=False, repeats=False, guards=False):
    if guards:
        return ("wide", "edit", "guard", "guard", "edit", "wide") * 2
    if repeats:
        return ("answer", "wide", "edit", "edit", "wide", "answer") * 2
    return EXPANDED_PLAN if expanded else PLAN


def inputs(rows, *, expanded=False, repeats=False, guards=False):
    expected = (
        GUARDED
        if guards
        else REPEATED
        if repeats
        else EXPECTED | ADDITIONAL
        if expanded
        else EXPECTED
    )
    cases = workload(expanded=expanded, repeats=repeats, guards=guards)
    ev.check(list(rows) == list(expected) == list(cases), "Different edit tasks")
    for k, seq in rows.items():
        n, digest = expected[k]
        ev.tokens(seq, n)
        ev.check(engines.digest(seq) == digest, "Different input IDs")


def span_check(
    source,
    verified,
    width,
    start,
    budget,
    *,
    wide=False,
    edit=False,
    guard=False,
    raw=False,
):
    anchor = 4 if wide else 6
    # Independent replay. Scan the raw prompt at each boundary instead
    # of maintaining or trusting the generation-time hash table.
    ev.check(
        type(start) is int
        and start >= anchor
        and start + width <= len(source)
        and len(verified) >= anchor
        and max(verified[-anchor:]) < 248044,
        "Invalid copied span",
    )
    scores = {}
    for j in range(len(source) - 7, anchor - 1, -1):
        if source[j - anchor : j] != verified[-anchor:]:
            continue
        score = anchor
        for t in range(anchor + 1, min(48, j, len(verified)) + 1):
            if source[j - t] >= 248044 or source[j - t] != verified[-t]:
                break
            score = t
        scores[j] = score
        if len(scores) >= 8:
            break
    ev.check(
        start in scores and scores[start] == max(scores.values()), "Worse prompt suffix"
    )
    best = scores[start]
    tied = [j for j, x in scores.items() if x == best]
    ev.check(start == max(tied), "Ambiguous start")
    limit = min(127 if wide or best >= 32 else 31 if best >= 12 else 15, budget)
    for n in (127, 63, 31, 15, 7):
        offer = source[start : start + n]
        if (
            n <= limit
            and len(offer) == n
            and max(offer) < 248044
            and all(source[j : j + n] == offer for j in tied)
        ):
            if raw:
                return offer
            result = (
                substituted(offer, source, start, verified, guard=guard)
                if edit
                else offer
            )
            ev.check(len(result) == width, "Wrong copied width")
            return result
    raise ValueError("No valid prompt continuation")


def events(row, method, prompt, actual, limit, *, screened=True):
    ledger = row["events"]
    spans = row["spans"]
    if method not in ("lookup", "wide", "edit", "guard"):
        ev.check(not spans, "Prompt used by control")
        dash.events(
            ledger, len(actual), limit, "mixer" if method == "answer" else method
        )
    if method in ("lookup", "answer", "wide", "edit", "guard"):
        if screened:
            dash.panel_events(row, "mixer")
        else:
            ev.check("wide_projected" not in row, "Screened compressed output")
    else:
        ev.check(
            not {"series_blocks", "wide_projected"}.intersection(row),
            "Wide paths in control",
        )
        return
    ev.check(
        all(
            type(pair) is list
            and len(pair) == 2
            and all(type(x) is int for x in pair)
            and 0 <= pair[0] < len(ledger)
            for pair in spans
        )
        and spans == sorted(spans)
        and len(dict(spans)) == len(spans),
        "Malformed span boundaries",
    )
    sources = dict(spans)
    confirmed = 1
    previous = ordinary = wide = 0
    for i, event in enumerate(ledger):
        d, k, m, c = event
        room = limit - confirmed - 1
        ev.check(
            all(type(x) is int for x in event)
            and 1 <= k <= d <= room
            and 0 <= m <= k
            and confirmed + m < len(actual),
            "Invalid width or acceptance",
        )
        if i in sources:
            ev.check(k == d == c + 1, "Malformed prompt verification")
            offer = span_check(
                prompt,
                actual[:confirmed],
                k,
                sources[i],
                room,
                wide=method in ("wide", "edit", "guard"),
                edit=method in ("edit", "guard"),
                guard=method == "guard",
            )
            ev.check(
                offer[:m] == actual[confirmed : confirmed + m]
                and (m == k or offer[m] != actual[confirmed + m]),
                "Copy accepted past first mismatch",
            )
        elif d <= 7:
            ev.check(
                d - k <= 1
                and (c == 0 or (confirmed >= 16 and d == k == c + 1 and c >= 3)),
                "Unexpected short suggestion",
            )
        else:
            ev.check(
                d == k == c + 1
                and confirmed >= 24
                and (
                    d == 15
                    or d == 31
                    and previous >= 15
                    or d in (63, 127)
                    and previous >= 31
                ),
                "Unsupported answer-only extension",
            )
            ordinary += int(k >= 31)
            wide += 1
        confirmed += 1 + m
        previous = k if m == k else 0
    ev.check(
        type(row["series_blocks"]) is int and ordinary <= row["series_blocks"] <= wide,
        "Incorrect decimal block count",
    )
    ev.check(
        confirmed == len(actual) or (confirmed + 1 == len(actual) == limit),
        "Missing steps",
    )


def audit(data, base, ctrl, *, git, expanded=False, repeats=False, guards=False):
    retrieval_check.provenance(data, base, SOURCES, git, builds=search_check.BUILDS)
    inputs(data["inputs"], expanded=expanded, repeats=repeats, guards=guards)
    native = ctrl is None
    plan = (
        ("reference",)
        if native
        else schedule(expanded=expanded, repeats=repeats, guards=guards)
    )
    ev.check(
        data["capacity"] == CAP
        and len({m["kernel"]["commit"] for m in data["build"].values()}) == 1
        and data["mode"] == ("reference" if native else "mixer")
        and data["traces"] == ev.fingerprint(base["traces"])
        and type(data["peak"]) is int
        and data["peak"] > 0,
        "Different execution",
    )
    control = (data if native else ctrl)["proof"]["reference"]
    cases = workload(expanded=expanded, repeats=repeats, guards=guards)
    ev.check(
        control.keys() == cases.keys() and data["proof"] == {k: control for k in plan},
        "Different logits, IDs or state",
    )
    if native:
        ev.check(
            data["reference"] is None
            and not {"layout", "draft_bytes"}.intersection(data),
            "Expected native baseline",
        )
    else:
        ranked.placement(data["layout"], CAP)
        ev.check(
            all(data[k] == ctrl[k] for k in ("inputs", "build", "sources"))
            and data["draft_bytes"] == 581592576
            and data["reference"] == ctrl["verified"],
            "Different build, proposal or reference",
        )
    proofs(control, cases, data["inputs"])
    timings(data, plan, control, cases, native=native)


def proofs(control, cases, prompts):
    ev.check(control.keys() == cases.keys() == prompts.keys(), "Missing task evidence")
    for task, proof in control.items():
        ids = proof["ids"]
        n = proof["tokens"]
        ev.tokens(ids, n)
        ev.sha(proof["logits"])
        ev.check(
            type(n) is int
            and 2 <= n <= cases[task].limit
            and proof["eos"] is (ids[-1] in ev.EOS)
            and not set(ids[:-1]).intersection(ev.EOS)
            and (proof["eos"] or n == cases[task].limit)
            and engines.digest(ids) == proof["output"]
            and isinstance(proof["decoded"], str),
            "Incomplete text or output",
        )
        ev.cache_size(proof["cache"], len(prompts[task]) + n - 1)


def timings(data, plan, control, cases, *, native=False, screened=True):
    ev.check([run["method"] for run in data["runs"]] == list(plan), "Wrong crossover")
    seen = {}
    for index, run in enumerate(data["runs"]):
        method = run["method"]
        order = list(cases)
        if index >= len(plan) / 2:
            order.reverse()
        ev.check(list(run["samples"]) == order, "Prompt order changed")
        for task, row in run["samples"].items():
            native_row = control[task]
            f, l, t = [row[k + "_ns"] for k in ("first", "last", "total")]
            ev.check(
                row["output"] == native_row["output"]
                and row["tokens"] == native_row["tokens"]
                and row["cache"]
                == (None if native else ev.fingerprint(native_row["cache"]))
                and all(type(x) is int for x in (f, l, t))
                and 0 < f < l <= t,
                "Bad timing, response or cache",
            )
            events(
                row,
                method,
                data["inputs"][task],
                native_row["ids"],
                cases[task].limit,
                screened=screened,
            )
            history = row["events"], row["spans"], row.get("series_blocks")
            ev.check(
                seen.setdefault((method, task), history) == history,
                "Different proposal history",
            )


def recheck(root, data, *, expanded=False, repeats=False, guards=False):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    for k, task in (
        workload(expanded=expanded, repeats=repeats, guards=guards)
    ).items():
        row = data["proof"]["reference"][k]
        actual = tok.apply_chat_template(
            [{"role": "user", "content": task.prompt}],
            enable_thinking=False,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
        )
        ev.check(
            actual["input_ids"] == data["inputs"][k]
            and tok.decode(row["ids"], skip_special_tokens=True) == row["decoded"],
            "Different text",
        )


def stats(method, k, group, proof, *, repeats=False, guards=False):
    samples = [r["samples"][k] for r in group["runs"] if r["method"] == method]
    first = samples[0]
    ledger = first["events"]
    source = [ledger[i] for i, _ in first["spans"]]
    case = workload(expanded=not (guards or repeats), repeats=repeats, guards=guards)[k]
    want = case.expected
    return {
        "method": method,
        "task": k,
        "input": len(group["inputs"][k]),
        "output": first["tokens"],
        "eos": proof["eos"],
        "strict_edit": None if want is None else proof["decoded"] == want,
        "trimmed_edit": None
        if want is None
        else proof["decoded"].strip() == want.strip(),
        "trials": len(samples),
        "blocks": len(ledger),
        "mtp_steps": sum(d - c for d, _, _, c in ledger),
        "prompt_blocks": len(source),
        "prompt_checks": sum(k for _, k, _, _ in source),
        "prompt_accepts": sum(m for _, _, m, _ in source),
        "rejected_blocks": sum(k != m for _, k, m, _ in source),
        **(
            repeat_counts(
                first,
                group["inputs"][k],
                proof["ids"],
                case.limit,
                guard=method == "guard",
            )
            if (repeats or guards) and method in ("edit", "guard")
            else dict.fromkeys(
                (
                    "edited_blocks",
                    "improved_blocks",
                    "worsened_blocks",
                    "extra_accepted",
                    "missed_accepts",
                ),
                0,
            )
            if repeats or guards
            else {}
        ),
        "max_prompt_width": max([k for _, k, _, _ in source], default=0),
        "ttft_ms": median(x["first_ns"] for x in samples) / 1e6,
        "decode_tok_s": median(dash.rate(x) for x in samples),
        "total_ms": median(x["total_ns"] for x in samples) / 1e6,
        "wall_tok_s": first["tokens"] * 1e9 / median(x["total_ns"] for x in samples),
    }


def report(
    folder,
    records,
    *,
    git,
    write,
    root=None,
    expanded=False,
    repeats=False,
    guards=False,
):
    base = ev.read(records / "reference.json")
    ev.validate(base, base)
    ref = ev.read(folder / "reference.json")
    data = ev.read(folder / "mixer.json")
    audit(ref, base, None, git=git, expanded=expanded, repeats=repeats, guards=guards)
    audit(data, base, ref, git=git, expanded=expanded, repeats=repeats, guards=guards)
    if root:
        recheck(root, ref, expanded=expanded, repeats=repeats, guards=guards)
    plan = schedule(expanded=expanded, repeats=repeats, guards=guards)
    stream = io.StringIO()
    writer = None
    for k, proof in ref["proof"]["reference"].items():
        for method in dict.fromkeys(("reference", *plan)):
            row = stats(
                method,
                k,
                ref if method == "reference" else data,
                proof,
                repeats=repeats,
                guards=guards,
            )
            if writer is None:
                writer = csv.DictWriter(
                    stream, fieldnames=list(row), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(row)
    dst = folder / "summary.csv"
    if write:
        dst.write_text(stream.getvalue(), encoding="utf-8")
    ev.check(
        dst.read_text(encoding="utf-8") == stream.getvalue(), "Stale lookup summary"
    )
    print("Verified", len(ref["inputs"]), "edit and control cases", data["verified"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=None)
    p.add_argument("--records", type=Path, default=ev.OUT)
    p.add_argument("--root", type=Path)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    suite = p.add_mutually_exclusive_group()
    suite.add_argument("--expanded", action="store_true")
    suite.add_argument("--repeats", action="store_true")
    suite.add_argument("--guards", action="store_true")
    a = p.parse_args()
    if a.folder is None:
        a.folder = (
            OUT.with_name("guard-edits")
            if a.guards
            else OUT.with_name("repeat-edits")
            if a.repeats
            else OUT.with_name("lookup-127")
            if a.expanded
            else OUT
        )
    report(
        a.folder,
        a.records,
        git=a.git,
        write=a.write,
        root=a.root,
        expanded=a.expanded,
        repeats=a.repeats,
        guards=a.guards,
    )
