"""Grade TensorFold's token outputs before releasing aggregate results.

Only complete cold runs are eligible. Server decode, server prefill and
non-streaming wall time are distinct. Never infer a client TTFT here.
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import evidence as ev
import grading
import peer_check
import tensorfold_probe as client

OUT = ev.OUT.parent / "tensorfold"
ORDER = "cb4551deb748d661ec3a731aba227454a88bde401f7a7c4c33360b0a7e7439ea"
NAMES = ("bare", "df2")
ROW = {
    "scope",
    "key",
    "rep",
    "prompt_tokens",
    "ids_sha256",
    "limit",
    "output_tokens",
    "output_sha256",
    "stop",
    "total_ms",
    "stats",
}
TIMED = ("public", "fixed", "quick", "scenario")


def metadata():
    return {
        "config": client.config(),
        "scorer_sha256": hashlib.sha256(
            Path(grading.__file__).read_bytes()
        ).hexdigest(),
    }


def extra(k, j):
    if k == "kmmlu":
        return {"subject", "row", "correct", "letter"}
    if k == "checks":
        return {"task", "correct"}
    if k == "scenario" and j.endswith("-GSM8K"):
        return {"amount"}
    return set()


def timed(row):
    stats = row["stats"]
    ev.check(
        set(stats) <= set(client.FIELDS) and stats.get("cached") == 0,
        "Unknown fields or cache hit",
    )
    for key in ("rounds", "accepted", "drafted", "cached"):
        x = stats.get(key, 0)
        ev.check(
            type(x) is int and 0 <= x <= 8 * row["output_tokens"],
            "Invalid speculation counters",
        )
    ev.check(
        stats.get("accepted", 0) <= stats.get("drafted", 0),
        "Drafted fewer than accepted",
    )
    if "drafts" in stats:
        ev.check(type(stats["drafts"]) is bool, "Non-boolean mode")
    for key in ("prefill_s", "decode_s", "decode_tps"):
        ev.check(ev.finite(stats[key]) and stats[key] >= 0, "Invalid server timing")
    ev.check(
        ev.finite(row["total_ms"]) and row["total_ms"] > 0, "Invalid request timing"
    )
    ev.check(
        1000 * (stats["decode_s"] + stats["prefill_s"]) <= row["total_ms"] + 0.11,
        "Server clock exceeds wall time",
    )
    if row["scope"] in TIMED:
        n = row["output_tokens"]
        ev.check(
            n >= 2 and stats["decode_s"] > 0 and stats["decode_tps"] > 0,
            "Empty decode interval",
        )
        # Server rounds seconds to 4 decimals and speed to 2 decimals.
        discrepancy = abs((n - 1) - stats["decode_tps"] * stats["decode_s"])
        ev.check(
            discrepancy
            <= 0.000051 * stats["decode_tps"] + 0.0051 * stats["decode_s"] + 1e-5,
            "Wrong decode denominator",
        )


def row_check(row):
    k = row["scope"]
    ev.check(
        set(row) == ROW | extra(k, row["key"]), "Unknown or missing published fields"
    )
    for key in ("prompt_tokens", "rep", "limit", "output_tokens"):
        ev.check(type(row[key]) is int, "Token count or repetition")
    ev.sha(row["ids_sha256"])
    ev.sha(row["output_sha256"])
    n = row["output_tokens"]
    ev.check(
        1 <= n <= row["limit"] and row["stop"] in ("length", "stop"), "Invalid length"
    )
    if row["stop"] == "length":
        ev.check(n == row["limit"], "Unexpected truncation")
    if k == "fixed":
        ev.check(n == 128 and row["stop"] == "length", "Expected forced 128 tokens")
    if k in ("checks", "kmmlu"):
        ev.check(type(row["correct"]) is bool, "Invalid grade")
        if k == "checks":
            ev.check(not row["correct"] or row["stop"] == "stop", "Incomplete JSON")
        else:
            ev.check(
                row["letter"] in ("A", "B", "C", "D", None, "other"),
                "Invalid KMMLU answer",
            )
    if "amount" in row:
        ev.check(
            type(row["amount"]) is bool
            and (not row["amount"] or row["stop"] == "stop"),
            "Truncated number",
        )
    timed(row)


def validate(data, mode):
    ev.check(
        mode in NAMES
        and set(data) == {"config", "scorer_sha256", "mode", "records"}
        and mode == data["mode"],
        "Unexpected TensorFold mode",
    )
    ev.check(
        all(data[k] == v for k, v in metadata().items()), "Different source or model"
    )
    rows = data["records"]
    order = []
    for r in rows:
        row_check(r)
        order.append(
            tuple(
                r[k]
                for k in ("scope", "key", "rep", "prompt_tokens", "ids_sha256", "limit")
            )
        )
    ev.check(
        len(rows) == 354 and ev.fingerprint(order) == ORDER,
        "Different workloads or order",
    )
    drafts = sum(r["stats"].get("drafted", 0) for r in rows)
    ev.check((drafts > 0) == (mode == "df2"), "Drafting mode not exercised")
    return rows


def grade(obs, job, tok, pool):
    k, key, i, q = job
    ids = obs["tokens"]
    n = obs["output_tokens"]
    ev.tokens(ids, n)
    ev.check(
        ids
        and (k, key, i) == (obs["scope"], obs["key"], obs["rep"])
        and obs["prompt_tokens"] == len(q["ids"])
        and obs["ids_sha256"] == q["ids_sha256"] == ev.fingerprint(q["ids"]),
        "Different input IDs",
    )
    if k != "fixed":
        ev.check(
            not set(ids[:-1]).intersection(ev.EOS)
            and (ids[-1] in ev.EOS) == (obs["stop"] == "stop"),
            "Incorrect end token",
        )
    item = {s: obs[s] for s in ROW - {"limit", "output_sha256"}}
    item.update(limit=q["n"], output_sha256=ev.fingerprint(ids))
    if extra(k, key):
        text = tok.decode(ids, skip_special_tokens=True)
        if k == "kmmlu":
            sub, idx, _, gold = pool[k][int(key)]
            letter = grading.leading(text)
            item.update(subject=sub, row=idx, letter=letter, correct=letter == gold)
        elif k == "checks":
            from community import q as qa

            name, _, expected = pool[k][int(key)]
            item.update(
                task=name,
                correct=item["stop"] == "stop" and qa.exact_array(text, expected),
            )
        else:
            item.update(amount=peer_check.amount(text, item["stop"] == "stop"))
    row_check(item)
    return item


def regrade(source, mode, inputs, tok):
    from community import q

    ev.check(ev.fingerprint(inputs) == client.DECK, "Changed prompt deck")
    raw = ev.read(source / (mode + ".json"))
    ev.check(
        raw["config"] == client.config()
        and raw["draft"] is (mode == "df2")
        and raw["smoke"] is False,
        "Smoke run or changed server",
    )
    pool = {"kmmlu": list(q.questions()), "checks": list(q.exercises())}
    rows = [
        grade(x, y, tok, pool)
        for x, y in zip(raw["records"], client.schedule(inputs), strict=True)
    ]
    result = {**metadata(), "mode": mode, "records": rows}
    validate(result, mode)
    return result


def rates(rows):
    n = sum(r["output_tokens"] for r in rows)
    ms = sum(r["total_ms"] for r in rows)
    s = [r["stats"] for r in rows]
    rounds = sum(t["rounds"] for t in s)
    drafted = sum(t.get("drafted", 0) for t in s)
    accepted = sum(t.get("accepted", 0) for t in s)
    return {
        "requests": len(rows),
        "tokens": n,
        "seconds": ms / 1000,
        "wall": 1000 * n / ms,
        "server_decode": median(t["decode_tps"] for t in s),
        "prefill_ms": median(t["prefill_s"] * 1000 for t in s),
        "limited": sum(r["stop"] == "length" for r in rows),
        "mean_commit": (n - len(rows)) / rounds if rounds else None,
        "drafted": drafted,
        "accepted": accepted,
    }


def same(a, b):
    return all(
        a[k] == b[k] for k in ("ids_sha256", "output_tokens", "output_sha256", "stop")
    )


def aggregate(data):
    rows = {m: validate(data[m], m) for m in NAMES}
    stock = ev.read(ev.OUT / "reference.json")["quality"]
    answers = ev.read(ev.OUT / "lossless-plus-answers.json")["answers"]
    suite = ev.read(ev.OUT.parent / "public-reference.json")["public"]["samples"]
    out = {}
    for mode, all_rows in rows.items():
        selected = {
            k: [r for r in all_rows if r["scope"] == k]
            for k in (*TIMED, "kmmlu", "checks")
        }
        res = {k: rates(selected[k]) for k in TIMED}
        res["public"]["same_original"] = sum(
            same(a, b) for a, b in zip(suite, selected["public"], strict=True)
        )
        for k in ("kmmlu", "checks"):
            base = stock[k]
            test = selected[k]
            for a, b in zip(base, test, strict=True):
                fields = ("subject", "row") if k == "kmmlu" else ("task",)
                ev.check(
                    a["ids_sha256"] == b["ids_sha256"]
                    and all(a[s] == b[s] for s in fields),
                    "Changed question",
                )
            res[k] = {
                **ev.transitions(answers if k == "kmmlu" else base, test),
                "correct": sum(r["correct"] for r in test),
                "n": len(test),
            }
        tasks = sorted({r["key"].split("-", 1)[1] for r in selected["scenario"]})
        res["by_task"] = {
            t: rates([r for r in selected["scenario"] if r["key"].endswith("-" + t)])
            for t in tasks
        }
        res["amount_correct"] = sum(
            r.get("amount", False) for r in selected["scenario"]
        )
        res["repeatability"] = {}
        for k in ("fixed", "quick", "scenario"):
            res["repeatability"][k] = {}
            for key in sorted({r["key"] for r in selected[k]}):
                turns = [r for r in selected[k] if r["key"] == key]
                res["repeatability"][k][key] = {
                    **rates(turns),
                    "same": all(same(x, turns[0]) for x in turns),
                }
        out[mode] = res
    pairs = list(zip(rows["bare"], rows["df2"], strict=True))
    out["draft_agreement"] = {}
    for k in (*TIMED, "kmmlu", "checks"):
        section = [(a, b) for a, b in pairs if a["scope"] == k]
        out["draft_agreement"][k] = {
            "equal": sum(same(a, b) for a, b in section),
            "total": len(section),
        }
    return out


def main(a):
    a.out.mkdir(parents=True, exist_ok=True)
    if a.regrade:
        from transformers import AutoTokenizer

        from tensorfold_input import deck

        root, common, sources, private = a.regrade
        tok = AutoTokenizer.from_pretrained(
            root / "tokenizer-compat", local_files_only=True
        )
        inputs = deck(common, sources, tok)
        for name in NAMES:
            record = regrade(private, name, inputs, tok)
            emit(a.out / (name + ".json"), record, a.write)
    d = aggregate({m: ev.read(a.out / (m + ".json")) for m in NAMES})
    emit(a.out / "summary.json", d, a.write)
    print(
        json.dumps(
            {
                k: {field: v[field] for field in ("public", "kmmlu", "checks")}
                for k, v in d.items()
                if k in NAMES
            },
            indent=2,
        )
    )
    print(d["draft_agreement"])


def emit(path, data, write):
    body = (
        json.dumps(data, sort_keys=True, allow_nan=False, indent=2, ensure_ascii=False)
        + "\n"
    )
    if write:
        path.write_text(body)
    ev.check(path.read_bytes() == body.encode(), "Stale record " + path.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, nargs="?", default=OUT)
    p.add_argument(
        "--regrade",
        nargs=4,
        type=Path,
        metavar=("CHECKPOINT", "COMMON", "SOURCES", "PRIVATE"),
    )
    p.add_argument("--write", action="store_true")
    main(p.parse_args())
