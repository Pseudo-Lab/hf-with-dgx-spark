"""Validate a fixed V8 crossover on nine additional Qwen 4 prompts."""

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import check_hf_value_tiles as v
from check_hf_value_tiles import check, cold, ev, pf

OUT = v.OUT.with_name("hf-adaptive-tiles")
DRIVERS = (*v.DRIVERS, Path(__file__).resolve())
OPTIONS = (*v.OPTIONS[:-1], "adaptive8")
PAIR = ("values8", "adaptive8")
START = 20480
# SHA256 of token IDs, including the tokenizer-specific chat template
# on table prefixes. No extra BOS or EOS on the other inputs.
PINS = {
    "cold2-16384": "32d7f150b67db8911a5265813c25a5ec48bc0fe4b734168476ae072b7cf1753c",
    "table-18432": "8c0c21ce2abef2b395e838e509ddc0b9ab8d3fe1ebe172152a3a73a05082bb27",
    "shift-20479": "a4da8ccbadeca0562c352617bfe522fb8c4d6efdd78c124ea480a7b23b39770b",
    "cold3-20480": "a3b0dd9af791888156cb056ecd9c34b5f3bff6d54a9153813d8eb6ae00e77e45",
    "table-20481": "858b468279c894438093517dd3600affab96ee49c44d5977a8f4975d65f14659",
    "shift-22528": "256d8cbd08a2f7c731337d565192b6f05d27472fb57a9778d059fb0ea79d29ac",
    "cold3-24576": "f66bd035ba05c75412c2db24bebc1badf35b9b6e8910c0d715fd5b1261fa6774",
    "table-28672": "a5c5990163a466a10ceedb32cdd4d0c6779d202ea0af6949e0528dfbda6d7ead",
    "shift-30719": "bff4179ab2ad3bac69f50c0486927d0d7170672e2329476007fc00016d4612e4",
}
EXTENT = {k: int(k.split("-")[1]) for k in PINS}
NAMES = ("attend_bands8", "attend_pairs8")


def dispatch(n):
    return v.selected(n) + "8", NAMES[int(n >= START)]


def order(i):
    return [list(NAMES[:: (-1 if (i + j) % 2 else 1)]) for j in range(6)]


def sequence(i, turn):
    labels = PAIR if (i + turn) % 2 == 0 else PAIR[::-1]
    return labels + labels[::-1]


def timed(runner, d, x, key, turn):
    """Do not time any replay, comparison operations or CPU hashing."""
    import record as r

    rows = d["first"][key] = []
    for policy in sequence(d["index"], turn):
        with runner.attention.pipelined_qsa(
            skip_empty=True, grouped=True, prompt_tiles=policy
        ) as calls:
            start = r.clock()
            ids, _ = runner.generate(x, 1)
            elapsed = r.clock() - start
        check(ids == [d["prompt"][key]["id"]], "Different timed token")
        rows.append(
            {"policy": policy, "id": ids[0], "ns": elapsed, "calls": dict(calls)}
        )


def observe(runner, tok, buf, d, raw, ref, targets, *, unit):
    import record as r
    import torch

    items = cold.prompts(tok, unit)
    tables = r.q.encode(tok, pf.kr.prompt(32768, "table")).input_ids
    pp = raw["pp1"]
    sources = {
        "table": tables,
        "shift": torch.tensor([pp[173:] + pp], device=runner.device, dtype=torch.long),
        **{
            f"cold{i}": torch.tensor(
                [items[f"32768-{i}"]], device=runner.device, dtype=torch.long
            )
            for i in (2, 3)
        },
    }
    prompts = {
        k: sources[k.split("-")[0]][:, :n].contiguous() for k, n in EXTENT.items()
    }
    check(
        all(r.digest(x[0].tolist()) == PINS[k] for k, x in prompts.items()),
        "Different held-out prompts",
    )
    check(
        runner.attention.integration.prompt._PAIR_START8 == START, "Different crossover"
    )
    d["first"] = {}
    v.probe(
        runner,
        buf,
        d,
        prompts,
        EXTENT,
        choose=dispatch,
        schedule_for=order,
        pair=PAIR,
        timed=timed,
    )


def timings(rows, i, turn, token, n):
    check(type(rows) is list and len(rows) == 4, "Wrong number of paired samples")
    groups = {k: [] for k in PAIR}
    for trial, policy in zip(rows, sequence(i, turn), strict=True):
        check(
            set(trial) == {"policy", "id", "ns", "calls"}
            and trial["policy"] == policy
            and type(trial["id"]) is int
            and trial["id"] == token
            and cold.positive(trial["ns"])
            and trial["calls"] == {dispatch(n)[PAIR.index(policy)]: 10},
            "Different first token, fallback or invalid timing",
        )
        groups[policy].append(trial["ns"])
    ns = {k: statistics.median(times) for k, times in groups.items()}
    return {"median_ns": ns, "ratio": ns[PAIR[0]] / ns[PAIR[1]]}


def audit(d, inputs, i, git):
    check(type(i) is int and i in v.WORKERS, "Wrong worker")
    old = ev.read(inputs / v.OUT.name / pf.filename(i))
    v.audit(old, inputs, i, git)
    anchor = ev.read(inputs / "hf-prefill" / pf.filename(i))
    common, _ = pf.environment(
        d,
        inputs,
        i,
        git,
        drivers=DRIVERS,
        options=OPTIONS,
        sources=v.SOURCES,
        cli_reference=anchor["prompt"],
    )
    check(
        d["tokenizer"] == cold.VOCAB
        and d["samples"].keys()
        == d["first"].keys()
        == d["events"].keys()
        == d["prompt"].keys()
        == EXTENT.keys()
        and not (set(PINS.values()) & {x["input"] for x in old["prompt"].values()}),
        "Changed or reused panel",
    )
    result = {}
    for turn, (k, n) in enumerate(EXTENT.items()):
        row = d["prompt"][k]
        panel = d["samples"][k]
        for name in ("logits", "routes"):
            ev.sha(row[name])
        ev.cache_size(row["cache"], n)
        pf.histogram(row["layer17"], n)
        pf.dispatch(d["events"][k], n, d["arm"])
        check(
            type(row["id"]) is int
            and 0 <= row["id"] < ev.V
            and row["input"] == PINS[k]
            and panel["baseline"] == ev.fingerprint((row, d["events"][k])),
            "Changed prompt or full-model result",
        )
        result[k] = v.summarize(panel, n, turn, choose=dispatch, schedule_for=order)
        ms = result[k]["ms"]
        result[k].update(
            pairs_over_bands=ms[NAMES[0]] / ms[NAMES[1]],
            first=timings(d["first"][k], i, turn, row["id"], n),
        )
    return common, result


if __name__ == "__main__":
    v.cli(__doc__, OUT, observe, audit, DRIVERS, OPTIONS, EXTENT)
