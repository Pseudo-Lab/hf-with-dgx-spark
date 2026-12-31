"""Count the value and key fragments selected by real Qwen4 GB10 prompts.

Keep private replay samples separate from the report. No raw model tensors
are required to check or summarize the published counters.
"""

import argparse
import json
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_cold as cold
from check_hf_cold import check, ev, panels, pf

OUT = pf.OUT.parent / "hf-qsa-activity"
DRIVERS = (*cold.DRIVERS, Path(__file__).resolve())
SOURCES = cold.SOURCES
WORKERS = (0, 3)
LAYERS = tuple(range(3, 40, 4))
KEEP = (3, 19, 39)
KEYS = {"8192-1": 8192, "pp1": 16676, "32768-table": 32257, "32768-1": 32768}
GROUPS = (2, 4)


def active(byte):
    """Each two bits select 8 keys. One byte covers all 32 value rows."""
    return sum(bool(byte & (3 << j)) for j in range(0, 8, 2))


def expected(n, group):
    check(
        type(group) is int and group in GROUPS and type(n) is int and 0 < n <= 32768,
        "Wrong mask dimensions",
    )
    words = (n + 127) // 128
    return (128 // group) * words * (words + 1) // 2


def histogram(mask, group):
    """Count visited bytes, including padded queries. Future tiles do not execute."""
    import numpy as np

    n, words = mask.shape
    cells = expected(n, group)
    m = 128 * words
    check(
        words == (n + 127) // 128
        and mask.dtype == np.int32
        and mask.flags.c_contiguous,
        "Unexpected QSA mask",
    )
    padded = np.pad(mask, ((0, m - n), (0, 0)))
    joined = np.bitwise_or.reduce(padded.reshape(m // group, group, words), axis=1)
    visible = (np.arange(m // group)[:, None] // (128 // group)) >= np.arange(words)
    selected = joined[visible]
    check(selected.size == cells, "Mismatched causal prefix")
    bins = np.bincount(selected.view(np.uint8), minlength=256)
    counts = [0] * 5
    for byte, freq in enumerate(bins):
        counts[active(byte)] += int(freq)
    return {
        "bins": counts,
        "quarters": sum(i.bit_count() * int(v) for i, v in enumerate(bins)),
        "empty_words": int(np.count_nonzero(selected == 0)),
    }


def metrics(row, n, group):
    words = expected(n, group)
    check(
        set(row) == {"bins", "quarters", "empty_words"}
        and len(row["bins"]) == 5
        and all(
            type(v) is int and v >= 0
            for v in [*row["bins"], row["quarters"], row["empty_words"]]
        ),
        "Invalid histogram",
    )
    zero = row["empty_words"]
    live = sum(row["bins"][1:])
    keys = sum(i * v for i, v in enumerate(row["bins"]))
    check(
        sum(row["bins"]) == 4 * words
        and words - zero <= live <= 4 * (words - zero)
        and keys <= row["quarters"] <= 2 * keys,
        "Inconsistent mask",
    )
    return {
        "words": words,
        "nonzero": words - zero,
        "groups4": row["quarters"],
        "loads8": keys,
        "loads32": live,
    }


def summarize(data, n):
    check(len(data) == len(LAYERS), "Not all QSA layers ran")
    total = {g: {} for g in GROUPS}
    for index, item in zip(LAYERS, data, strict=True):
        check(
            type(item["layer"]) is int and item["layer"] == index,
            "Changed attention layer order",
        )
        ev.sha(item["mask"])
        if index in KEEP:
            check(
                set(item["hashes"]) == {"q", "k", "v", "out"}, "Expected operand hashes"
            )
            for value in item["hashes"].values():
                ev.sha(value)
        else:
            check("hashes" not in item, "Extra operand hashes")
        rows = [metrics(item[str(g)], n, g) for g in GROUPS]
        for label, b in rows[1].items():
            check(b <= rows[0][label] <= 2 * b, "Invalid union over adjacent queries")
        for g, row in zip(GROUPS, rows, strict=True):
            for k, v in row.items():
                total[g][k] = total[g].get(k, 0) + v
    result = {}
    for g in GROUPS:
        stats = total[g]
        # Count requested BF16 elements on both KV heads. Do not infer
        # DRAM traffic or elapsed time from the count of load instructions.
        before = stats["loads32"] * 32 * 2 * 256 * 2
        after = stats["loads8"] * 8 * 2 * 256 * 2
        check(0 < after <= before, "No active mask")
        result[str(g)] = stats | {
            "value32_bytes": before,
            "value8_bytes": after,
            "fraction": after / before,
        }
    return result


def inspect_layer(index, q, k, v, bits, out, destination):
    import record as r
    import torch

    n = q.size(2)
    check(
        index in LAYERS
        and n in KEYS.values()
        and q.shape == (1, 16, n, 256)
        and k.shape == v.shape == (1, 2, n, 256)
        and out.shape == (1, n, 16, 256)
        and all(x.dtype == torch.bfloat16 for x in (q, k, v, out))
        and bits.shape == (n, (n + 127) // 128)
        and bits.dtype == torch.int32,
        "Unexpected QSA operands",
    )
    mask = bits.detach().contiguous().cpu()
    data = {"layer": index, "mask": r.checksum(mask)}
    for g in GROUPS:
        data[str(g)] = histogram(mask.numpy(), g)
    if index in KEEP:
        tensors = {"q": q, "k": k, "v": v, "out": out}
        data["hashes"] = {name: r.checksum(x) for name, x in tensors.items()}
        if destination is not None:
            from safetensors.torch import save_file

            dst = destination / f"{n}-{index}.safetensors"
            check(not dst.exists(), "Already captured this layer")
            # Output is deliberately not stored. Replays can verify the recorded digest.
            source = {
                k: t.detach().contiguous().cpu()
                for k, t in tensors.items()
                if k != "out"
            }
            save_file(source | {"mask": mask}, dst)
    return data


def observe(runner, tok, buf, d, raw, ref, targets, *, unit, destination):
    from unittest.mock import patch

    import record as r
    import torch

    work = cold.prompts(tok, unit)
    p = runner.attention.integration.prompt
    invoke = p.attend
    d["activity"] = {}
    d["tokenizer"] = cold.VOCAB
    probes = []
    api = pf.setup(runner, buf, d)
    with panels.session(runner, "both", probes) as hits:
        for key, n in KEYS.items():
            if key == "32768-table":
                x = r.q.encode(tok, pf.kr.prompt(*pf.ANSWERS[key])).input_ids
            else:
                ids = raw["pp1"] if key == "pp1" else work[key]
                x = torch.tensor([ids], device=runner.device, dtype=torch.long)
            records = d["activity"][key] = []

            def visit(q, k, v, selection, *, layer=None, records=records):
                index = LAYERS[len(records)]
                check(layer in (None, index), "Out-of-order QSA")
                y = invoke(q, k, v, selection, layer=layer)
                check(y is not None, "Missing Rust attention")
                records.append(
                    inspect_layer(index, q, k, v, selection.bits, y, destination)
                )
                return y

            with patch.object(p, "attend", visit):
                row, _ = pf.first(runner, api, x, n, key, d)
            stats = summarize(records, n)
            print(
                d["index"],
                key,
                ev.fingerprint(row),
                *[round(stats[str(g)]["fraction"], 4) for g in GROUPS],
                file=sys.stderr,
                flush=True,
            )
    d["launches"] = dict(hits)
    d["probes"] = probes


def audit(d, inputs, i, git):
    check(i in WORKERS, "Wrong activity worker")
    anchor = ev.read(inputs / "hf-prefill" / pf.filename(i))
    other = ev.read(inputs / "hf-cold" / pf.filename(i))
    cold.audit(other, inputs, i, git)
    pf.audit(anchor, inputs, i, git)
    common, _ = pf.environment(
        d,
        inputs,
        i,
        git,
        drivers=DRIVERS,
        options=cold.OPTIONS,
        sources=SOURCES,
        cli_reference=anchor["prompt"],
    )
    check(
        d["tokenizer"] == cold.VOCAB
        and set(d["activity"]) == set(d["prompt"]) == set(d["events"]) == set(KEYS),
        "Different input panel",
    )
    check(
        [r["tokens"] for r in d["probes"]] == list(KEYS.values())
        and all(cold.positive(r["ns"]) for r in d["probes"]),
        "Missing checks",
    )
    calls = len(KEYS)
    expected = {
        "prompt_mix32": 81 * calls,
        "prompt_heads": 80 * calls,
        "heads_probes": calls,
        "fused_delta_panels": 30 * calls,
        "delta_scan_heads": 30 * calls,
        "attend_pairs": 10 * sum(n >= panels.PAIR_START for n in KEYS.values()),
        "attend_bands": 10 * sum(n < panels.PAIR_START for n in KEYS.values()),
    }
    check(d["launches"] == expected, "Unexpected launch counts")
    result = {}
    for key, n in KEYS.items():
        control = other if key in cold.INPUTS else anchor
        prompt = dict(control["prompt"][key])
        prompt.pop("text", None)
        check(
            d["prompt"][key] == prompt and d["events"][key] == control["events"][key],
            "Different routing, score, cache or answer",
        )
        result[key] = summarize(d["activity"][key], n)
    return common, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--measure", type=int, choices=WORKERS)
    for arg in ("root", "fixtures", "repo", "cached"):
        p.add_argument("--" + arg, type=Path)
    p.add_argument(
        "--local-replay",
        type=Path,
        help="Optional new private directory outside the checkout for selected intermediate tensors. The report stores only counts and digests.",
    )
    p.add_argument("--inputs", type=Path, default=OUT.parent)
    p.add_argument("--folder", type=Path, default=OUT)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    unit = cold.from_repo(a.repo) if a.repo else None
    if a.measure is not None:
        check(
            a.git and a.root and a.fixtures and a.repo and not a.write,
            "Use a fresh measured process and the pinned sources",
        )
        check(
            cold.public.digest(
                (a.root / "tokenizer-compat" / "tokenizer.json").read_bytes()
            )
            == cold.VOCAB,
            "Different tokenizer",
        )
        if a.local_replay:
            destination = a.local_replay.resolve()
            check(
                not destination.is_relative_to(pf.HERE.parent)
                and not destination.is_relative_to(a.folder.resolve()),
                "Choose a separate directory for private replay inputs",
            )
            destination.mkdir(parents=True, exist_ok=False, mode=0o700)
        pf.measure(
            a,
            probe=partial(observe, unit=unit, destination=a.local_replay),
            validate=audit,
            drivers=DRIVERS,
            options=cold.OPTIONS,
            sources=SOURCES,
        )
        return
    check(not a.local_replay, "Capture tensors only during a measurement")
    report = {}
    common = None
    for i in WORKERS:
        doc = ev.read(a.folder / pf.filename(i))
        meta, row = audit(doc, a.inputs, i, a.git)
        check(common is None or meta == common, "Different builds")
        common = meta
        report[pf.ORDER[i]] = {"verified": doc["verified"], "activity": row}
    path = a.folder / "summary.json"
    if a.write:
        with path.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")
    check(report == ev.read(path), "Unexpected activity summary")
    print(
        "Verified attention on", len(KEYS) * len(LAYERS) * len(WORKERS), "layer inputs"
    )


if __name__ == "__main__":
    main()
