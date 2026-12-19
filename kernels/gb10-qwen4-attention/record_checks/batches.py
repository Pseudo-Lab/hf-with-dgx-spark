"""Validate batched prompts, routing replays, cached appends and long context."""

import itertools
import math
import statistics as stats

from .common import (
    VOCAB,
    check_trace,
    elapsed_effect,
    paired,
    require,
    timing_medians,
    verify_environment,
)


def batch_calls(mode, batch, length, steps):
    if mode == "baseline":
        return {}
    # Above 8,192 total prompt tokens the prefill remains in Transformers.
    active = steps - int(batch * length > 8192)
    decode = steps - 1
    layers = {
        "_recurrent": decode * 30,
        "verified_decay": decode * 30,
        "_update": decode * 30,
        "_chunk": (active - decode) * 30,
        "_run": (active - decode) * 30,
        "_rotary": active * 40,
        "_compress": active * 10,
        "_select": active * 10,
        "_selection_mask": active * 10,
    }
    calls = [length + j for j in range(1, steps) if batch != 8 or length + j <= 1024]
    layers["_decode"] = 10 * len(calls)
    layers["_parallel_tiles"] = 10 * sum(n > 5120 or n * batch > 10240 for n in calls)
    if mode == "default":
        layers.update(
            _project=decode * 80,
            _route=decode * 40 if batch >= 3 else 0,
            _combine=active * 81,
            _norm=steps * 84,
            attention_gate=active * 10,
        )
    return {k: v for k, v in layers.items() if v}


def batch_observations(rows, batch, length, steps, *, count, trace):
    require(set(rows) == {"baseline", "attention", "default"}, "Batched modes")
    expected = rows["baseline"]["ids"]
    require(
        len(expected) == batch
        and all(
            len(seq) == steps and 0 <= min(seq) <= max(seq) < VOCAB for seq in expected
        ),
        "Batch token shape",
    )
    for mode, observation in rows.items():
        calls = batch_calls(mode, batch, length, steps) if count else {}
        require(
            observation["ids"] == expected
            and observation["calls"] == calls
            and observation["fp32_logits"]
            == observation["fp32_scores"]
            == batch * steps * VOCAB
            and observation["different_logits"] == observation["different_scores"] == 0,
            f"Batch {batch} {mode} scores or launches at {length}",
        )
        if trace:
            check_trace(
                observation["trace"],
                rows["baseline"]["trace"],
                range(length, length + steps),
                batch=batch,
            )
        else:
            require(not observation["trace"], "Unexpected batch trace")
    return expected


def batches(data, model):
    verify_environment(model, data["environment"], seed=42)
    cases = data["cases"]
    crossings = {"2": 5118, "3": 3411, "4": 2558, "8": 1022}
    names = ("baseline", "attention", "default")
    require(
        set(cases) == set(data["crossing"]) == set(crossings)
        and len(set(data["prompts"])) == 8,
        "Batch cases",
    )
    result = {}
    for name, row in cases.items():
        batch = int(name)
        steps = row["trace_steps"]
        tokens = row["new_tokens"]
        runs = row["runs"]
        ids = row["ids"]
        require(
            tokens == 32
            and steps == 8
            and row["warmup"] == 1
            and row["input_tokens"] == 49
            and len(row["non_padding"]) == batch
            and row["non_padding"] == cases["8"]["non_padding"][:batch]
            and 0 < min(row["non_padding"]) < max(row["non_padding"]) == 49,
            "Batch shape",
        )
        warm = batch_observations(
            row["full_vocab"], batch, 49, tokens, count=False, trace=False
        )
        watched = batch_observations(
            row["audit"], batch, 49, steps, count=True, trace=True
        )
        require(
            ids == warm and watched == [seq[:steps] for seq in ids], "Traced batch IDs"
        )
        trace = row["audit"]["default"]["trace"]
        wide = data["crossing"][name]
        length = crossings[name]
        require(
            wide["input_tokens"] == length
            and wide["new_tokens"] == steps
            and wide["non_padding"] == [length, *row["non_padding"][1:]],
            "Crossover shape",
        )
        batch_observations(wide["runs"], batch, length, steps, count=True, trace=False)
        require(
            [tuple(r["order"]) for r in runs] == list(itertools.permutations(names)),
            "Batch timing order",
        )
        medians = timing_medians(row, name, names, tokens, "matches_baseline", batch)
        result[name] = {
            "input_tokens": row["input_tokens"],
            "new_tokens_per_row": tokens,
            "pairs": len(runs),
            "medians": medians,
            "comparisons": [paired(runs, "baseline", m) for m in names[1:]],
            "matched_tokens_per_candidate": batch * tokens,
            "fp32_logits_per_candidate": batch * tokens * VOCAB,
            "fp32_scores_per_candidate": batch * tokens * VOCAB,
            "trace_steps": steps,
            "trace_elements_per_candidate": sum(t["elements"] for t in trace.values()),
            "trace_tensors_per_candidate": sum(t["tensors"] for t in trace.values()),
            "crossing": {
                "input_tokens": length,
                "matched_tokens_per_candidate": batch * steps,
                "fp32_logits_per_candidate": batch * steps * VOCAB,
                "fp32_scores_per_candidate": batch * steps * VOCAB,
            },
            "different_elements": 0,
        }
    return result


def expert_replay(records):
    """Recompute expert reuse and paired replay timings from 160 real calls per batch."""
    require(set(records) == {"2", "3", "4", "8"}, "Route batches")
    summary = {}
    for name, record in records.items():
        n = int(name)
        counts = record["distinct_experts"]
        timings = record["runs_us"]
        require(
            len(counts) == record["calls_per_trial"] == 160
            and 8 <= min(counts) <= max(counts) <= 8 * n
            and record["bf16_elements_per_method"] == 160 * n * 2048
            and record["different_elements"] == 0
            and [r["order"] for r in timings]
            == [["direct", "grouped"], ["grouped", "direct"]] * 6
            and all(
                math.isfinite(r[m]) and r[m] > 0
                for r in timings
                for m in ("direct", "grouped")
            ),
            f"Expert routing batch {n}",
        )
        speedup = stats.median(r["direct"] / r["grouped"] for r in timings)
        require(record["speedup"] == speedup, "Expert median")
        summary[name] = {
            "enabled": n >= 3,
            "slots": 8 * n,
            "median_distinct": stats.median(counts),
            "direct_us": stats.median(r["direct"] for r in timings),
            "grouped_us": stats.median(r["grouped"] for r in timings),
            "paired_speedup": speedup,
            "faster_pairs": sum(r["grouped"] < r["direct"] for r in timings),
            "bf16_elements_per_method": record["bf16_elements_per_method"],
            "different_elements": 0,
        }
    return summary


def continuation(data):
    modes = ("baseline", "attention_copy", "attention")
    steps = data["steps"]
    width = data["width"]
    require(
        (data["prefix"], width, steps) == (1799, 4, 8)
        and len(data["reference_sha256"]) == 64
        and set(data["reference_sha256"]) <= set("0123456789abcdef"),
        "Continuation geometry",
    )
    audit = data["audit"]
    runs = data["runs"]
    require(
        set(audit) == set(modes)
        and [tuple(r["order"]) for r in runs] == list(itertools.permutations(modes)),
        "Continuation modes",
    )
    medians = {}
    for mode in modes:
        require(
            audit[mode]["shared_calls"] == (steps * 10 if mode == "attention" else 0)
            and all(
                r[mode]["bf16_logits"] == steps * width * VOCAB
                and r[mode]["different_logits"] == 0
                for r in [audit, *runs]
            ),
            "Continuation output and dispatch",
        )
        values = [row[mode]["total_ms"] for row in runs]
        medians[mode] = stats.median(values)
        require(all(math.isfinite(t) and t > 0 for t in values), "Continuation timing")
    require(medians == data["median_ms"], "Continuation medians")
    comparisons = [elapsed_effect(runs, before, "attention") for before in modes[:2]]
    return {
        "median_ms": medians,
        "comparisons": comparisons,
        "bf16_logits_per_run": steps * width * VOCAB,
        "different_logits": 0,
    }


def appended(rows):
    """Verify mixed prefill/decode, including every position of the supplied prompt."""
    ends = [
        3,
        4,
        5,
        8,
        16,
        20,
        49,
        63,
        64,
        65,
        127,
        128,
        129,
        256,
        512,
        847,
        2047,
        2048,
        2049,
        2052,
    ]
    widths = [end - start for start, end in zip([0, *ends[:-1]], ends, strict=True)]
    decode = widths.count(1)
    prompt = len(ends) - decode
    require(set(rows) == {"baseline", "attention", "default"}, "Prompt append modes")
    base = rows["baseline"]
    digest = base["logit_sha256"]
    require(
        len(digest) == 64 and set(digest) <= set("0123456789abcdef"),
        "Prompt logit digest",
    )
    for name, record in rows.items():
        calls = {}
        if name != "baseline":
            calls.update(
                _recurrent=30 * decode,
                verified_decay=30 * decode,
                _shared=10
                * sum(
                    2 <= w <= min(512, n // 2) and n >= 256
                    for w, n in zip(widths, ends, strict=True)
                ),
                _update=30 * decode,
                _chunk=30 * prompt,
                _run=30 * prompt,
                _rotary=40 * len(ends),
                _compress=10 * len(ends),
                _select=10 * len(ends),
                _selection_mask=10 * len(ends),
                _decode=10 * decode,
            )
        if name == "default":
            calls.update(
                _project=80 * sum(w in (1, 2, 3, 4, 8) for w in widths),
                _route=40 * sum(w in (3, 4, 8) for w in widths),
                _norm=84 * len(ends),
                _combine=81 * len(ends),
                attention_gate=10 * len(ends),
            )
        require(
            record["verified_cache_lengths"] == ends
            and record["bf16_logits"] == ends[-1] * VOCAB
            and record["logit_sha256"] == digest
            and record["different_logits"] == 0
            and record["calls"] == calls,
            f"Appended prompt {name}",
        )
        check_trace(record["trace"], base["trace"], ends)
    return {
        "steps": len(ends),
        "one_token_appends": decode,
        "input_tokens": ends[-1],
        "bf16_logits_per_candidate": ends[-1] * VOCAB,
        "trace_elements_per_candidate": sum(
            t["elements"] for t in base["trace"].values()
        ),
        "cache_lengths_verified_per_candidate": 40 * len(ends),
        "different_elements": 0,
    }


def context_cache(cache, end):
    """Account for all 30 linear layers, 10 QSA layers, and the PLE history."""
    elements = {
        "key": 10 * end * 512,
        "value": 10 * end * 512,
        "compressed_key": 10 * ((end + 3) // 4) * 128,
        "tail": 10 * 4 * 256,
        "conv": 30 * 8192 * 4,
        "recurrent": 30 * 32 * 128 * 128,
        "ple_conv": 8192 * 9,
        "ple_context": 2,
    }
    tensors = dict.fromkeys(("key", "value", "compressed_key", "tail"), 10)
    tensors.update(conv=30, recurrent=30, ple_conv=1, ple_context=1)
    dtypes = dict.fromkeys(elements, "torch.bfloat16")
    dtypes.update(recurrent="torch.float32", ple_context="torch.int64")
    require(
        cache["end"] == end
        and cache["layers"] == 40
        and cache["elements"] == elements
        and cache["tensors"] == tensors
        and cache["dtypes"] == dtypes
        and cache["different"] == {"native_sdpa": 0, "attention": 0, "default": 0},
        f"Long context cache at {end}",
    )
    return sum(elements.values())


def context_calls(mode, width, steps):
    if mode == "baseline":
        return {}
    if width > 1:
        return batch_calls(mode, 1, width, 1)
    # All single-token appends use the long GQA path. No instrumentation
    # is installed for the timed blocks.
    calls = {
        "_rotary": 40,
        "_compress": 10,
        "_select": 10,
        "_selection_mask": 10,
        "_recurrent": 30,
        "verified_decay": 30,
        "_update": 30,
        "_decode": 10,
        "_parallel_tiles": 10,
    }
    if mode == "native_sdpa":
        del calls["_decode"], calls["_parallel_tiles"]
    if mode == "default":
        calls.update(_project=80, _norm=84, _combine=81, attention_gate=10)
    return {k: v * steps for k, v in calls.items()}


def long_context(data, model):
    """Each path follows its own argmax across all timing permutations."""
    verify_environment(model, data["environment"], seed=42)
    modes = ("baseline", "native_sdpa", "attention", "default")
    prefix = (8192, 16382, 16383, 16384, 16385, 24576, 32768)
    runs = data["runs"]
    orders = [tuple(r["order"]) for r in runs]
    require(
        data["input_ids_sha256"]
        == "6655e91266b96d19f5307a63382830751eeb094c37bd760d6970afeb6f22fe37"
        and len(data["prefix"]) == len(prefix)
        and len(runs) == 24
        and set(orders) == set(itertools.permutations(modes))
        and all(
            {order[i] for order in orders[j : j + 4]} == set(modes)
            for j in range(0, 24, 4)
            for i in range(4)
        ),
        "Long prompt and order",
    )
    records = [*data["prefix"], data["warmup"], *runs]
    ends = [*prefix, *(prefix[-1] + 8 + 32 * i for i in range(len(runs) + 1))]
    total = predictions = start = 0
    for i, (row, end) in enumerate(zip(records, ends, strict=True)):
        timed = i > len(prefix)
        steps = 1 if i < len(prefix) else end - start
        width = (end - start) // steps
        require(
            row["steps"] == steps and (timed or tuple(row["order"]) == modes),
            "Long context steps",
        )
        base = row["baseline"]
        digest = base["logit_sha256"]
        require(
            len(digest) == 64
            and set(digest) <= set("0123456789abcdef")
            and len(base["ids"]) == steps
            and all(type(t) is int and 0 <= t < VOCAB for t in base["ids"]),
            "Long context digest and token IDs",
        )
        for mode in modes:
            item = row[mode]
            require(
                item["bf16_logits"] == steps * VOCAB
                and item["ids"] == base["ids"]
                and item["different_logits"] == 0
                and item["logit_sha256"] == digest
                and item["calls"]
                == ({} if timed else context_calls(mode, width, steps)),
                f"Long context logits and dispatch at {end} for {mode}",
            )
            if timed:
                ms = item["total_ms"]
                require(
                    math.isfinite(ms)
                    and ms > 0
                    and item["decode_tok_s"] == 1000 * steps / ms,
                    f"Long context timing at {end} for {mode}",
                )
        predictions += steps
        total += context_cache(row["cache"], end)
        start = end
    return {
        "prefix_tokens": prefix[-1],
        "final_length": ends[-1],
        "predictions": predictions,
        "bf16_logits_per_candidate": predictions * VOCAB,
        "cache_snapshots": len(ends),
        "cache_tensors_per_candidate": len(ends) * 102,
        "cache_elements_per_candidate": total,
        "different_elements": 0,
        "timed_tokens_per_path": 32 * len(runs),
        "medians": {
            m: {
                k: stats.median(r[m][k] for r in runs)
                for k in ("total_ms", "decode_tok_s")
            }
            for m in modes
        },
        "comparisons": [
            *(elapsed_effect(runs, "baseline", m) for m in modes[1:]),
            elapsed_effect(runs, "native_sdpa", "attention"),
        ],
    }
