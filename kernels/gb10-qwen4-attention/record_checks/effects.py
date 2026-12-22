"""Check fixed-shape equality separately from PyTorch's cross-batch behavior."""

import math

from .common import VOCAB, require, verify_environment


def check_default(data, size):
    elements = size * 32 * VOCAB
    require(
        data["matched_ids"]
        and data["fp32_logits"] == data["fp32_scores"] == elements
        and data["different_logits"] == data["different_scores"] == 0,
        "A fixed batch changed",
    )


def first_change(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=True), 1) if x != y), None
    )


def prefix_comparison(data, single, batched):
    changed = first_change(single, batched)
    stop = changed or 32
    require(
        data["first_changed_token"] == changed
        and stop > 1
        and all(
            len(data[k]) == stop and all(0 <= n <= VOCAB for n in data[k])
            for k in ("different_logits", "different_scores")
        ),
        "Shared generation history",
    )
    pair = data["choices"]
    if changed:
        a, b = single[stop - 1], batched[stop - 1]
        require(
            data["different_logits"][-1] > 0
            and data["different_scores"][-1] > 0
            and pair["ids"] == [a, b]
            and len(pair["tokens"]) == 2
            and all(isinstance(v, str) for v in pair["tokens"]),
            "Token choice",
        )
        for key, choice in (("single_scores", a), ("batch_scores", b)):
            x, y = pair[key]
            winner = min(a, b) if x == y else a if x > y else b
            require(
                math.isfinite(x) and math.isfinite(y) and winner == choice,
                "Score ordering",
            )
    else:
        require(pair is None, "Unexpected divergence")
    return changed


def first_observation(record, points, size):
    if record is None:
        return
    n = record["elements"]
    require(
        0 <= record["matched_before"] < points
        and n == math.prod(record["shape"])
        and 0 <= record["offset"] < n
        and 0 < record["different_elements"] <= n
        and bool(record["name"]),
        "First unequal tensor",
    )
    if "replay" not in record:
        return
    r = record["replay"]
    single, batch = r["first_input"], r["batched_input"]
    require(
        batch == [size * single[0], *single[1:]]
        and ".output." in record["name"]
        and r["different_original_replay"] == 0
        and r["different_single_replay"] == 0
        and 0 <= r["different_repeated_replay"] <= n
        and 0 <= r["different_single_vs_repeated"] <= n,
        "Projection replay",
    )
    if r["module"] == "Linear":
        require(
            r["weight_shape"] == [record["shape"][-1], single[-1]]
            and record["shape"][:-1] == single[:-1]
            and r["different_repeated_replay"] == 0
            and r["different_single_vs_repeated"] == record["different_elements"],
            "Change of matrix row count alone",
        )


def batch_effect(data, model, batches, short_ids):
    """Changes relative to a different input shape are observations, not failures."""
    verify_environment(model, data["environment"], seed=42)
    individuals = data["individual"]
    lengths = batches["cases"]["8"]["non_padding"]
    groups = data["groups"]
    points = data["trace_points"]
    require(
        [row["input_tokens"] for row in individuals] == lengths
        and individuals[0]["ids"] == short_ids
        and len({row["input_ids_sha256"] for row in individuals}) == 8
        and set(groups) == set(batches["cases"])
        and len(points) == 2
        and min(points) > 40,
        "Batch controls",
    )
    for row in individuals:
        digest = row["input_ids_sha256"]
        require(
            len(digest) == 64
            and set(digest) <= set("0123456789abcdef")
            and len(row["ids"]) == 32
            and all(0 <= t < VOCAB for t in row["ids"]),
            "Single prompt",
        )
        check_default(row["default"], 1)
    expected = individuals[0]["input_ids_sha256"]
    result = {}
    for name, case in groups.items():
        size = int(name)
        mixed = case["mixed"]["ids"]
        require(
            set(case) == {"mixed", "repeated"}
            and mixed == batches["cases"][name]["ids"],
            "Original mixed-batch generation",
        )
        item = {
            "first_change_vs_individual": [
                first_change(single["ids"], batch)
                for single, batch in zip(individuals[:size], mixed, strict=True)
            ]
        }
        for kind, sample in case.items():
            check_default(sample["default"], size)
            ids = sample["ids"]
            require(
                sample["first_input_ids_sha256"] == expected
                and sample["non_padding"]
                == (lengths[:size] if kind == "mixed" else [49] * size)
                and len(ids) == size
                and all(
                    len(seq) == 32 and all(0 <= t < VOCAB for t in seq) for seq in ids
                ),
                "Prompt controls",
            )
            p = sample["same_prefix"]
            flip = prefix_comparison(p, short_ids, ids[0])
            events = sample["first_difference"]
            for phase, count in zip(("prefill", "first_decode"), points, strict=True):
                first_observation(events[phase], count, size)
            item[kind] = {
                "first_changed_token": flip,
                "first_step_different_logits": p["different_logits"][0],
                "first_difference": events,
            }
        result[name] = item
    total = (len(individuals) + 2 * sum(map(int, groups))) * 32
    return {
        "fixed_shapes": {
            "matched_tokens": total,
            "fp32_logits": total * VOCAB,
            "fp32_scores": total * VOCAB,
            "different_elements": 0,
        },
        "stock_pytorch": result,
    }
