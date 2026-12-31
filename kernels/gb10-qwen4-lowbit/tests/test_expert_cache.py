"""Adversarially change one selected raw word, the mask or the reloaded trace."""

import copy
from types import SimpleNamespace

import pytest
import torch

import expert_cache_check as check


def test_compare_all_fields_and_refuse_extra_storage():
    from expert_cache_run import compare

    lo, hi, target = {}, {}, {}
    mask = [0, 3, 1, 2] * 2560
    bits = check.model.widths.choices(mask)
    for i, values in enumerate(bits):
        key = f"{i // 2}.mlp.experts.{('up', 'down')[i % 2]}."
        for place, fields, child, k in (
            (lo, ("bias", "column", "high", "low", "scale"), "three.", 3),
            (hi, ("low",), "four.", 4),
        ):
            for name in fields:
                x = torch.arange(8 if name == "bias" else 256, dtype=torch.int16)
                place[key + name] = x
                rows = [j for j, b in enumerate(values) if k == b]
                target[key + child + name] = x.clone() if name == "bias" else x[rows]

    def wrap(t):
        return SimpleNamespace(get_tensor=t.__getitem__, keys=t.keys)

    def run():
        return compare("", mask, wrap(lo), wrap(hi), wrap(target))

    rows = run()
    assert len(rows) == 80 and all(x["fields"] == 6 and x["p4"] == 128 for x in rows)
    k = "39.mlp.experts.down.four.low"
    target[k][-1] ^= 1
    with pytest.raises(ValueError, match="Different compact source bytes"):
        run()
    target[k][-1] ^= 1
    target[k + ".lookup"] = torch.zeros(256)
    with pytest.raises(ValueError, match="Unexpected expert keys"):
        run()


def test_refuse_schedule_or_proof_change():
    keys = (
        "cache",
        "portable_bytes",
        "file_bytes",
        "mask",
        "source_bytes",
        "proof",
        "restored",
    )
    row = {k: 17 for k in keys}
    row["run"] = {"schedule": "abc"}
    check.pair(row, copy.deepcopy(row))
    for k in (*keys, "run"):
        copy2 = copy.deepcopy(row)
        copy2[k] = {"schedule": "def"} if k == "run" else 18
        with pytest.raises(ValueError):
            check.pair(row, copy2)
