"""A changed mask at identical cost must fail the public payload audit."""

from copy import deepcopy

import pytest

import budgets
import evidence as ev
import h16_allocation_check as choice
import h16_partial_check as check
import parity_inventory as inv


def inventory():
    codes = {}
    for i in range(40):
        for part, (m, k) in inv.PARTS.items():
            name = f"{inv.ROOT}{i}.mlp.experts.{part}.code"
            codes[name] = [
                "I32",
                [256, m, k // 128, 3],
                256 * m * k // 128 * 12,
                ev.fingerprint(name),
            ]
    data = {"codes": codes}
    runs = {}
    for j, name in enumerate((inv.CODED, *check.NAMES)):
        mask = list(choice.uniform(52)) if j else [3] * 40
        extra = check.selected(codes, mask)
        size = budgets.parity_storage(3, 0, sum(mask))["model_bytes"] + 280
        row = {
            "groups": {"test": True},
            "sha256": ev.fingerprint(j),
            "header": 64,
            "bytes": size + 64,
            "extra_sha256": ev.fingerprint(extra),
            "extra_bytes": sum(v[2] for v in extra.values()),
        }
        runs[name] = {
            "options": {"h16_mask": mask} if j else {},
            "model_bytes": size,
            "cache": {"bytes": size + 64, "sha256": row["sha256"]},
        }
        data[name] = row
    data["verified"] = ev.fingerprint(data)
    return data, {inv.CODED: deepcopy(data[inv.CODED])}, runs


def test_inventory():
    data, parent, runs = inventory()
    check.validate(data, parent, runs)
    changed = deepcopy(runs)
    mask = changed[check.PRIMARY]["options"]["h16_mask"]
    mask[:] = mask[1:] + mask[:1]
    with pytest.raises(ValueError):
        check.validate(data, parent, changed)
    for key, update in (("extra_sha256", "e" * 64), ("groups", {}), ("header", True)):
        copy = deepcopy(data)
        copy[check.PRIMARY][key] = update
        del copy["verified"]
        copy["verified"] = ev.fingerprint(copy)
        with pytest.raises(ValueError):
            check.validate(copy, parent, runs)
