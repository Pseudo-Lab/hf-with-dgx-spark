"""Small layout checks and mutations of a previously published fixture."""

import copy
import hashlib
import json
import math
import struct

import pytest

import budgets
import evidence as ev
import parity_inventory as inv
import parity_model_check as check
import plans


def test_inventory_parses_empty_tag_and_rejects_incomplete_ranges(tmp_path):
    file = tmp_path / "tiny.safetensors"
    meta = {"format": "check"}
    header = {
        "__metadata__": meta,
        "empty": {"shape": [0], "dtype": "U8", "data_offsets": [0, 0]},
        "side": {"shape": [3], "dtype": "I32", "data_offsets": [0, 12]},
    }
    content = b"abcdeghijklm"

    def write():
        text = json.dumps(header).encode()
        file.write_bytes(struct.pack("<Q", len(text)) + text + content)
        return len(text) + 8

    expected = write()
    base, tensors, digest, n = inv.inspect_file(file)
    assert (
        n == expected
        and base == meta
        and digest == hashlib.sha256(file.read_bytes()).hexdigest()
    )
    assert tensors["side"] == ["I32", [3], 12, hashlib.sha256(content).hexdigest()]
    assert tensors["empty"][2] == 0
    for data in (file.read_bytes() + b"*", file.read_bytes()[:-1]):
        file.write_bytes(data)
        with pytest.raises(ValueError):
            inv.inspect_file(file)
    header["side"]["data_offsets"] = [0, 11]
    write()
    with pytest.raises(ValueError):
        inv.inspect_file(file)


def matrices(coded):
    rows = {}
    for i in range(40):
        for p, (m, k) in inv.PARTS.items():
            start = f"{inv.ROOT}{i}.mlp.experts.{p}."
            if coded:
                rows[start + "tag"] = ["U8", [0], 0, hashlib.sha256().hexdigest()]
                rows[start + "code"] = [
                    "I32",
                    [256, m, k // 128, 3],
                    256 * m * k // 128 * 12,
                    "e" * 64,
                ]
                start += "base."
            for key, shape in {
                "low": [256, m, k // 8],
                "high": [256, m, k // 16],
                "column": [256, k],
                "bias": [1024, 2],
                "scale": [256, m, k // 128],
            }.items():
                rows[start + key] = [
                    "I16" if key in ("high", "low") else "F16",
                    shape,
                    2 * math.prod(shape),
                    "d" * 64,
                ]
    return rows


def test_common_tensors():
    a, extra = inv.separate(matrices(False), False)
    b, side = inv.separate(matrices(True), True)
    assert not extra and a == b and len(side) == 80
    assert sum(t[2] for t in side.values()) == 12 * budgets.EXPERTS // 128
    for name in ("code", "tag", "base.bias", "base.high"):
        data = matrices(True)
        data.pop(inv.ROOT + "10.mlp.experts.down." + name)
        with pytest.raises(ValueError):
            inv.separate(data, True)


def fixture(folder):
    """Reuse the same recorded outputs on both arms to test the null case."""
    audit = {}
    for i, name in enumerate(inv.NAMES):
        r = ev.read(ev.OUT / "hybrid.json")
        r["profile"] = name
        # The old RMS binary had its own revision. This test uses a
        # temporary uniform build ID for both arms of the synthetic pair.
        for package in r["build"].values():
            package["kernel"]["commit"] = "0" * 40
        options, layout = plans.layout(name, ev.OUT)
        r.update(
            options=options, storage=layout, model_bytes=layout["model_bytes"] + 280
        )
        r["cache"] = {"bytes": r["model_bytes"] + 1024, "sha256": str(i) * 64}
        if name == inv.BASE:
            r["stripped"] = {"source": "1" * 64, "bytes": 12 * budgets.EXPERTS // 128}
        (folder / (name + ".json")).write_text(json.dumps(r))
        a = ev.read(ev.OUT / "hybrid-answers.json")
        a["profile"] = name
        a["build"] = r["build"]
        (folder / (name + "-answers.json")).write_text(json.dumps(a))
        t, x = inv.separate(matrices(i == 1), i == 1)
        groups = inv.groups(t)
        groups["ple"] = [4, layout["ple_bytes"], "a" * 64]
        groups["other"] = [
            1,
            layout["packed_linear_bytes"] + layout["other_bytes"] + 280,
            "b" * 64,
        ]
        audit[name] = {
            **r["cache"],
            "header": 1024,
            "groups": groups,
            "residuals": len(x),
            "extra_bytes": layout.get("residual_bytes", 0),
            "extra_sha256": ev.fingerprint(x),
        }
    audit["verified"] = ev.fingerprint(audit)
    (folder / "payload.json").write_text(json.dumps(audit))
    return audit


def test_crossover_null_and_tampering(tmp_path):
    audit = fixture(tmp_path)
    output = check.report(tmp_path, ev.OUT, git=False, write=True)
    assert len(output.splitlines()) == 6
    detail = ev.read(tmp_path / "comparisons.json")
    comparison = detail["controls"][inv.BASE]
    assert (
        comparison["leading"]["same_ids"] == 250 and comparison["same_widths_control"]
    )
    assert detail["layouts"][inv.CODED]["resident_model_bpw"] < 4
    runs = {k: ev.read(tmp_path / (k + ".json")) for k in inv.NAMES}
    for field in ("routed", "ple", "other"):
        wrong = copy.deepcopy(audit)
        wrong[inv.BASE]["groups"][field][-1] = "f" * 64
        del wrong["verified"]
        wrong["verified"] = ev.fingerprint(wrong)
        with pytest.raises(ValueError):
            inv.validate(wrong, runs)
    runs[inv.BASE]["stripped"]["source"] = "c" * 64
    with pytest.raises(ValueError):
        inv.validate(audit, runs)
    runs[inv.CODED]["options"]["cyclic"] = False
    with pytest.raises(ValueError):
        ev.validate_weights(runs[inv.CODED])
