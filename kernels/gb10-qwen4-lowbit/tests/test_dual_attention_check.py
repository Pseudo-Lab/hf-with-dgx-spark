"""Protect the paired INT8 schedules, archived outputs and denominators."""

import copy

import pytest

import dual_attention_check as audit


def captures():
    signed = []
    for n in range(1, 9):
        d = 1 if n == 1 else (n + 1) // 2 * 2
        for i in range(40):
            if i % 4 != 3:
                signed.append(f"z_sq_2048_{d}")
            if n >= 3:
                signed.append(f"sq_4096_{d}")
    return {"signed": signed, "dual": audit.expected()}


def test_launches():
    record = captures()
    audit.names(record)
    assert len(record["dual"]) == 550
    assert len(record["signed"]) == 480
    assert sum(x.startswith("z_dual_") for x in record["dual"]) == 210
    assert sum(x.startswith("dual_2048_") for x in record["dual"]) == 70
    assert sum(x.startswith("dual_4096_") for x in record["dual"]) == 120
    record["dual"][33] = "sq_2048_2"
    with pytest.raises(ValueError):
        audit.names(record)


def test_micro():
    row = {
        "op": "out",
        "width": 3,
        "layers": 40,
        "outputs": 40 * 2048 * 3,
        "hashes": ["0" * 64] * 40,
        "us": [(audit.arm(k), 800 if k == "A" else 400) for k in audit.COLD],
    }
    got = audit.gate(row, "out", 3)
    assert got["paired"] and got["gain_pct"] == 100 and got["faster"] == 16
    for update in (
        {"width": 5},
        {"outputs": 0},
        {"hashes": row["hashes"][1:]},
        {"us": row["us"][1:]},
        {"us": row["us"][::-1][1:] + row["us"][:1]},
    ):
        with pytest.raises(ValueError):
            audit.gate(dict(row, **update), "out", 3)


def example():
    profile = "channel4"
    old = audit.prior_data(profile)
    data = {
        "settings": dict(
            audit.common.source.settings(profile, "rust"), rust_dual_attn=True
        ),
        "draft": audit.common.source.layout(65536),
        "calls": captures(),
        "signed_bytes": audit.signed_check.BYTES + audit.EXTRA,
        "prefill_bytes": audit.common.source.greedy_check.RESIDENT,
        "peak": 50 << 30,
        "proof": copy.deepcopy(old["proof"]),
        "schedule": "a" * 64,
    }
    stamp = {"schedule": data["schedule"], "proof": audit.ev.fingerprint(data["proof"])}
    data["checked"] = {key: stamp.copy() for key in audit.ARMS}
    data["trials"] = []
    for k in audit.ORDER:
        ms = 1000 if k == "A" else 500
        rows = [
            {
                "case": name,
                "ttft_ms": 5,
                "total_ms": ms + 5,
                "decode_tok_s": 127000 / ms,
                "output_sha256": data["proof"][name]["output_sha256"],
            }
            for name in audit.common.CASES
        ]
        data["trials"].append(
            {"mode": audit.arm(k), "schedule": data["schedule"], "timed": rows}
        )
    return data, profile, old


def test_model_proof():
    import argparse

    data, profile, old = example()
    p = argparse.ArgumentParser()
    audit.common.source.q.args(p)
    cfg = p.parse_args([])
    cfg.git = False
    ctrl = audit.common.source.references(cfg, profile)[1]

    def check(d):
        return audit.model(d, profile, ctrl, old)

    result = check(data)
    assert result["total"]["gain_pct"]["decode_tok_s"] == 100
    assert result["total"]["decode_tok_s"]["pairs"] == 48
    assert result["total"]["decode_tok_s"]["faster"] == 48
    assert result["positions"] == 768 and result["extra_bytes"] == 190054400
    for key in ("output_sha256", "scores_sha256", "raw_sha256"):
        bad = copy.deepcopy(data)
        bad["proof"]["short"][key] = "f" * 64
        with pytest.raises(ValueError):
            check(bad)
    for k, v in (
        ("signed_bytes", 0),
        ("schedule", "b" * 64),
        ("trials", data["trials"][:-1]),
    ):
        with pytest.raises(ValueError):
            check(dict(data, **{k: v}))
    data["trials"][3]["timed"][1]["output_sha256"] = "f" * 64
    with pytest.raises(ValueError):
        check(data)
