"""Independent accounting checks for the matched W11.5 and MTP projection runs."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import expert_check as check


def test_design():
    assert check.ORDER == "ABCDDCBA"
    assert check.PAIRS[0] == "AC"
    assert set(check.PAIRS[1:]) == {"AB", "BC", "AD", "DC"}
    assert check.COUNT == 32212254720
    assert check.expert_bytes(False) == 49580194048
    assert check.expert_bytes(True) == 46324847552
    assert check.draft_bytes(None) == 1788765696
    assert check.draft_bytes(check.PACK) == 581592576
    assert check.footprint(True, 86782441336)["total"] == 83527094840


def sample():
    status = {
        "temperature_c": "68",
        "mem_mhz": "[N/A]",
        "sm_mhz": "2502",
        "power_w": "38.80",
    }
    control = {
        "traces": {"a": {"output": [1, 2, 3], "cache": "old"}},
        "model_bytes": 86782441336,
    }
    return control, {
        "run": 2,
        "method": "C",
        "storage": check.footprint(True, control["model_bytes"]),
        "projection_bits": [8, 4],
        "draft_bytes": 581592576,
        "packed_layers": 4,
        "index_bytes": 335728640,
        "prefill_bytes": 0,
        "switch_s": 0,
        "draft_s": 0.2,
        "capture_s": 8,
        "draft_us": [999] * check.block.EVENTS,
        "before": status,
        "after": status,
        "traces_sha256": check.ev.fingerprint(control["traces"]),
        "greedy_traces": {"a": check.ev.fingerprint([[1, 2, 3], "old"])},
        "public": {"samples": []},
    }


@pytest.mark.parametrize(
    "edit",
    [
        {"method": "A"},
        {"run": 1},
        {"switch_s": 1},
        {"switch_s": -1},
        {"projection_bits": [4, 4]},
        {"draft_bytes": 1788765696},
        {"packed_layers": 3},
        {"prefill_bytes": 1},
        {"draft_us": [41] * 13},
        {"index_bytes": 0},
        {"storage": {}},
        {"before": {}},
        {"capture_s": float("nan")},
        {"traces_sha256": ""},
        {"greedy_traces": {}},
    ],
)
def test_changed_setup(monkeypatch, edit):
    control, row = sample()
    monkeypatch.setattr(check.community, "public", lambda v: None)
    monkeypatch.setattr(check.history, "compare_public", lambda *args: None)
    monkeypatch.setattr(check.history, "proposals", lambda *args, **kwargs: None)
    check.check_run(row, 2, control, {"public": {}})
    with pytest.raises(ValueError):
        check.check_run(row | edit, 2, control, {"public": {}})


def test_unmatched_proposals(monkeypatch):
    monkeypatch.setattr(check.block, "contrast", lambda *args: None)
    item = {
        "ids_sha256": "fixed",
        "drafted": [[1, 1, 1]],
        "matched": [1, 0, 0, 0, 0, 0],
        "checked": [[1, 0, 1]],
        "single_steps": 0,
    }

    def wrap(x):
        return {"public": {"samples": [x]}}

    left = wrap(item)
    right = wrap(item | {"drafted": [[1, 2, 1]]})
    check.paired(left, right, False)
    with pytest.raises(ValueError, match="history"):
        check.paired(left, right, True)
    with pytest.raises(ValueError, match="prompt"):
        check.paired(left, wrap(item | {"ids_sha256": "changed"}), False)


def test_packed_panel():
    import rust_check

    control, row = sample()
    row["draft"] = "mtp-w8a8-w4a8"
    row["switch_s"] = 3.1
    rust_check.placement(row, control, True)
    for edit in [
        {"draft": "rust-mtauto"},
        {"packed_layers": 3},
        {"projection_bits": [4, 8]},
        {"switch_s": 0},
        {"storage": check.footprint(False, control["model_bytes"])},
    ]:
        with pytest.raises(ValueError):
            rust_check.placement(row | edit, control, True)
    with pytest.raises(ValueError):
        rust_check.placement(row, control, False)
    rust_check.placement(
        {"draft": "rust-mtauto", "draft_bytes": 1788765696}, control, False
    )


def test_tile_plan():
    import expert_tiles_check as tiles

    stages = list(tiles.plan())
    assert len(stages) == 19
    assert all(0 <= shared <= 8 and size <= 65536 for phase, n, shared, size in stages)
    assert stages[0] == ("decode", 1, 0, 8)
    assert stages[-1] == ("prefill", 129, 0, 129 * 127)
    assert len(set(stages)) == len(stages)
    data = {
        "control": "x",
        "runs": {
            "prior": {"ms": [2.0] * 12, "output": "x"},
            "rust": {"ms": [1.0] * 12, "output": "x"},
        },
    }
    assert tiles.times(data) == (62.5, 31.25, 2.0, 2.0, 2.0, 12)
    with pytest.raises(ValueError, match="output"):
        tiles.times(data | {"control": "y"})
    data["runs"]["rust"]["ms"][3] = float("inf")
    with pytest.raises(ValueError, match="timings"):
        tiles.times(data)


def test_three_way_pairing():
    from collections import Counter

    import expert_tiles_check as tiles

    scheduled = list(tiles.sequences(tiles.TRIPLE))
    assert len(scheduled) == 12
    assert len(set(scheduled)) == 6
    for col in zip(*scheduled, strict=True):
        assert Counter(col) == dict.fromkeys(tiles.TRIPLE, 4)
    entry = {
        "control": "x",
        "order": [list(seq) for seq in scheduled],
        "runs": {
            "prior": {"ms": [2.0] * 12, "output": "x"},
            "earlier": {"ms": [3.0] * 12, "output": "x"},
            "rust": {"ms": [1.0] * 12, "output": "x"},
        },
    }
    assert tiles.times(entry, tiles.TRIPLE) == (
        62.5,
        31.25,
        2.0,
        2.0,
        2.0,
        12,
        93.75,
        3.0,
        3.0,
        3.0,
        12,
    )
    with pytest.raises(ValueError, match="order"):
        tiles.times(entry | {"order": entry["order"][:-1]}, tiles.TRIPLE)
    entry["runs"]["earlier"]["output"] = "y"
    with pytest.raises(ValueError, match="output"):
        tiles.times(entry, tiles.TRIPLE)


def test_previous_revision():
    import expert_tiles_check as tiles

    meta = {
        "kernel-builder": {"commit": "a" * 40},
        "kernel": {"commit": tiles.PREVIOUS, "dirty": False},
    }
    new = meta | {"kernel": {"commit": "b" * 40, "dirty": False}}
    data = {"previous": meta, "build": {tiles.ev.HERE.name: new}}
    tiles.previous_build(data)
    for bad in (
        new,
        meta | {"kernel": {**meta["kernel"], "dirty": True}},
        meta | {"kernel-builder": {"commit": "a" * 38}},
    ):
        with pytest.raises(ValueError, match="earlier"):
            tiles.previous_build(data | {"previous": bad})


def test_wide_design():
    assert check.WIDE_PAIRS[0] == "AB"
    assert [check.settings(key, True) for key in "ABCD"] == [
        (True, [8, 4], 5),
        (True, [8, 4], 7),
        (True, [4, 4], 7),
        (True, [4, 4], 5),
    ]
    assert check.draft_bytes([4, 4]) == 569009664
    assert check.greedy.RESIDENT == 3196059648


@pytest.mark.parametrize("i", range(8))
def test_wide_flags(monkeypatch, i):
    control, row = sample()
    key = check.ORDER[i]
    compact, bits, depth = check.settings(key, True)
    assert compact
    row.update(
        run=i,
        method=key,
        depth=depth,
        switch_s=1 if i == 0 else 0,
        packed_layers=4,
        draft_bytes=check.draft_bytes(bits),
        projection_bits=bits,
        prefill_bytes=check.greedy.RESIDENT,
    )
    monkeypatch.setattr(check.community, "public", lambda x: None)
    monkeypatch.setattr(check.history, "compare_public", lambda *args: None)

    def check_mode(samples, observed, *, mtp_auto):
        assert observed == depth and mtp_auto

    monkeypatch.setattr(check.history, "proposals", check_mode)
    check.check_run(row, i, control, {"public": {}}, wide=True)
    for edit in (
        {"depth": 12 - depth},
        {"prefill_bytes": 0},
        {"projection_bits": [4, 8]},
        {"switch_s": int(i != 0)},
    ):
        with pytest.raises(ValueError):
            check.check_run(row | edit, i, control, {"public": {}}, wide=True)
    with pytest.raises(ValueError):
        check.check_run(row, i, control, {"public": {}})


def test_wide_evaluation_requires_packed_experts():
    import rust_check

    control, row = sample()
    row.update(draft="mtp-w8a8-w4a8", switch_s=1, depth=7)
    rust_check.placement(row, control, True, wide=True)
    with pytest.raises(ValueError):
        rust_check.placement(row, control, True)
    with pytest.raises(ValueError):
        rust_check.placement(row, control, False, wide=True)
    with pytest.raises(ValueError):
        rust_check.placement(row | {"depth": 5}, control, True, wide=True)


@pytest.mark.parametrize("i", range(8))
def test_head_and_qkv(monkeypatch, i):
    control, row = sample()
    assert check.GROUPED_INDEX == 271173632
    key = check.ORDER[i]
    assert check.settings(key, False, True) == (True, [8, 4], 7)
    with pytest.raises(ValueError):
        check.settings(key, True, True)
    native = {
        "matrices": 30,
        "bits": 12,
        "bytes": check.QKV_WEIGHTS * 49 // 32 + 128,
        "side": 128,
    }
    rust = {
        "matrices": 30,
        "bits": 11,
        "bytes": check.QKV_WEIGHTS * 23 // 16 + 64,
        "side": 64,
    }
    grouped = key in ("B", "C")
    layout = rust if key in ("C", "D") else native
    row.update(
        run=i,
        method=key,
        depth=7,
        switch_s=int(i == 0),
        qkv_s=int(i in (2, 6)),
        qkv=layout,
        index_bytes=check.GROUPED_INDEX if grouped else check.greedy.INDEX_BYTES,
        screen_bits=4 if grouped else 5,
        prefill_bytes=check.greedy.RESIDENT,
    )
    row["storage"]["total"] += layout["bytes"] - native["bytes"]
    monkeypatch.setattr(check.community, "public", lambda x: None)
    monkeypatch.setattr(check.history, "compare_public", lambda *args: None)
    monkeypatch.setattr(check.history, "proposals", lambda *args, **kwargs: None)
    check.check_run(row, i, control, {"public": {}}, native_qkv=native)
    active = {"tables": 50, "bytes": check.GATE_WEIGHTS * 23 // 16 + 64, "side": 64}
    off = {"tables": 0, "bytes": 0, "side": 0}
    case = row | {
        "screen_bits": 4,
        "index_bytes": check.GROUPED_INDEX,
        "gate_kv": active if grouped else off,
    }

    def audit(test):
        check.check_run(
            test, i, control, {"public": {}}, native_qkv=native, gate_kv=True
        )

    audit(case)
    for change in (
        {"gate_kv": off if grouped else active},
        {"gate_kv": dict(active, side=63)},
        {"screen_bits": 5},
        {"index_bytes": check.greedy.INDEX_BYTES},
    ):
        with pytest.raises(ValueError):
            audit(case | change)
    for edit in (
        {"depth": 5},
        {"qkv_s": 1 - row["qkv_s"]},
        {"qkv": dict(layout, side=layout["side"] + 1)},
        {"qkv": dict(layout, matrices=20)},
        {"screen_bits": 9 - row["screen_bits"]},
        {"index_bytes": row["index_bytes"] - 8192},
        {"storage": dict(row["storage"], total=row["storage"]["total"] + 1)},
    ):
        with pytest.raises(ValueError):
            check.check_run(row | edit, i, control, {"public": {}}, native_qkv=native)


def test_joint_evaluation_metadata():
    import rust_check

    control, row = sample()
    n = check.QKV_WEIGHTS
    row.update(
        qkv_native={
            "matrices": 30,
            "bits": 12,
            "bytes": n * 49 // 32 + 128,
            "side": 128,
        },
        qkv={"matrices": 30, "bits": 11, "bytes": n * 23 // 16 + 64, "side": 64},
        draft="mtp-w8a8-w4a8",
        switch_s=1,
        depth=7,
        screen_bits=4,
    )
    row["storage"]["total"] += row["qkv"]["bytes"] - row["qkv_native"]["bytes"]
    rust_check.placement(row, control, True, wide=True, head_qkv=True)
    for bad in ({"screen_bits": 5}, {"depth": 5}, {"qkv": row["qkv_native"]}):
        with pytest.raises(ValueError):
            rust_check.placement(row | bad, control, True, wide=True, head_qkv=True)
    with pytest.raises(ValueError):
        rust_check.placement(row, control, True, wide=True)


def projection_layout(rust):
    result = {}
    for name, (n, m, k) in check.EXTRA_SHAPES.items():
        side = (64 if rust else 128) * n
        result[name] = {
            "bits": 11 if rust else 12,
            "matrices": n,
            "side": side,
            "bytes": n * m * k * (46 if rust else 49) // 32 + side,
        }
    return result


def active_gates():

    control, row = sample()
    n = check.QKV_WEIGHTS
    row.update(
        qkv_native={
            "matrices": 30,
            "bits": 12,
            "bytes": n * 49 // 32 + 128,
            "side": 128,
        },
        qkv={"matrices": 30, "bits": 11, "bytes": n * 23 // 16 + 64, "side": 64},
        draft="mtp-w8a8-w4a8",
        switch_s=1,
        depth=7,
        screen_bits=4,
        gate_kv={"tables": 50, "side": 64, "bytes": check.GATE_WEIGHTS * 23 // 16 + 64},
    )
    row["storage"]["total"] += row["qkv"]["bytes"] - row["qkv_native"]["bytes"]
    return control, row


def test_gate_kv_evaluation_metadata():
    import rust_check

    control, row = active_gates()
    rust_check.placement(row, control, True, wide=True, head_qkv=True, gate_kv=True)
    with pytest.raises(ValueError):
        rust_check.placement(row, control, True, wide=True, head_qkv=True)
    for edit in ({"side": 64.0}, {"tables": 40}, {"bytes": 0}):
        with pytest.raises(ValueError):
            rust_check.placement(
                row | {"gate_kv": row["gate_kv"] | edit},
                control,
                True,
                wide=True,
                head_qkv=True,
                gate_kv=True,
            )


def test_all_attention_storage(monkeypatch):
    # Reuse the complete earlier observations as a fixture and change
    # only the hypothetical placement. No synthetic timing is published.
    import copy

    data = check.ev.read(check.OUT.with_name("gate-kv") / "experts.json")
    ref, control, natural, plain = check.greedy.controls(
        check.ev.OUT, check.ev.OUT.parent / "accelerated", git=False
    )
    check.analyze(data, ref, control, natural, plain, git=False, gate_kv=True)
    assert sum(n * m * k for n, m, k in check.EXTRA_SHAPES.values()) == 754974720

    job = copy.deepcopy(data)
    job.update(study="attn-proj", extra_native=projection_layout(False))
    base = data["runs"][2]
    for i, row in enumerate(job["runs"]):
        use = row["method"] in ("C", "D")
        row.update(
            qkv=base["qkv"],
            qkv_s=int(i == 0),
            extra=projection_layout(use),
            extra_s=int(i in (2, 6)),
        )
        row["storage"]["total"] = base["storage"]["total"] + sum(
            row["extra"][k]["bytes"] - job["extra_native"][k]["bytes"]
            for k in check.EXTRA_SHAPES
        )
    monkeypatch.setattr(check.retrieval_check, "provenance", lambda *a, **kw: None)

    def audit():
        return check.analyze(
            job, ref, control, natural, plain, git=False, attn_proj=True
        )

    summary = audit()
    assert len(check.table(summary, attn_proj=True).splitlines()) == 5
    assert summary["summary"]["C"]["projection_bytes"] == 754974720 * 23 // 16 + 80 * 64
    assert (
        summary["summary"]["B"]["projection_bytes"] == 754974720 * 49 // 32 + 80 * 128
    )
    for i, field, bad in (
        (0, "extra", projection_layout(True)),
        (1, "qkv_s", 1),
        (2, "extra_s", 0),
        (2, "extra", projection_layout(False)),
        (3, "gate_kv", base["gate_kv"]),
        (4, "extra", {}),
        (5, "qkv", data["qkv_native"]),
        (6, "extra_s", 0),
        (7, "storage", base["storage"] | {"total": 0}),
    ):
        row = job["runs"][i]
        before = row[field]
        row[field] = bad
        with pytest.raises(ValueError):
            audit()
        row[field] = before
    for field in ("matrices", "bits", "bytes", "side"):
        change = projection_layout(True)
        change["in_proj_z"][field] += 1
        with pytest.raises(ValueError):
            check.extra_size(change, True)

    # A second 2x2 design. Keep the gates and QKV, vary the number of
    # lanes per escape word (A/D vs B/C), and vary the remaining projections.
    job["study"] = "paired-experts"
    pairs = [4001 + i for i in range(80)]
    delta = 64 * sum((n + 7) // 8 for n in pairs)
    size = check.COUNT * 45 // 32 + check.SIDE[True] + delta
    for i, row in enumerate(job["runs"]):
        compressed = row["method"] in "BC"
        row["gate_kv"] = copy.deepcopy(base["gate_kv"])
        row["pair_counts"] = pairs.copy() if compressed else []
        row["switch_s"] = float(i in (0, 1, 3, 5, 7))
        if compressed:
            row["storage"]["total"] += size - row["storage"]["experts"]
            row["storage"].update(experts=size, side=check.SIDE[True] + delta)

    def audit_pairs():
        return check.analyze(
            job, ref, control, natural, plain, git=False, paired_experts=True
        )

    results = audit_pairs()
    assert len(check.table(results, paired_experts=True).splitlines()) == 5
    assert results["summary"]["C"]["expert_bytes"] == size
    assert results["summary"]["B"]["overflow_pairs"] == sum(pairs)
    assert results["summary"]["A"]["paired_experts"] == 0
    assert results["summary"]["D"]["expert_bytes"] == check.expert_bytes(True)
    with pytest.raises(ValueError):
        audit()
    for i, field, value in (
        (0, "pair_counts", [0] * 80),
        (0, "gate_kv", {"tables": 0, "bytes": 0, "side": 0}),
        (1, "pair_counts", pairs[:-1]),
        (2, "pair_counts", [0] * 80),
        (2, "pair_counts", [pairs[0] + 1, *pairs[1:]]),
        (2, "storage", {**job["runs"][2]["storage"], "side": 0}),
        (3, "switch_s", 0),
        (4, "switch_s", 0.5),
        (7, "pair_counts", pairs),
    ):
        row = job["runs"][i]
        before = row[field]
        row[field] = value
        with pytest.raises(ValueError):
            audit_pairs()
        row[field] = before

    # A third panel. The number of bytes stays constant. A/D and B/C
    # differ only in expert loads. A/B and C/D differ in attention loads.
    job["study"] = "vectors"
    joint = job["runs"][2]
    for i, row in enumerate(job["runs"]):
        q = 30 if i in (2, 3, 4, 5) else 0
        count = 80 if i in (1, 2, 5, 6) else 0
        row.update(
            qkv_s=float(i in (0, 2, 6)),
            extra_s=float(i in (0, 2, 6)),
            storage=copy.deepcopy(joint["storage"]),
            extra=copy.deepcopy(joint["extra"]),
            pair_counts=pairs.copy(),
            vectors={"experts": count, "qkv": q, "extra": 80 if q else 0},
        )

    def audit_vectors():
        return check.analyze(job, ref, control, natural, plain, git=False, vectors=True)

    result = audit_vectors()
    assert len(check.table(result, vectors=True).splitlines()) == 5
    for key in "ABCD":
        d = result["summary"][key]
        assert d["vector_experts"] == (key in "BC")
        assert d["vector_attn"] == (key in "CD")
        assert d["projection_bits"] == 11 and d["paired_experts"] == 1
    with pytest.raises(ValueError):
        audit_pairs()
    for i, k, v in (
        (1, "pair_counts", []),
        (2, "switch_s", 1),
        (4, "extra_s", 1),
        (0, "qkv_s", 0),
        (5, "vectors", {"experts": 80, "qkv": 30, "extra": 79}),
        (6, "vectors", {"experts": 80, "qkv": 30, "extra": 80}),
        (2, "vectors", {"experts": 80, "qkv": 30.0, "extra": 80}),
        (3, "vectors", {"experts": 1, "qkv": 30, "extra": 80}),
        (7, "extra", projection_layout(False)),
    ):
        row = job["runs"][i]
        prev = row[k]
        row[k] = v
        with pytest.raises(ValueError):
            audit_vectors()
        row[k] = prev


def test_overflow_bounds_and_per_matrix_alignment():
    counts = [8000] * 80
    size = check.compact_footprint(10**11, counts)
    altered = counts.copy()
    altered[0] += 1
    altered[1] -= 1
    other = check.compact_footprint(10**11, altered)
    for field in ("side", "experts", "total"):
        assert other[field] - size[field] == 64
    for i, bad in ((0, 2**22 + 1), (1, 2**21 + 1), (2, -1), (3, True), (4, 1.25)):
        invalid = counts.copy()
        invalid[i] = bad
        with pytest.raises(ValueError):
            check.compact_footprint(10**11, invalid)


def test_shared_escape_schedule(monkeypatch):
    import copy

    import expert_tiles_check as tiles

    record = tiles.ev.read(tiles.OUT / "times.json")
    job = copy.deepcopy(record)
    job.update(paired_experts=True, warmups=16, replays=8)
    order = [list(keys) for keys in tiles.sequences(tiles.ORDER)]
    for group in job["groups"]:
        m, k = tiles.SHAPES[group["name"]]
        n = 256 * m * k * len(tiles.LAYERS)
        single = group["layouts"]["rust"]
        counts = [60000] * len(tiles.LAYERS)
        side = single["side"] + sum(counts) * 8
        group["layouts"] = {
            "prior": single,
            "rust": {
                "bytes": n * 45 // 32 + side,
                "side": side,
                "pairs": counts,
                "restored": single["restored"],
            },
        }
        for i, row in enumerate(group["cases"]):
            row["order"] = copy.deepcopy(order)
            row["runs"]["prior"]["ms"] = [2.0] * tiles.ROUNDS
            row["runs"]["rust"]["ms"] = [1.0] * tiles.ROUNDS
    monkeypatch.setattr(tiles.retrieval_check, "provenance", lambda *a, **kw: None)
    data = tiles.report(job, None, False).splitlines()
    assert len(data) == 39
    assert all(row.split(",")[6:9] == ["31.25", "15.625", "2.0"] for row in data[1:])
    for fn in (
        lambda d: d.update(warmups=8),
        lambda d: d.update(replays=4),
        lambda d: d["groups"][0]["layouts"]["rust"].update(pairs=[True] * 8),
        lambda d: d["groups"][0]["layouts"]["rust"].update(side=0),
        lambda d: d["groups"][1]["cases"][2].update(router="0" * 64),
        lambda d: d["groups"][1]["cases"][11]["order"].reverse(),
    ):
        other = copy.deepcopy(job)
        fn(other)
        with pytest.raises(ValueError):
            tiles.report(other, None, False)


def test_vector_attention_design():
    import attention_tiles_check as panel

    assert len(panel.HELD_SPARSE) == 2 and len(panel.HELD_LINEAR) == 8
    assert not set(panel.HELD_LINEAR).intersection((0, 4, 9, 13, 17, 24, 32, 36))
    assert not set(panel.HELD_SPARSE).intersection((7, 11, 15, 19, 23, 27, 31, 39))
    assert all(i % 4 == 3 for i in panel.HELD_SPARSE)
    assert all(i % 4 != 3 for i in panel.HELD_LINEAR)
    for key, parts in panel.GROUPS.items():
        assert panel.methods(key, vectors=True) == ("prior", "candidate")
        schedule = panel.schedule(key, vectors=True)
        assert len(schedule) == 12 and schedule[::2] == [["prior", "candidate"]] * 6
        assert schedule[1::2] == [["candidate", "prior"]] * 6
        layers = list(panel.layers(key, vectors=True)[0])
        src = {k: [panel.ev.fingerprint([i, k]) for i in layers] for k in parts}
        storage = {}
        for k in parts:
            m, n = panel.SHAPES[k]
            storage[k] = {
                "restored": panel.ev.fingerprint(src[k]),
                "bytes": m * n * len(layers) * 46 // 32,
                "side": 0,
                "bits": 11,
            }
        alternate = {k: dict(v) for k, v in storage.items()}
        group = {
            "layers": layers,
            "order": schedule,
            "source": src,
            "storage": {"prior": storage, "candidate": alternate},
        }
        panel.layout(key, group, {}, vectors=True)
        alternate[parts[0]]["side"] += 64
        alternate[parts[0]]["bytes"] += 64
        with pytest.raises(ValueError):
            panel.layout(key, group, {}, vectors=True)


def test_projection_evaluation_metadata():
    import rust_check

    control, row = active_gates()
    enabled = {"wide": True, "head_qkv": True, "gate_kv": True, "attn_proj": True}

    def verify(test, **overrides):
        rust_check.placement(test, control, True, **(enabled | overrides))

    with pytest.raises(ValueError):
        verify(row)
    row.update(
        extra_native=projection_layout(False),
        extra=projection_layout(True),
        extra_s=1.0,
    )
    with pytest.raises(ValueError):
        verify(row)
    row["storage"]["total"] -= 754_974_720 * 3 // 32 + 80 * 64
    verify(row)
    for field in ("extra_native", "extra", "extra_s"):
        with pytest.raises(ValueError):
            verify({k: v for k, v in row.items() if k != field})
    for change in (
        {"extra_s": 0},
        {"extra_s": float("nan")},
        {"extra_native": row["extra"]},
        {"extra": row["extra_native"]},
        {"extra": {}},
    ):
        with pytest.raises(ValueError):
            verify(row | change)
    with pytest.raises(ValueError):
        verify(row, attn_proj=False)
    with pytest.raises(ValueError):
        verify({k: v for k, v in row.items() if k != "gate_kv"}, gate_kv=False)
