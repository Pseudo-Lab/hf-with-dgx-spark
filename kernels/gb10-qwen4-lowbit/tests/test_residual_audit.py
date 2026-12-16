"""Audit mutations should fail before producing any W2/W3 recovery tables."""

import copy

import pytest

import residual_check as rc


@pytest.mark.parametrize("bits", [2, 3])
@pytest.mark.parametrize("spec", rc.cyclic.PARTS)
def test_actual_storage(bits, spec):
    _, m, k = spec
    sizes = rc.SIGNS.sizes(bits, m, k)
    assert sizes["sign"] == sizes["full"] == sizes["walsh"]
    assert sizes["trim"] == sizes["walsh24"]
    assert 8 * sizes["trim"] / m / k < bits + 1
    assert sizes["trim"] < sizes["direct"]
    assert 8 * sizes["full"] / m / k > bits + 1.25
    coded = rc.PARITY.sizes(bits, m, k)
    assert coded["e4initial"] == coded["e4"] == sizes["trim"]
    assert coded["h16initial"] == coded["h16"] == coded["e4"] - m * k // 128
    assert rc.PARITY.fixed_bytes("h16") == 4096
    assert rc.PARITY.fixed_bytes("e4") == 0


@pytest.mark.parametrize("p", [rc.SIGNS, rc.PARITY])
def test_replay_rejects_dropped_rows_mutations_and_reordering(p):
    part = rc.cyclic.PARTS[0]
    vals = {name: [f"{j:064x}" for j in range(40)] for name in p.paths}
    rows = [
        {
            "part": part[0],
            "bits": 2,
            "layer": i,
            "eager": {k: t[i] for k, t in vals.items()},
        }
        for i in range(40)
    ]
    sample = {
        "part": part[0],
        "bits": 2,
        "tiles": p.layout(part[0], 2),
        "initial": vals,
        "final": copy.deepcopy(vals),
        "us": [[name, 1 if name.startswith("rust") else 2] for name in p.order],
    }

    def verify(obj, rows=rows):
        return rc.validate_stream(obj, part, 2, rows, p)

    assert len(p.order) == 72 and all(
        d["pairs"] == d["wins"] == 12 and d["median_ratio"] == 2 for d in verify(sample)
    )
    with pytest.raises(ValueError):
        verify(sample, rows[:-1])
    for target in ("initial", "final"):
        z = copy.deepcopy(sample)
        z[target][p.timed[0][2]].reverse()
        with pytest.raises(ValueError):
            verify(z)
    for field in ("drop", "swap", "tile", "nan", "bool"):
        z = copy.deepcopy(sample)
        if field == "drop":
            z["us"].pop()
        elif field == "swap":
            z["us"][:2] = z["us"][:2][::-1]
        elif field == "tile":
            z["tiles"][p.timed[1][1]][1] += 64
        elif field == "bool":
            z["us"][0][1] = True
        else:
            z["us"][0][1] = float("nan")
        with pytest.raises(ValueError):
            verify(z)


@pytest.mark.parametrize("p", [rc.SIGNS, rc.PARITY])
def test_panel_gate(p):
    old = rc.ev.read(rc.PRIOR)["rows"][0]
    _, m, k = rc.cyclic.PARTS[0]
    q = old["values"] // 128
    row = {
        key: old[key]
        for key in (
            "layer",
            "expert",
            "bits",
            "values",
            "part",
            "input_sha256",
            "energy",
            "weighted_energy",
        )
    }
    row["stable_sha256"] = old["stable_sha256"][-1]
    h = old["decoded_sha256"][-1]
    row.update(prior="0" * 64, methods={}, eager=dict.fromkeys(p.paths, h), panels={})
    for name, size in p.sizes(2, m, k).items():
        item = {
            "bytes": size,
            "decoded": h,
            "sse": old["sse"][-1],
            "weighted_sse": old["weighted_sse"][-1],
        }
        if name not in ("direct", "base"):
            item.update(
                mode_counts=[q, 0] + [0] * 14 if name == "sign" else [0, q] + [0] * 14,
                code="1" * 64,
                tag="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
                if p.fixed_bytes(name)
                else "2" * 64,
                rust=h,
                disabled=0,
            )
            item["weighted_sse"] *= 0.5
        row["methods"][name] = item
    for a, b in p.pairs:
        row["panels"][f"{a}-{b}"] = [q, 0, 0] if a in ("base", "direct") else [0, q, 0]
    rc.sample(row, old, m, k, p)
    for field, bad in (
        ("decoded", "f" * 64),
        ("bytes", 1),
        ("mode_counts", [q] * 16),
        ("disabled", -1),
        ("sse", 0),
        ("weighted_sse", 100 * old["weighted_sse"][-1]),
    ):
        z = copy.deepcopy(row)
        z["methods"][p.timed[0][0]][field] = bad
        with pytest.raises(ValueError):
            rc.sample(z, old, m, k, p)
    row["panels"]["-".join(p.pairs[0])] = [q - 1, 0, 1]
    with pytest.raises(ValueError):
        rc.sample(row, old, m, k, p)


def test_paired_controls_and_shared_dictionary():
    controls, coded = [], []
    for bits in (2, 3):
        for layer in range(2):
            for part, m, k in rc.cyclic.PARTS:
                for records, spec in ((controls, rc.SIGNS), (coded, rc.PARITY)):
                    methods = {
                        name: {
                            "bytes": n,
                            "weighted_sse": 0.5 if name == "e4" else 1.0,
                            "sse": 1.0,
                        }
                        for name, n in spec.sizes(bits, m, k).items()
                    }
                    records.append(
                        {
                            "layer": layer,
                            "part": part,
                            "bits": bits,
                            "prior": "0",
                            "input_sha256": "1",
                            "stable_sha256": ["2"],
                            "methods": methods,
                        }
                    )
    comparisons = list(rc.paired(coded, controls))
    assert len(comparisons) == 30
    for row in comparisons:
        n = row["matrices"]
        if row["part"] == "all":
            assert n == 4
            if row["control"] == "trim" and row["test"] == "h16":
                assert row["saved_bytes"] == 2 * 3 * 512 * 2048 // 128 - 4096
        if row["test"] == "e4":
            assert row["weighted_sse_wins"] == n and row["weighted_sse_ratio"] == 0.5
        assert row["sse_wins"] == 0
    with pytest.raises(ValueError):
        list(rc.paired(coded, controls[::-1]))
    coded[0]["methods"]["direct"]["sse"] += 1
    with pytest.raises(ValueError):
        list(rc.paired(coded, controls))


def test_total_budget_at_boundaries():
    results = {(r["bits"], r["e4"], r["h16"]): r for r in rc.capacity()}
    for d in results.values():
        assert d["resident_model_bytes"] == d["shared_bytes"] + sum(
            d[name + "_bytes"]
            for name in (
                "other",
                "packed_linear",
                "ple",
                "expert_codes",
                "expert_metadata",
            )
        )
    assert results[3, 0, 120]["resident_model_bytes"] == 27_927_665_696
    assert results[3, 26, 94]["margin_bytes"] == 126872
    assert round(results[3, 0, 120]["resident_text_bpw"], 6) == 3.8956
    assert (
        results[2, 0, 120]["resident_text_bpw"]
        < 3
        < results[2, 0, 120]["resident_model_bpw"]
    )
    assert results[3, 120, 0]["margin_bytes"] < 0 < results[3, 112, 0]["margin_bytes"]
    assert results[2, 0, 120]["margin_bytes"] < 0 < results[2, 0, 105]["margin_bytes"]
    for args in ((4, 0, 0), (2, -1, 0), (3, True, 0), (3, 1, 120)):
        with pytest.raises(ValueError):
            rc.budgets.parity_storage(*args)
