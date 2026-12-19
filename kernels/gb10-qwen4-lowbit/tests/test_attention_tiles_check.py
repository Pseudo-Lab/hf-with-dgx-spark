"""Exercise the CPU checker with synthetic times and archived projection hashes."""

import copy
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import attention_tiles_check as check


def example():
    archived = {
        g["name"]: g
        for g in check.ev.read(check.grid.OUT / "rows.json")["groups"]
        if g["bits"] == 12
    }
    data = {
        "repeats": check.grid.REPEATS,
        "rounds": 12,
        "warps": check.WARPS,
        "groups": {},
    }
    for name, keys in check.GROUPS.items():
        group = {
            "layers": list(check.layers(name)[0]),
            "order": check.schedule(name),
            "cases": [],
            "source": {},
            "storage": {"prior": {}, "candidate": {}},
        }
        for key in keys:
            shape = check.SHAPES[key]
            digest = archived.get(key, archived["out_proj"])["source"]
            group["source"][key] = digest
            for method, rows in group["storage"].items():
                compact = method == "candidate" or key == "in_proj_qkv"
                rows[key] = {
                    "bits": 11 if compact else 12,
                    "side": 128,
                    "bytes": 8 * shape[0] * shape[1] * (46 if compact else 49) // 32
                    + 128,
                    "restored": check.ev.fingerprint(digest),
                }
        for d in check.grid.WIDTHS:
            control = archived.get(keys[0], archived["out_proj"])["cases"][d - 1]
            group["cases"].append(
                {
                    "positions": d,
                    "input": control["input"],
                    "control": control["control"],
                    "runs": {
                        k: {
                            "output": control["control"],
                            "ms": [3 if k == "prior" else 2] * 12,
                        }
                        for k in check.methods(name)
                    },
                }
            )
        data["groups"][name] = group
    return data


def test_projection_report(monkeypatch):
    monkeypatch.setattr(check.retrieval_check, "provenance", lambda *a, **kw: None)
    data = example()
    rows = check.report(data, None, git=False).splitlines()
    assert len(rows) == 65 and all(len(row.split(",")) == 14 for row in rows)
    assert sum(int(row.split(",")[2]) for row in rows[1:]) == 26738688
    assert all(row.split(",")[5:9] == ["1.5", "1.5", "1.5", "12"] for row in rows[1:])
    assert all(row.endswith(",1.0,1.0,1.0,0") for row in rows[1:17])
    for mutate in (
        lambda g: g["source"].pop("in_proj_qkv"),
        lambda g: g["storage"]["prior"]["in_proj_z"].update(bits=11),
        lambda g: g["storage"]["candidate"]["in_proj_z"].update(side=1),
        lambda g: g["storage"]["candidate"]["in_proj_z"].update(restored="0" * 64),
        lambda g: g["cases"][0]["runs"]["split"].update(output="0" * 64),
        lambda g: g["cases"][0]["runs"]["candidate"]["ms"].pop(),
        lambda g: g["cases"][4]["runs"]["prior"]["ms"].__setitem__(0, float("nan")),
        lambda g: g["cases"][-1].update(positions=11),
        lambda g: g["order"].reverse(),
        lambda g: g["layers"].reverse(),
    ):
        invalid = copy.deepcopy(data)
        mutate(invalid["groups"]["qkv_z"])
        with pytest.raises(ValueError):
            check.report(invalid, None, git=False)


def test_steady_projection_report(monkeypatch):
    monkeypatch.setattr(check.retrieval_check, "provenance", lambda *a, **kw: None)
    first = example()
    first["verified"] = check.ev.fingerprint(first)
    repeated = copy.deepcopy(first)
    repeated.update(earlier=first["verified"], warmups=256, repeats=32)
    for group in repeated["groups"].values():
        for row in group["cases"]:
            for run in row["runs"].values():
                run["ms"] = [x * 8 for x in run["ms"]]
    assert check.report(repeated, None, git=False, earlier=first) == check.report(
        first, None, git=False
    )
    with pytest.raises(ValueError, match="original"):
        check.report(repeated, None, git=False)
    for change in (
        lambda d: d.update(warmups=128),
        lambda d: d.update(earlier="0" * 64),
        lambda d: d.update(repeats=4),
        lambda d: d["groups"]["q_proj"]["cases"][6].update(input="f" * 64),
        lambda d: d["groups"]["o_proj"]["storage"]["candidate"]["o_proj"].update(
            side=0
        ),
    ):
        broken = copy.deepcopy(repeated)
        change(broken)
        with pytest.raises(ValueError):
            check.report(broken, None, git=False, earlier=first)


def test_parse_does_not_shadow_projection_group():
    import attention_tiles as bench

    inputs = ["snapshot", "results"]
    assert bench.arguments(inputs).steady is None
    assert bench.arguments(inputs + ["--steady", "old"]).steady == Path("old")
    assert bench.arguments(["--vectors", *inputs]).vectors
    assert callable(bench.group)
    with pytest.raises(SystemExit) as error:
        bench.arguments([*inputs, "--vectors", "--steady", "old"])
    assert error.value.code == 2
