"""Check that the joined attention experiment rejects changed records."""

import copy

import pytest
import ranked_panel_check as p


@pytest.mark.parametrize("mode", ["index", "mixer", "striped", "gather"])
def test_same_decoder(monkeypatch, mode):
    import ranked_panel_run as run

    packages = object()

    def prepare(root, plan, native, **kwargs):
        assert root == "model" and kwargs == {"capacity": 32768, "packages": packages}
        assert not native and plan["mode"] == "mixer"
        assert plan.get("striped", False) is (mode == "gather")
        plan["draft_bytes"] = 987
        return "text", "decoder", None

    monkeypatch.setattr(run.dash, "prepare", prepare)
    data = {"mode": mode}
    assert run.prepare("model", data, 32768, packages, gather=mode == "gather") == (
        "text",
        "decoder",
    )
    assert data == {"mode": mode, "draft_bytes": 987}


def test_joint_and_split_graphs():
    p.placement({"joint": [30, 450], "split": [900, 0]})
    for a, b in (
        ([29, 450], [900, 0]),
        ([30, 0], [900, 0]),
        ([30, 450], [900, 1]),
        ([30, 450], [450, 0]),
    ):
        with pytest.raises(ValueError):
            p.placement({"joint": a, "split": b})


def test_real_input_control():
    base = {
        "layers": [
            {
                "layer": i,
                "prefix": "1" * 64,
                "projections": "2" * 64,
                **{s: ["3" * 64, "4" * 64] for s in (*p.ARMS, "serial")},
            }
            for i in range(3, 40, 4)
        ],
        "times_us": {k: [123.4] * 12 for k in p.ARMS},
    }
    p.probe(base)
    for field in ("split", "joint", "serial"):
        for slot in (0, 1):
            changed = copy.deepcopy(base)
            changed["layers"][3][field][slot] = "9" * 64
            with pytest.raises(ValueError):
                p.probe(changed)
    for value in (float("nan"), 0, -1, True):
        changed = copy.deepcopy(base)
        changed["times_us"]["split"][0] = value
        with pytest.raises(ValueError):
            p.probe(changed)
    for name in ("prefix", "projections", "layer"):
        changed = copy.deepcopy(base)
        changed["layers"][4][name] = 0
        with pytest.raises(ValueError):
            p.probe(changed)


def test_use_adjacent_pairs():
    assert p.PLAN == (
        "split",
        "joint",
        "joint",
        "split",
        "joint",
        "split",
        "split",
        "joint",
    )
    v = p.paired({"split": [10, 12, 14, 16], "joint": [5, 4, 14, 32]})
    assert v["wins"] == 2 and v["pairs"] == 4 and v["median_ratio"] == 1.5
    assert v["min_ratio"] == 0.5 and v["max_ratio"] == 3
    assert v["split_us"] == 13 and v["joint_us"] == 9.5
    with pytest.raises(ValueError):
        p.paired({"joint": [1, 2], "split": [1]})


def test_verify_every_proposal(monkeypatch):
    monkeypatch.setattr(p.ranked, "check_runs", lambda *args: None)
    samples = {
        "table": {
            "events": [[15, 15, 12, 11]],
            "series_blocks": 1,
            "wide_projected": 16,
        }
    }
    runs = [
        {"method": "mixer", "arm": arm, "samples": copy.deepcopy(samples)}
        for arm in p.PLAN
    ]
    p.trials(runs, {}, samples)
    for field in samples["table"]:
        bad = copy.deepcopy(runs)
        bad[-1]["samples"]["table"][field] = 0
        with pytest.raises(ValueError):
            p.trials(bad, {}, samples)
    with pytest.raises(ValueError):
        p.trials(runs[1:], {}, samples)


def test_index_both_graphs():
    expected = [30] * 8 + [450]
    valid = {
        "attention": {"torch": expected.copy(), "rust": expected.copy()},
        "index": {"torch": [0] * 9, "rust": expected.copy()},
    }
    p.index_placement(valid)
    for family, arm in (
        ("attention", "rust"),
        ("attention", "torch"),
        ("index", "rust"),
        ("index", "torch"),
    ):
        for i in range(9):
            wrong = copy.deepcopy(valid)
            wrong[family][arm][i] += 1
            with pytest.raises(ValueError):
                p.index_placement(wrong)
    assert p.plan(p.INDEX) == (
        "torch",
        "rust",
        "rust",
        "torch",
        "rust",
        "torch",
        "torch",
        "rust",
    )
    assert p.paired({"torch": [12, 14], "rust": [6, 7]}, p.INDEX)["median_ratio"] == 2


def test_index_replays_identical_inputs():
    data = {
        "table_ids": [1, 2, 3],
        "probe": {
            "layers": [
                {
                    "layer": 3,
                    "prefix": "1" * 64,
                    "projections": "2" * 64,
                    "serial": ["3" * 64, "4" * 64],
                    "joint": [1],
                }
            ]
        },
    }
    later = copy.deepcopy(data)
    later["probe"]["layers"][0].pop("joint")
    p.matched_inputs(data, later)
    for field in ("layer", "serial", "prefix", "projections"):
        changed = copy.deepcopy(later)
        changed["probe"]["layers"][0][field] = 0
        with pytest.raises(ValueError):
            p.matched_inputs(data, changed)
    later["table_ids"] = [1, 2, 4]
    with pytest.raises(ValueError):
        p.matched_inputs(data, later)


@pytest.mark.parametrize("section", ["attention", "index", "striped"])
def test_striped_counts(section):
    active = [30] * 8 + [450]
    valid = {
        "attention": {"plain": active, "striped": active},
        "index": {"plain": active, "striped": active},
        "striped": {"plain": [0] * 9, "striped": active},
    }
    p.index_placement(valid, striped=True)
    for arm in p.STRIPED:
        for i in range(9):
            for value in (True, 31, -1):
                changed = copy.deepcopy(valid)
                changed[section][arm] = list(valid[section][arm])
                changed[section][arm][i] = value
                with pytest.raises(ValueError, match="Missing index"):
                    p.index_placement(changed, striped=True)


def test_striped_handoff():
    from types import SimpleNamespace

    import ranked_panel_run as run

    buffers = {k: SimpleNamespace(keys=object(), striped=False) for k in p.LAYERS}
    runner = SimpleNamespace(prefixes=buffers)
    before = [buf.keys for buf in buffers.values()]
    for current in (True, False, True):
        run.set_layout(runner, current)
        assert runner.rust_striped_k is current
        assert runner._captured_striped_k is current
        assert all(buf.striped is current for buf in buffers.values())
        assert before == [buf.keys for buf in buffers.values()]


@pytest.mark.parametrize(
    "cap,partial", [(16384, [90, 4050, 30]), (32768, [120, 4080, 0])]
)
def test_gathered_counts(cap, partial):
    import ranked_panel_run as run

    active = [30] * 8 + [450]
    assert p.inner(cap, zip(p.WIDTHS, active, strict=True)) == partial
    count = 4 if cap == 16384 else 2
    rows = [(cap, width, count) for width, n in enumerate(partial, 1) for _ in range(n)]
    assert run.gather_counts(cap, rows) == partial
    with pytest.raises(ValueError):
        run.gather_counts(cap, [*rows, (cap, 1, 6 - count)])
    record = {
        k: {side: list(active) for side in p.GATHER}
        for k in ("attention", "striped", "index")
    }
    record["gathered"] = {"striped": [0] * 3, "gather": partial}
    p.gather_placement(record, cap)
    for key in record:
        for name in p.GATHER:
            for i in range(len(record[key][name])):
                data = copy.deepcopy(record)
                data[key][name][i] += 1
                with pytest.raises(ValueError, match="Missing gather"):
                    p.gather_placement(data, cap)
    with pytest.raises(ValueError, match="long"):
        p.gather_placement(record, 8192)


@pytest.mark.parametrize(
    "flags",
    [(True, True, False), (True, False, True), (False, True, True), (False, False, 1)],
)
def test_one_experiment(flags):
    with pytest.raises(ValueError, match="one feature"):
        p.feature(*flags)
