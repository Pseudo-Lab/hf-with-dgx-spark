import copy

import pytest

import parity_holdout_check as h


def test_holdout_pairing_and_families():
    runs = {k: h.ev.read(h.final_summary.DEST / (k + ".json")) for k in h.OTHERS}
    # Use the same public data twice to exercise a null contrast.
    for name in h.inv.NAMES:
        runs[name] = copy.deepcopy(runs["reference"])
    panel = {k: v["results"] for k, v in runs.items()}
    elapsed = {k: v["seconds"] for k, v in runs.items()}
    rows, report = h.summary(panel, elapsed, repeats=64)
    assert (
        len(rows) == 20 and len(report["changes"]) == 15 and len(report["tests"]) == 20
    )
    same = [r for r in report["tests"] if r["baseline"] == h.inv.BASE]
    assert len(same) == 4 and {r["metric"] for r in same} == set(h.paired.METRICS)
    assert all(r["delta_interval_pp"] == [0, 0] and r["p_holm"] == 1 for r in same)
    assert rows[-1]["exact_output"] == rows[-1]["exact_logits"] == 450
    panel[h.inv.CODED][0]["ids_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        h.summary(panel, elapsed, repeats=8)
