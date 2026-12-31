"""Keep staged loader trials separate from the table audits."""

import pytest

import host_grams_check as check


def test_transport(monkeypatch, tmp_path):
    sample = {"gram_transport": "cpu-host-node", "build": {"n": 1}, "verified": "id"}
    row = {"peak_gib": 56.0, "min_available_gib": 12.5}
    for case in check.pages.model.KEYS:
        for name in ("first", "repeat"):
            row[f"{name}_{case}_ttft_s"] = 0.15
            row[f"{name}_{case}_total_s"] = 0.4
    seen = []

    def read(path):
        seen.append(path.name)
        return sample

    monkeypatch.setattr(check.ev, "read", read)
    monkeypatch.setattr(check.pages, "audit", lambda *args: row)

    def run():
        return check.timing(tmp_path, None, False, {"n": 1})

    result = run()
    assert seen == [f"{i}.json" for i in range(8)]
    assert result["samples"] == 48 and len(result["requests"]) == 6
    assert result["requests"]["repeat_30720"]["median_remaining_s"] == 0.25
    assert result["starts"]["peak_gib"] == {x: [56.0, 56.0] for x in "ABCD"}
    row["first_256_total_s"] = 0.15
    with pytest.raises(ValueError, match="Empty decode"):
        run()
    sample["gram_transport"] = "old"
    with pytest.raises(ValueError, match="Different transport"):
        run()
    sample.update(gram_transport="cpu-host-node", build={})
    with pytest.raises(ValueError, match="Different transport"):
        run()
