"""Regression checks for exact sign reflection and weight-only selection."""

import copy

import pytest

import evidence as ev
import walsh_fit_check as audit


def test_walsh_fit():
    if not (audit.OUT / "fit.json").is_file():
        pytest.skip("Prepare the four pinned panels first")
    d = ev.read(audit.OUT / "fit.json")
    prior = ev.read(audit.base.OUT / "result.json")
    assert audit.audit(d, prior, git=False) == ev.read(audit.OUT / "summary.json")
    for key in audit.PINS:
        original = d["sets"][key]
        for name, error in (
            ("step", "screening"),
            ("levels", "mirror"),
            ("words", "CPU results"),
            ("rows", "matrix"),
        ):
            item = copy.deepcopy(original)
            if name == "step":
                item[name] = 999
            if name == "levels":
                item[name][1][0] ^= 0x8000
            if name == "words":
                item[name] = "0" * 64
            if name == "rows":
                item[name][-1][3] += 1
            with pytest.raises(ValueError, match=error):
                audit.validate_one(key, item)
