"""Adversarial proposal schedules and independent reference hashes."""

import pytest

import rollback_check as audit


def test_all_prefixes():
    eos = set()
    counts = []
    for index in audit.CASES:
        _, count = audit.limits_check.CASES[index]
        ids = [0, 1, 247999, 248311, 2, 100, 42, 17000, 358, 3, 4, 8, 0, 2, 3, 6, 8][
            :count
        ]
        unique = set()
        for width, hits, suffix in audit.plans(index):
            proposal = audit.poison(ids, width, hits, suffix)
            assert len(proposal) == width - 1
            assert proposal[:hits] == ids[1 : 1 + hits]
            assert all(
                a != b
                for a, b in zip(proposal[hits:], ids[hits + 1 : width], strict=True)
            )
            if suffix == "eos":
                assert set(proposal[hits:]) <= set(audit.EOS)
                eos.update(proposal[hits:])
            else:
                assert not set(proposal).intersection(audit.EOS)
            row = audit.schedule(count, width, hits)
            assert row["accepted"][0] == hits
            assert row["checked"][0] + 1 == width
            assert row["accepted"][1:] == row["checked"][1:]
            assert sum(x + 1 for x in row["accepted"]) + row["single"] + 1 == count
            unique.add((width, hits, suffix))
        counts.append(len(unique))
    assert counts == [63, 63, 48]
    assert eos == set(audit.EOS)


@pytest.mark.parametrize(
    ("hits", "suffix"), [(3, "eos"), (1, "full"), (-1, "wrong"), (5, "full")]
)
def test_reject_invalid_schedule(hits, suffix):
    with pytest.raises(ValueError):
        audit.poison([0, 1, 2, 3], 4, hits, suffix)


@pytest.fixture
def example(monkeypatch):
    # Use real stock fingerprints, with source verification stubbed only for this fixture.
    monkeypatch.setattr(audit.retrieval_check, "provenance", lambda *args, **kw: None)
    ref = audit.ev.read(audit.ev.OUT.parent / "boundary" / "reference.json")
    cases = ref["cases"]
    record = {
        "config": audit.CONFIG,
        "control": ref["verified"],
        "build": {"test": {"kernel": {"commit": "a" * 40}}},
        "restored": [audit.ev.fingerprint(cases[i]) for i in audit.CASES],
        "rows": [
            audit.expected(cases[i], i, *p) for i in audit.CASES for p in audit.plans(i)
        ],
    }
    return ref, record


def test_counts(example):
    ref, record = example
    out = audit.audit(record, ref, git=False)
    assert out["pairs"] == 174
    assert out["correct"] == 20 and out["wrong"] == out["eos"] == 77
    assert out["positions_per_path"] == 2022
    assert out["discarded_per_path"] == 2 * (2 * 84 + 56)
    assert out["id_only_rows"] == 2022 - 174 + out["discarded_per_path"]


@pytest.mark.parametrize(
    "field",
    (
        "width",
        "hits",
        "path",
        "projected",
        "input",
        "full",
        "output",
        "state",
        "suffix",
        "case",
    ),
)
def test_bad_state(example, field):
    ref, record = example
    record["rows"][-1][field] = None
    with pytest.raises(ValueError, match="speculative history"):
        audit.audit(record, ref, git=False)


def test_resets_and_widths(example):
    ref, record = example
    record["rows"].pop()
    with pytest.raises(ValueError, match="speculative history"):
        audit.audit(record, ref, git=False)
    record["restored"].pop()
    with pytest.raises(ValueError, match="normal behavior"):
        audit.audit(record, ref, git=False)
