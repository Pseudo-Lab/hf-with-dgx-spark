"""Keep packed proposal evidence separate from screened BF16 verification."""

from copy import deepcopy

import pytest

import lookup_check as audit
import packed_lookup_check as check


def test_packed_prompts_use_independent_balanced_groups():
    first, second = check.orders()
    assert len(first) == len(second) == 17
    assert set(first) == set(second) == set(check.tasks.expanded())
    assert all(a != b for a, b in zip(first, second, strict=True))


def test_packed_prompt_events_check_rejection_without_a_screen():
    prompt = list(range(101, 112))
    actual = prompt[:8] + [200]
    row = {
        "events": [[3, 3, 2, 0], [7, 7, 4, 6]],
        "spans": [[1, 4]],
        "series_blocks": 0,
    }
    audit.events(row, "wide", prompt, actual, 12, screened=False)
    with pytest.raises(ValueError, match="Wrong wide screen"):
        audit.events(row, "wide", prompt, actual, 12)
    with pytest.raises(ValueError, match="Screened"):
        audit.events(
            dict(row, wide_projected=0), "wide", prompt, actual, 12, screened=False
        )
    changed = deepcopy(row)
    changed["events"][1][2] = 3
    with pytest.raises(ValueError, match="first mismatch"):
        audit.events(changed, "wide", prompt, actual, 12, screened=False)


def test_packed_reject_mislabelled_answer_only():
    row = {
        "events": [[3, 3, 2, 0], [7, 7, 4, 6]],
        "spans": [[1, 4]],
        "series_blocks": 0,
    }
    with pytest.raises(ValueError, match="Prompt used by control"):
        audit.events(
            row, "mtp", list(range(101, 112)), list(range(101, 110)), 12, screened=False
        )
