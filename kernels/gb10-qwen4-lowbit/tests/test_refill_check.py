"""Verify that a faster result cannot skip answers or reorder a queue."""

import copy
import random

import pytest

import refill_check as check


@pytest.mark.parametrize("enabled", (False, True))
@pytest.mark.parametrize("n", (2, 7, 16, 17, 25, 50, 64))
def test_admission_waves(n, enabled):
    # Compare the event queue with one step at a time. A one-token job
    # hands its slot back before the next actual model step.
    def brute(lengths):
        jobs = [None] * n
        assigned = []
        tick = 0
        while len(assigned) < len(lengths) or any(jobs):
            if enabled or not any(jobs):
                for i, live in enumerate(jobs):
                    if live is None and len(assigned) < len(lengths):
                        jobs[i] = lengths[len(assigned)]
                        assigned.append((i, tick, tick + jobs[i] - 1))
            if all(x != 1 for x in jobs):
                tick += 1
                jobs = [x - 1 if x else None for x in jobs]
            else:
                jobs = [None if x == 1 else x for x in jobs]
        return assigned, tick

    rng = random.Random(743 + n)
    for lengths in (
        [1] * n * 3,
        [rng.randint(1, 12) for _ in range(5 * n)],
        [1, n] * n,
    ):
        assert check.plan(n, enabled, lengths) == brute(lengths)


@pytest.mark.parametrize("enabled", (False, True))
def test_reject_reused_slot_clock_or_unmatched_output(enabled):
    positions = list(range(4))
    lengths = [1, 3, 2, 2]
    labels = [
        {"correct": i % 2 == 0, "length": n, "output_sha256": str(i)}
        for i, n in enumerate(lengths)
    ]
    schedule, steps = check.plan(2, enabled, lengths)
    items = []
    for i, (slot, first, last) in enumerate(schedule):
        begin = (i if enabled else i // 2) * 10 + first * 100
        items.append(
            {
                "slot": slot,
                "first_step": first,
                "last_step": last,
                "position": i,
                "tokens": lengths[i],
                "output_sha256": str(i),
                "start_ns": begin,
                "first_ns": begin + 1,
                "last_ns": begin + 1 + 80 * (last - first),
            }
        )
    seg = {
        "limit": 3,
        "total_ns": 10**9,
        "steps": steps,
        "screened": steps * 2,
        "items": items,
    }

    def run(data):
        check.audit_segment(data, labels, positions, 3, 2, enabled)

    run(seg)
    result = check.stats([seg], labels, 2)
    assert result["wall_tok_s"] == 8 and result["seconds_per_correct"] == 0.5
    assert result["positions"] == steps * 2 and result["useful"] == 4
    for key, val in [
        ("start_ns", -1),
        ("tokens", 7),
        ("position", 3),
        ("output_sha256", "old"),
        ("slot", 2),
        ("first_step", 0.0),
        ("first_ns", 10**10),
        ("last_step", 9),
        ("last_ns", 0),
    ]:
        broken = copy.deepcopy(seg)
        broken["items"][0][key] = val
        with pytest.raises(ValueError):
            run(broken)
    for change in (
        {"screened": 0},
        {"steps": False},
        {"limit": 2},
        {"items": items[:-1]},
    ):
        with pytest.raises(ValueError):
            run({**seg, **change})


def test_queue_geometry_and_original_order():
    assert (
        check.ORDER == "ABCDDCBA"
        and check.METHODS["C"] == (50, True)
        and check.METHODS["D"] == (50, False)
    )
    for name in check.SPLITS:
        assert check.inputs(name, 0) == check.inputs(name, 3)
        assert (
            check.inputs(name, 0)
            == list(reversed(check.inputs(name, 4)))
            == list(reversed(check.inputs(name, 7)))
        )
    for args in (
        (1, True, [1]),
        (2, 0, [1, 1]),
        (2, True, [1, 0]),
        (2, False, [1, 2, 3]),
    ):
        with pytest.raises(ValueError):
            check.plan(*args)


def test_live_decisions():
    assert [check.condition(k, True) for k in "ABCD"] == [
        (50, False, False),
        (50, False, True),
        (50, True, True),
        (50, True, False),
    ]
    assert check.masks([(63, 0, 1), (0, 0, 0), (0, 0, 2), (2, 1, 2)], 2) == [
        "8000000000000001",
        "0000000000000005",
    ]
    with pytest.raises(ValueError, match="slot"):
        check.masks([(2, 0, 1), (2, 0, 2)], 2)
