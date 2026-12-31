"""Reject mismatched proposal or target evidence without importing PyTorch."""

import unittest
from copy import deepcopy

import dflux_check as check


def trial(arm):
    serial = {"blocks": {}}
    ctrl = {"traces": {}}
    row = {
        "trace": check.ev.fingerprint({}),
        "arm": arm,
        "policy": check.policy(arm),
        "blocks": [4] * 20 if arm in ("B", "C") else [],
        "captures": 8 if arm in ("C", "D") else 0,
        "draft_bytes": 900,
        "proof": {},
        "timed": {},
    }
    for name in check.CASES:
        target = {"cache": {}, "output": "b" * 64, "first_extra": None}
        events = [[1, 0] for _ in range(check.N - 2)]
        serial["blocks"][name] = {
            "target": target,
            "checks": {"A": {"events": [[1, 1, 0, 0] for _ in events]}},
        }
        row["proof"][name] = {
            "target": check.ev.fingerprint(check.stamp(target)),
            "events": events,
            "candidate": None
            if arm == "A"
            else {"shape": [len(events), 7], "ids": "1" * 64, "confidence": "a" * 64},
        }
        row["timed"][name] = {
            "first_ns": 5,
            "last_ns": 8,
            "total_ns": 10,
            "output": target["output"],
            "cache": check.ev.fingerprint({}),
            "events": check.ev.fingerprint(events),
        }
    return row, ctrl, serial


class TestEvidence(unittest.TestCase):
    def test_width(self):
        self.assertEqual(check.schedule([[5, 4], [3, 3]], "B", 10)["tail"], 0)
        for events in (
            [[4, 4]],
            [[7, 8]],
            [[7, 7], [1, 0]],
            [[3, 1]],
            [[7, True]],
            [[1, 0], [7, 6], [1, 0]],
        ):
            with self.subTest(events=events), self.assertRaises(ValueError):
                check.schedule(events, "C", 9)
        self.assertEqual(check.schedule([[4, 4]], "A", 6)["accepted"], 4)

    def test_plan(self):
        for arm in check.ARMS:
            row, ctrl, serial = trial(arm)
            check.check_run(row, ctrl, serial)
            for key, value in (
                ("captures", 1),
                ("blocks", [4] * 19),
                ("trace", "b" * 64),
            ):
                with self.assertRaises(ValueError):
                    check.check_run({**row, key: value}, ctrl, serial)
            for section, key, value in (
                (
                    "proof",
                    "candidate",
                    {"shape": [254, 6], "ids": "1" * 64, "confidence": "a" * 64},
                ),
                ("proof", "target", "c" * 64),
                ("timed", "cache", "2" * 64),
                ("timed", "events", "a" * 64),
                ("timed", "output", "0" * 64),
                ("timed", "first_ns", 10),
            ):
                bad = deepcopy(row)
                bad[section][check.CASES[1]][key] = value
                with self.subTest(arm=arm, key=key), self.assertRaises(ValueError):
                    check.check_run(bad, ctrl, serial)

    def test_order(self):
        rows = [trial(arm)[0] for arm in check.ORDER]
        rows[0]["timed"][check.CASES[0]]["total_ns"] = 30
        data = check.paired(rows)["both"]["changes"]["AC"]
        self.assertEqual(data, {"pct": 50, "halves_pct": [100, 0]})
        with self.assertRaises(ValueError):
            check.paired(rows[1:] + rows[:1])


if __name__ == "__main__":
    unittest.main()
