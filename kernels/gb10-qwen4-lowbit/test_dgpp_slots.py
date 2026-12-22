"""Reject reordered requests, missing commits and changed outputs."""

import unittest
from copy import deepcopy
from unittest.mock import patch

import dgpp_slots_check as q


def packet():
    return ["4" * 8] * 63 + ["3" * 8]


def row(j):
    return {
        "slots": q.order(j),
        "commits": packet(),
        "proofs": [{"output": k, "logits": "valid"} for k in q.order(j)],
    }


class Isolation(unittest.TestCase):
    def test_assignments(self):
        self.assertEqual(q.order(1), q.order(0)[::-1])
        self.assertEqual(len(set(q.order(0))), 8)
        self.assertEqual(q.order(0)[0], q.TARGET)
        for i in (-1, 2, True):
            with self.assertRaisesRegex(ValueError, "assignment"):
                q.order(i)

    def test_commit(self):
        self.assertEqual(q.schedule(packet()), [[4] * 63 + [3]] * 8)
        h = q.schedule(["4" * 8] * 63 + ["23333333", "10000000"])
        self.assertEqual(h[0][-2:], [2, 1])
        for p in (
            packet()[:-1],
            packet() + ["00000000"],
            ["4111"],
            ["0" * 8] + packet(),
            ["1" * 7 + "5"],
            ["1" * 7 + "４"],
        ):
            with self.assertRaises(ValueError):
                q.schedule(p)

    def test_control(self):
        serial = {k: {"output": k, "logits": "valid"} for k in q.REQUESTS}
        for i in (0, 1):
            a = row(i)
            with patch.object(q, "proof"):
                q.check_slot(a, i, serial)
                a["proofs"][4]["logits"] = "wrong"
                with self.assertRaisesRegex(ValueError, "serial"):
                    q.check_slot(a, i, serial)
            with self.assertRaisesRegex(ValueError, "slot order"):
                q.check_slot(a, 1 - i, serial)

    def test_timed(self):
        serial = {k: {"output": k} for k in q.REQUESTS}
        replays = [row(i) for i in (0, 1)]
        timers = [
            {
                "ns": n * 10**9,
                "slots": q.order(i),
                "outputs": q.order(i),
                "commits": packet(),
            }
            for n, i in enumerate(q.ORDER, 1)
        ]
        self.assertAlmostEqual(q.timing(timers, serial, replays)["tokens_per_s"], 819.2)
        for k, bad in (
            ("ns", 0),
            ("ns", True),
            ("outputs", q.order(0)),
            ("commits", []),
            ("slots", q.order(0)),
        ):
            r = deepcopy(timers)
            r[1][k] = bad
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, "replay"):
                q.timing(r, serial, replays)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            q.timing(timers[1:], serial, replays)


if __name__ == "__main__":
    unittest.main()
