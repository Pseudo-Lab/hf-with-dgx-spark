"""Check fixed strata, score parsing, paired changes and queue integrity."""

import unittest

import addition as panel
import addition_check as c


class Addition(unittest.TestCase):
    def test_strata(self):
        pairs = panel.questions()
        prompts = [panel.ids(c.ANCHOR, a, b) for a, b in pairs]
        c.validate_inputs(pairs, prompts)
        self.assertEqual(len({tuple(sorted(z)) for z in pairs}), 256)
        self.assertEqual(panel.ids(c.ANCHOR, 43, 19), c.ANCHOR)
        for i, (a, b) in enumerate(pairs):
            self.assertTrue(
                10 <= a <= 99 and 10 <= b <= 99 and a != b and 19 not in (a, b)
            )
            self.assertEqual(
                (a + b >= 100, a % 10 + b % 10 >= 10), (bool(i & 2), bool(i & 1))
            )
            self.assertEqual(a < b, not i & 4)
        self.assertEqual(
            [sum(a < b for a, b in pairs[i::4]) for i in range(4)], [32] * 4
        )
        with self.assertRaises(ValueError):
            c.validate_inputs(pairs[::-1], prompts)
        prompts[3][23] += 1
        with self.assertRaises(ValueError):
            c.validate_inputs(pairs, prompts)

    def test_number(self):
        for seq in (
            "62",
            " 62\n",
            "**62**",
            "43 + 19 = **62**",
            "43 더하기 19 = **62**",
            "43+19=62",
        ):
            self.assertEqual(panel.number(43, 19, seq, True), 62)
            self.assertIsNone(panel.number(43, 19, seq, False))
        self.assertEqual(panel.number(43, 19, "19", True), 19)
        for seq in (
            "**62",
            "결과 62",
            "43 + 18 = 62",
            "19 + 43 = 62",
            "62!",
            "62 또는 19",
            "62\n62",
            "-62",
            "６２",
            "",
            "6.2",
        ):
            self.assertIsNone(panel.number(43, 19, seq, True))

    def test_paired(self):
        data = [False] * 8
        self.assertEqual(panel.paired(data, data)["p_two_sided"], 1)
        out = panel.paired(data, [True] * 6 + [False] * 2)
        self.assertEqual((out["wins"], out["losses"], out["difference_pp"]), (6, 0, 75))
        self.assertEqual(out["p_two_sided"], 2 / 64)
        self.assertEqual(panel.paired([True] * 8, data)["losses"], 8)

    def test_queue(self):
        rows = [{"tokens": 3 + i % 2} for i in range(40)]
        after = rows[::-1]
        event = {
            "results": after,
            "schedule": c.prior.schedule(after),
            "variant": c.config("vectors"),
            "capture": {
                "vocab": 1,
                "name": "gather_tile_vectors_live",
                "route": 40,
                "released": True,
                "calls": ["w3_vector_tiles_up", "w3_vector_tiles_down"] * 40,
                "state": {"batch_delta16_v8": 120},
            },
        }
        c.queue("vectors-reverse", event, rows)
        for name in ["wide-reverse", "vectors"]:
            with self.assertRaises(ValueError):
                c.queue(name, event, rows)
        for fault in [
            {"vocab": 2},
            {"released": False},
            {"route": 39},
            {"state": {"batch_delta16_l8": 120}},
        ]:
            with self.assertRaises(ValueError):
                c.queue(
                    "vectors-reverse",
                    event | {"capture": event["capture"] | fault},
                    rows,
                )


if __name__ == "__main__":
    unittest.main()
