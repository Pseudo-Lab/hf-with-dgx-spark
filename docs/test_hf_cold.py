"""Check fixed prompts, loopback framing and paired cold clocks without a GPU."""

import json
import unittest
from copy import deepcopy

import check_hf_cold as c


class TestCold(unittest.TestCase):
    def test_conditions(self):
        self.assertEqual(c.sequence(3), c.sequence(4)[::-1])
        self.assertEqual(c.sequence(0), c.sequence(7)[::-1])
        self.assertEqual(
            set(c.sequence(3)), {f"{d}-{j}" for d in c.DEPTHS for j in c.TRIALS}
        )
        self.assertEqual(c.proof_order(3), c.proof_order(7)[::-1])
        self.assertEqual(c.counts("both")["attend_pairs"], 90)
        self.assertEqual(c.counts("both")["attend_bands"], 90)
        self.assertEqual(c.counts("base")["attend_grouped"], 180)
        for i in (True, 1, 2, 5, 6, 8):
            with self.assertRaises(ValueError):
                c.proof_order(i)

    def test_wire(self):
        for n in c.DEPTHS:
            ids = [248319] * n
            payload = c.Cold.payload(ids, 1)
            self.assertLessEqual(len(payload), c.Cold.max_body)
            self.assertEqual(c.Cold.prompt(json.loads(payload)), ids)
            with self.assertRaises(ValueError):
                c.Cold.payload(ids, 8)

    def test_server(self):
        k = "8192-1"
        xs = [4] * 8192
        with c.Cold([xs], 1, 1) as s:
            s.launch()
            self.assertEqual(s.take(0), [xs])
            s.answers[0].put("가")
            s.answers[0].put((8192, 1, "length"))
            sample = s.join() | {"ids": [[k, 5]]}
        expected = {k: {"text": c.public.digest("가".encode()), "id": 5}}
        self.assertGreater(c.verify_http(sample, [k], expected)[k], 0)
        for name, bad in (
            ("start", 0),
            ("chunks", []),
            ("chunks", [1, 2]),
            ("finish", "stop"),
            ("text", "wrong"),
            ("usage", {}),
        ):
            row = deepcopy(sample)
            row["clients"][0][name] = bad
            with self.subTest(name=name, bad=bad), self.assertRaises(ValueError):
                c.verify_http(row, [k], expected)
        with self.assertRaises(ValueError):
            c.verify_http(sample | {"ids": [[k, 6]]}, [k], expected)

    def test_measure(self):
        def times(rate):
            return {"device": {k: c.depth(k) * 10**9 // rate for k in c.INPUTS}}

        r = [{"clocks": {"base": times(500), "both": times(n)}} for n in (600, 400)]
        summary = c.timing(r, 8192, "device")
        self.assertEqual(summary["base"]["median_tps"], 500)
        self.assertEqual(summary["wins"], 3)
        self.assertLess(summary["ratio"], 1)
        self.assertAlmostEqual(summary["both"]["median_tps"], 500, places=5)
        with self.assertRaises(ValueError):
            c.compare({3: {"proof": "a"}, 4: {"proof": "b"}})


if __name__ == "__main__":
    unittest.main()
