"""Reject missing singleton outputs, changes to the paired timing order or launch policy."""

import unittest

import w3_single_check as c


def sample():
    row = {
        "jobs": 32,
        "active": 10,
        "slots": "b" * 64,
        "input": "c" * 64,
        "reference": "d" * 64,
        "triton": "d" * 64,
        "rust": "d" * 64,
    }
    times = [[m, 10 if m == "triton" else 6] for m in c.MICRO]
    return {"layers": [dict(row) for _ in range(40)], "times": times, "ptx": c.LOWBIT}


class Singleton(unittest.TestCase):
    def test_measure(self):
        value = c.measured(sample())
        self.assertEqual(value["elements"], 32 * 40 * 2048)
        self.assertEqual(value["wins"], 8)
        self.assertAlmostEqual(value["ratio"], 10 / 6)
        for key, bad in (
            ("jobs", True),
            ("jobs", 81),
            ("active", 0),
            ("active", 40),
            ("reference", "1" * 64),
            ("slots", "bad"),
            ("rust", "2" * 64),
            ("triton", "3" * 64),
        ):
            d = sample()
            d["layers"][-1][key] = bad
            with self.assertRaises(ValueError):
                c.measured(d)

    def test_timing(self):
        for key, value in ((0, "rust"), (1, True), (1, float("nan")), (1, 0)):
            d = sample()
            d["times"][0][key] = value
            with self.assertRaises(ValueError):
                c.measured(d)
        for key in ("times", "layers"):
            d = sample()
            d[key].pop()
            with self.assertRaises(ValueError):
                c.measured(d)

    def test_proof(self):
        self.assertEqual(c.expected("rust16")["w3_one_down"], 320)
        self.assertEqual(c.expected("triton16")["w3_one_down"], 0)
        calls = c.expected("rust8")
        row = {"mode": "rust8", "calls": calls, "setup_ns": 20, "waves": []}
        for count in [0, 639, 640.0, True]:
            row["calls"] = calls | {"w3_one_down": count}
            with self.assertRaisesRegex(ValueError, "Missing projection calls"):
                c.trial(row, "rust8", {}, True)


if __name__ == "__main__":
    unittest.main()
