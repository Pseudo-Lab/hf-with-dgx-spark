"""Exercise the fixed candidate selection, held-out split and paired timing audit."""

import unittest

import w3_gate_full_check as c


class Generation(unittest.TestCase):
    def test_selection(self):
        times = dict.fromkeys(c.trace.MODES, 5)
        times["split"] = 1
        times["twin2"] = 2
        self.assertEqual(c.choose({"all": {"ms": times}}), "twin2")
        times["twin2"] = float("nan")
        with self.assertRaises(ValueError):
            c.choose({"all": {"ms": times}})
        del times["twin2"]
        with self.assertRaises(ValueError):
            c.choose({"all": {"ms": times}})

    def test_trials(self):
        order = c.schedule("twin2")
        self.assertEqual(
            [r[1] for r in order[::3]],
            ["split", "twin2", "twin2", "split", "twin2", "split", "split", "twin2"],
        )
        self.assertEqual(set(c.CASES) - set(c.narrow.CASES), {"struct"})
        proof = {
            k: {"tokens": 10, "output": str(i), "cache": {}}
            for i, k in enumerate(c.CASES)
        }
        hist = {"history": "a", "periodic": 0, "mixer": {}, "widths": {"3": [4, 10]}}
        events = {k: hist for k in c.CASES}
        rows = []
        for i, mode, key in order:
            total = (30 if mode == "split" else 20) * 10**6
            rows.append(
                {
                    **hist,
                    "mode": mode,
                    "pair": i,
                    "case": key,
                    "total_ns": total,
                    "first_ns": 10**7,
                    "last_ns": total - 1,
                    "output": proof[key]["output"],
                    "cache": c.ev.fingerprint({}),
                }
            )
        result = c.summarize(rows, "twin2", proof, events)
        self.assertEqual(result["all"]["tokens"], 30)
        self.assertEqual(result["free"]["tokens"], 20)
        self.assertEqual(result["all"]["paired"], [1.5] * 4)
        self.assertAlmostEqual(result["all"]["decode_speed"], 2)
        self.assertEqual(result["struct"]["wins"], 4)
        with self.assertRaises(ValueError):
            c.summarize(rows[::-1], "twin2", proof, events)
        rows[7]["output"] = "changed"
        with self.assertRaises(ValueError):
            c.summarize(rows, "twin2", proof, events)


if __name__ == "__main__":
    unittest.main()
