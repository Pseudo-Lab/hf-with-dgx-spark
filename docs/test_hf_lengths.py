"""CPU-only checks for matched latency, proof, and dispatch comparisons."""

import copy
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_hf_lengths as d

HEX = "a" * 64


def history(n):
    return {
        "history": [[1, 1, 0, 0] for _ in range(n - 2)],
        "cycles": [],
        "paired": [],
        "groups": [],
    }


def sample():
    ref = {"verified": HEX, "proof": []}
    data = {"control": HEX, "proofs": [], "runs": []}
    for k, n in d.CASES:
        result = {
            "prefix": k,
            "tokens": n,
            "output": HEX,
            "input": d.INPUTS[k],
            "logits": HEX,
            "scores": HEX,
            "shape": [n, d.ev.V],
            "first_unmasked_eos": None,
            "cache": {"stub": k + n},
        }
        ref["proof"].append(result)
        for arm in d.ARMS:
            data["proofs"].append(
                {
                    "arm": arm,
                    "result": copy.deepcopy(result),
                    "schedule": None if arm == "serial" else history(n),
                }
            )
    for i, k, n, arm in d.work():
        scale = 1 if arm == "auto" else 2
        data["runs"].append(
            {
                "prefix": k,
                "tokens": n,
                "run": i,
                "arm": arm,
                "cache": d.ev.fingerprint({"stub": k + n}),
                "output": HEX,
                "schedule": d.ev.fingerprint(None if arm == "serial" else history(n)),
                "first_ns": 7,
                "last_ns": 7 + (n - 1) * scale,
                "total_ns": 12 + n * scale,
            }
        )
    return data, ref


class Lengths(unittest.TestCase):
    def test_projection(self):
        full = d.projections()
        self.assertEqual([r["prefix"] for r in full], [48, 512, 2048, 48, 2048])
        long = full[2]
        self.assertAlmostEqual(long["warm32"], 0.8848654352282024)
        self.assertAlmostEqual(long["cold256"], 1.1453971422945999)
        self.assertAlmostEqual(long["break_even"], 59.818328650507404)
        self.assertLess(long["warm255"], long["warm256"])
        self.assertGreater(long["decode"], long["warm256"])

    def test_paired(self):
        data, ref = sample()
        self.assertEqual(len(data["runs"]), 108)
        report = d.recap(data, ref)
        for p in report:
            n = p["tokens"]
            self.assertEqual(p["auto_over_serial"]["decode"]["pairs"], [2.0] * 6)
            self.assertAlmostEqual(
                p["auto_over_serial"]["total"]["ratio"], (2 * n + 12) / (n + 12)
            )
            self.assertEqual(p["rates"]["auto"]["decode"], 1e9)

    def test_pair_mismatch(self):
        for key, wrong in (
            ("run", 5),
            ("schedule", HEX),
            ("cache", HEX),
            ("output", "f" * 64),
            ("first_ns", 0),
            ("total_ns", 5),
        ):
            data, ref = sample()
            data["runs"][0][key] = wrong
            with self.assertRaises(ValueError):
                d.recap(data, ref)
        data, ref = sample()
        data["proofs"][-1]["result"]["scores"] = "c" * 64
        with self.assertRaises(ValueError):
            d.recap(data, ref)

    def test_schedule(self):
        h = history(32)
        h["history"][0] = [4, 4, 0, 3]
        self.assertEqual(d.schedule(h, 32, "auto")["mtp_calls"], 30)
        with self.assertRaises(ValueError):
            d.schedule(h, 32, "mtp2")
        h["history"][0] = [3, 1, 0, 0]
        with self.assertRaises(ValueError):
            d.schedule(h, 32, "mtp2")
        h["history"][0] = [1, 1, 1, 0]
        h["history"][1] = [1, 1, 1, 0]
        with self.assertRaises(ValueError):
            d.schedule(h, 32, "auto")

    def test_restore(self):
        class Predictor:
            depth = 7

            def propose(self, take, room, continuation):
                return (take, room, continuation, getattr(self, "thresholds", None))

        p = Predictor()
        runner = SimpleNamespace(head=None, predictor=p)
        with d.choose(runner, "serial"):
            self.assertIsNone(runner.predictor)
        self.assertIs(p, runner.predictor)
        with self.assertRaises(RuntimeError), d.choose(runner, "mtp2"):
            self.assertEqual(p.propose(1, 100, (3, 4)), (1, 3, (), (0.65, 0.65)))
            self.assertEqual(p.propose(1, 2, (3, 4))[1], 2)
            raise RuntimeError
        self.assertEqual(vars(p), {})
        with d.choose(runner, "auto"):
            self.assertEqual(p.propose(1, 9, (2, 3)), (1, 9, (2, 3), None))


if __name__ == "__main__":
    unittest.main()
