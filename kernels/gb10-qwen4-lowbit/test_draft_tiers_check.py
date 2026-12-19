"""Reject false positives in the offline two-tier experiment."""

import unittest
from copy import deepcopy

import draft_tiers_check as d


def bank():
    data = {}
    times = []
    control = d.ev.read(d.ev.OUT / "reference.json")["traces"]["short"]
    for i, name in enumerate(d.peer.NAMES):
        n = d.peer.INPUT_LENGTHS[i]
        cache = deepcopy(control["cache"])
        for key in ("keys", "values"):
            cache[key]["elements"] = 10 * 512 * (n + 255)
        cache["groups"]["elements"] = 10 * 128 * ((n + 255 + 3) // 4)
        trigger = 0 if i else 4
        target = {
            "shape": [256, d.ev.V],
            "tokens": 256,
            "first_extra": trigger,
            "first_unmasked_eos": None,
            "cache": cache,
            **dict.fromkeys(("output", "text", "logits", "scores"), "a" * 64),
        }
        runs = {}
        for arm in d.ARMS:
            runs[arm] = {
                "verified": d.ev.fingerprint(target),
                "events": [[1, 1, 0, 0] for _ in range(254)] if arm != "serial" else [],
                "expanded_at": trigger if arm == "B" else None,
            }
        data[name] = {
            "length": n,
            "input": d.IDS[i],
            "extra": d.PROMPT_HITS[i],
            "target": target,
            "checks": runs,
        }
    for tag in d.peer.PATTERN:
        rows = []
        for name in d.PLAN:
            v = data[name]
            ns = 100 if tag == "A" else 80
            rows.append(
                {
                    "name": name,
                    "output": v["target"]["output"],
                    "cache": d.ev.fingerprint(v["target"]["cache"]),
                    "schedule": d.ev.fingerprint(v["checks"][tag]),
                    "first_ns": 10,
                    "last_ns": ns - 1,
                    "total_ns": ns,
                }
            )
        times.append({"arm": tag, "warmup": 32, "rows": rows})
    return data, times


class TestSwitch(unittest.TestCase):
    def test_committed(self):
        events = [[7, 5, 3, 0], [2, 2, 0, 0]]
        self.assertEqual(
            [d.transition(i, events) for i in [None, 0, 1, 2, 4, 5, 6, 7]],
            [None, 0, 1, 5, 5, 5, 6, None],
        )
        with self.assertRaises(ValueError):
            d.transition(True, events)

    def test_timings(self):
        proof, times = bank()
        d.plans(proof)
        rates = d.timings(times, proof)
        for name in d.peer.NAMES:
            self.assertAlmostEqual(rates[name]["median_gain_pct"], 25)
        for k in (
            "name",
            "output",
            "cache",
            "schedule",
            "first_ns",
            "last_ns",
            "total_ns",
        ):
            bad = deepcopy(times)
            bad[2]["rows"][2][k] = 0
            with self.assertRaises(ValueError):
                d.timings(bad, proof)
        with self.assertRaises(ValueError):
            d.timings(times[:-1], proof)
        times[1]["arm"] = "A"
        with self.assertRaises(ValueError):
            d.timings(times, proof)

    def test_wrong_transition(self):
        proof, _ = bank()
        for k, x in (("expanded_at", 3), ("events", []), ("verified", "b" * 64)):
            bad = deepcopy(proof)
            bad["code"]["checks"]["B"][k] = x
            with self.assertRaises(ValueError):
                d.plans(bad)
        proof["diary"]["checks"]["A"]["events"][0] = [2, 2, 0, 0]
        with self.assertRaises(ValueError):
            d.plans(proof)


if __name__ == "__main__":
    unittest.main()
