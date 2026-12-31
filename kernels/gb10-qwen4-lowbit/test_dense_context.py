"""Exercise branch counters and chronology without the checkpoint."""

import unittest
from copy import deepcopy

import dense_context_check as c


class DenseContext(unittest.TestCase):
    def test_unscreened(self):
        cfg = c.policy("long")["settings"]
        self.assertIs(cfg["screen_head"], False)
        self.assertNotIn("screen_bits", cfg)
        self.assertFalse(cfg.get("native_head"))

    def setUp(self):
        self.keys = (0, 11)
        self.ref = {
            "proof": [{"tokens": 128, "output": "o", "eos": False, "cache": "state"}]
            * 2
        }
        history = [[1, 1, 0, 0]] * 126
        self.rounds = []
        for n, mode in enumerate(c.ORDER):
            runs = []
            for i in self.keys if n < len(c.MODES) else self.keys[::-1]:
                runs.append(
                    {
                        "index": i,
                        "width": 1,
                        "output": "o",
                        "cache": c.ev.fingerprint("state"),
                        "tokens": 128,
                        "events": history,
                        "series_blocks": 0,
                        "first_ns": 10 if mode == "current" else 5,
                        "last_ns": 14,
                        "total_ns": 20 if mode == "current" else 15,
                        "attention": c.expected(i, mode),
                    }
                )
            self.rounds.append({"mode": mode, "runs": runs})
        self.dense = {"runs": [deepcopy(self.rounds[0]["runs"])]}

    def test_rounds(self):
        results = c.compare(self.rounds, self.keys, self.ref, self.dense)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0]["gains"][-1]["first"], 2.0)
        self.assertEqual(len(results[1]["gains"][-1]["pairs"]), 2)
        self.assertFalse(c.policy("short")["settings"]["screen_head"])
        self.assertEqual(c.expected(0, "inline")["fusion"], {"fused_delta_inline": 30})
        self.assertEqual(c.expected(11, "mixed")["mixer"], {"prompt_mix32": 81})
        self.assertFalse(c.expected(0, "attention")["qsa"])
        self.assertFalse(any(c.expected(11, "current").values()))

    def test_rejections(self):
        for n, key, bad in (
            (0, "width", 4),
            (3, "attention", c.expected(0, "inline")),
            (2, "attention", c.expected(0, "attention")),
            (1, "cache", "changed"),
            (3, "output", "changed"),
            (5, "total_ns", 1),
            (6, "events", []),
            (7, "index", 0),
        ):
            changed = deepcopy(self.rounds)
            changed[n]["runs"][0][key] = bad
            with self.assertRaises(ValueError):
                c.compare(changed, self.keys, self.ref, self.dense)
        with self.assertRaises(ValueError):
            c.compare(self.rounds[:-1], self.keys, self.ref, self.dense)


if __name__ == "__main__":
    unittest.main()
