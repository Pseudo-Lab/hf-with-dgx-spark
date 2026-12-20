"""The alternate assignment must preserve storage layout and held-out pairing."""

import copy
import unittest

import lane_order_check as c


class Policies(unittest.TestCase):
    def test_inverse(self):
        for bits in (2, 3):
            n = 1 << bits
            for tag in range(16):
                for i in range(8):
                    for j in range(n):

                        def word(t, s, i=i):
                            return sum(
                                ((s if p == i else 0) | (((t >> p) & 1) << 3))
                                << (p * 4)
                                for p in range(8)
                            )

                        reversed_word = word(15 - tag, n - j - 1)
                        padding = sum((n - 1) << (4 * p) for p in range(8) if p != i)
                        self.assertEqual(
                            (reversed_word | padding) ^ c.mask(bits), word(tag, j)
                        )
        with self.assertRaises(ValueError):
            c.mask(4)

    def test_cpu_consistency(self):
        for b in (2, 3):
            stored = c.ev.read(c.qa.OUT / f"panel{b}.json")
            base = {"matrices": stored["matrices"]}
            alt = copy.deepcopy(base)
            sample = c.qa.lane.fit.WORDS[str(b)]
            alt["sample"] = "a" * 64
            cpu = {
                "sample": {"bits": {str(b): {"first": sample, "last": alt["sample"]}}},
                "matrices": [],
            }
            for x, y in zip(base["matrices"], alt["matrices"], strict=True):
                y["canonical"] = "b" * 64
                y["stores"][f"packed{b}"]["sha256"] = "c" * 64
                cpu["matrices"].append(
                    {
                        **{k: x[k] for k in ("layer", "side", "input")},
                        "bits": {
                            str(b): {"first": x["canonical"], "last": y["canonical"]}
                        },
                    }
                )
            c.compare_weights(alt, base, cpu, b)
            alt["matrices"][-1]["canonical"] = "e" * 64
            with self.assertRaisesRegex(ValueError, "CPU and GPU"):
                c.compare_weights(alt, base, cpu, b)

    def test_identical(self):
        for b in (2, 3):
            d = c.ev.read(c.qa.OUT / f"panel{b}.json")
            a, z = [r["answers"] for r in d["passes"]]
            self.assertEqual(len(a), 450)
            paired = c.differences(a, z)
            for key in ("same_ids", "same_scores", "same_cache"):
                self.assertEqual(paired.pop(key), 450)
            self.assertFalse(any(paired.values()))

    def test_changes(self):
        r = c.ev.read(c.qa.OUT / "panel2.json")["passes"][0]["answers"][0]
        for edit in ("correct", "ids_sha256", "output_sha256"):
            b = copy.deepcopy(r)
            v = b["result"][edit]
            b["result"][edit] = not v if type(v) is bool else "e" * 64
            with self.assertRaises(ValueError):
                c.matched(r, b)
        b = copy.deepcopy(r)
        b["result"]["logits_sha256"] = "e" * 64
        self.assertTrue(c.matched(r, b)["ids_same_scores_changed"])


if __name__ == "__main__":
    unittest.main()
