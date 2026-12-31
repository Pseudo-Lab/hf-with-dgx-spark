"""Check grouping, causal tile bounds and consistent two- vs four-row unions."""

import copy
import unittest

import check_hf_qsa_activity as a


class Activity(unittest.TestCase):
    def test_packed_groups(self):
        for byte in range(256):
            self.assertEqual(
                a.active(byte), len({j // 2 for j in range(8) if byte >> j & 1})
            )
        self.assertEqual(a.expected(128, 2), 64)
        self.assertEqual(a.expected(129, 4), 96)
        self.assertEqual(a.expected(32768, 2), 2105344)
        for v in (0, -1, True, 32769):
            with self.assertRaises(ValueError):
                a.expected(v, 2)
        for g in (0, 1, True, 2.0, 8):
            with self.assertRaises(ValueError):
                a.expected(8192, g)

    def test_corruption(self):
        data = []
        for idx in a.LAYERS:
            item = {"layer": idx, "mask": "4" * 64}
            if idx in a.KEEP:
                item["hashes"] = dict.fromkeys(("q", "k", "v", "out"), "3" * 64)
            for p in a.GROUPS:
                count = a.expected(128, p)
                item[str(p)] = {
                    "bins": [3 * count, 0, count, 0, 0],
                    "quarters": 2 * count,
                    "empty_words": 0,
                }
            data.append(item)
        t = a.summarize(data, 128)
        self.assertEqual(t["2"]["fraction"], 0.5)
        self.assertEqual(t["4"]["value8_bytes"], 10 * 32 * 2 * 8 * 2 * 256 * 2)
        for k, v in (
            ("bins", [195, 0, 61, 0, 0]),
            ("empty_words", 63),
            ("quarters", True),
            ("quarters", 127),
            ("quarters", 257),
            ("bins", [193, 0, 63, 0, 0]),
        ):
            bad = copy.deepcopy(data)
            bad[5]["2"][k] = v
            with self.subTest(k=k, v=v), self.assertRaises(ValueError):
                a.summarize(bad, 128)
        data[4], data[5] = data[5], data[4]
        with self.assertRaises(ValueError):
            a.summarize(data, 128)


if __name__ == "__main__":
    unittest.main()
