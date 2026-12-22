"""Mutation checks for the integer lookup oracle and public round-trip evidence."""

import unittest

import signed_cache_check as c


class RoundTrip(unittest.TestCase):
    def test_table(self):
        for profile in c.ARM:
            parity = profile == "sign31"
            rows = [
                [0x0041] * (8 if parity else 4),
                [0x8041] * (8 if parity else 4),
            ] * 64
            self.assertEqual(len(c.book_hash(profile, rows)), 64)
            for i in (1, 67, 127):
                with self.assertRaises(ValueError):
                    c.book_hash(profile, rows[:i] + [rows[i - 1]] + rows[i + 1 :])
            if not parity:
                alias = [r.copy() for r in rows]
                alias[84][0] ^= 1
                alias[85][0] ^= 1
                with self.assertRaises(ValueError):
                    c.book_hash(profile, alias)

    def test_sample(self):
        self.assertEqual(len(c.SELECT), 50)
        for i in range(10):
            self.assertEqual(len([j for j in c.SELECT if j // 100 == i]), 5)
        ref = [
            {
                "input": i,
                "output": i + 3,
                "tokens": 1,
                "eos": True,
                "logits": "0" * 64,
                "cache": {},
            }
            for i in range(1000)
        ]
        d = {
            "rows": [c.trace(ref[i]) for i in c.SELECT],
            "proof": [c.ev.fingerprint(ref[i]) for i in c.SELECT],
        }
        self.assertEqual(c.check_rows(d, {"proof": ref}), 50)
        for k, bad in (("output", 1), ("logits", "f" * 64), ("cache", {"layer": 9})):
            changed = list(ref)
            changed[200] = ref[200] | {k: bad}
            with self.assertRaises(ValueError):
                c.check_rows(d, {"proof": changed})
        d["rows"][-1][1] += 1
        with self.assertRaises(ValueError):
            c.check_rows(d, {"proof": ref})


if __name__ == "__main__":
    unittest.main()
