"""Reject modified, duplicate and truncated device entry points."""

import unittest

import sign_code_check as s


class Check(unittest.TestCase):
    def test_section(self):
        row = "  [1] .text.token PROGBITS 0000 0001 0002 00 AX"
        self.assertEqual(s.read_code(b"abcd", row), {"token": s.digest(b"bc")})
        self.assertRaises(ValueError, s.read_code, b"ab", row)
        self.assertRaises(ValueError, s.read_code, b"abcd", row + row)

    def test_difference(self):
        old = {"sign128_31_stream_up": s.TOKENS["sign128_31_token_up"]}
        current = {**old, **s.TOKENS}
        self.assertTrue(s.compare(old, current)["stream_alias"])
        self.assertRaises(ValueError, s.verify, s.compare(old, current))
        self.assertRaises(ValueError, s.compare, old, {**current, "extra": "x"})
        self.assertRaises(
            ValueError, s.compare, old, {**current, "sign128_31_stream_up": "x"}
        )
        del current["sign128_23_token_up"]
        self.assertRaises(ValueError, s.compare, old, current)


if __name__ == "__main__":
    unittest.main()
