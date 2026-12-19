import unittest

import humaneval_check as c


class Grading(unittest.TestCase):
    def test_pair(self):
        def row(*flags):
            return {"status": list(flags)}

        yes = row("pass", "pass")
        first = row("pass", "fail")
        second = row("fail", "pass")
        item = c.compare([yes, first, second, first], [first, yes, first, yes])
        self.assertEqual(item["plus"], {"gained": 2, "lost": 1, "delta_pp": 25})
        self.assertEqual(item["base"], {"gained": 1, "lost": 0, "delta_pp": 25})
        with self.assertRaises(ValueError):
            c.compare([yes], [])

    def test_code_fence(self):
        self.assertEqual(
            c.chat({"prompt": "    f(1)   "}), c.PROMPT + "\n```python\nf(1)\n```"
        )

    def test_bad_release(self):
        with self.assertRaises(ValueError):
            c.verify({"judge": "x"}, control=False)


if __name__ == "__main__":
    unittest.main()
