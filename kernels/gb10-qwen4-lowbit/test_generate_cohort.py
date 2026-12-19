"""Check fixed cohorts and prompt bounds without loading CUDA or weights."""

import unittest
from io import StringIO
from types import SimpleNamespace

import generate_cohort as g


class Cohorts(unittest.TestCase):
    def test_read(self):
        a = SimpleNamespace(
            prompts=[],
            capacity=2048,
            depth=None,
            max_new_tokens=128,
            staged_prefill=False,
            w3_cache=None,
            bf16_tiles=False,
            window_limit=0,
        )
        self.assertEqual(
            g.inputs(a, StringIO('["가","나","다","라"]')), (list("가나다라"), 3, 1918)
        )
        for bad in (
            '""',
            "[0,1,2,3]",
            '["","","",""]',
            "[true]",
            "{}",
            "[[1],2,3,4]",
            "not json",
        ):
            with self.assertRaises(ValueError):
                g.inputs(a, StringIO(bad))
        a.prompts = list("abcdefgh")
        a.window_limit = 12
        with self.assertRaisesRegex(ValueError, "--window-limit"):
            g.inputs(a, None)
        a.depth = 3
        self.assertEqual(g.inputs(a, None)[1], 3)
        a.depth = None
        a.window_limit = 0
        self.assertEqual(g.inputs(a, None), (a.prompts, 1, 1920))
        a.staged_prefill = True
        with self.assertRaisesRegex(ValueError, "--w3-cache"):
            g.inputs(a, None)
        a.w3_cache = "w3.safetensors"
        self.assertEqual(g.inputs(a, None), (a.prompts, 1, 1920))

        a.bf16_tiles = True
        a.depth = 3
        with self.assertRaisesRegex(ValueError, "--bf16-tiles"):
            g.inputs(a, None)
        a.w3_cache = None
        a.staged_prefill = False
        self.assertEqual(g.inputs(a, None)[1], 3)
        a.prompts = list("abcd")
        with self.assertRaisesRegex(ValueError, "--bf16-tiles"):
            g.inputs(a, None)
        a.depth = 7
        self.assertEqual(g.inputs(a, None)[1], 7)

    def test_limits(self):
        xs = ["ok"] * 4
        self.assertEqual(g.options(xs, 2048, 128, 7), (7, 1914))
        self.assertEqual(g.options(xs * 2, 2048, 128, 3), (3, 1918))
        self.assertEqual(g.options(xs, 2048, 1, None), (3, 2048))
        self.assertEqual(g.options(xs, 4096, 128, 2), (2, 3967))
        self.assertEqual(g.options(xs, 2048, 2045, 3), (3, 1))
        for n, cap, length, depth in [
            (4, 2048, 2046, 3),
            (4, 2048, 1, 4),
            (8, 2048, 1, 2),
            (3, 2048, 10, 1),
            (5, 4096, 1, 1),
            (0, 4096, 10, None),
            (4, 2048, 0, 2),
            (4, 8192, 1, 1),
            (4, 2048, True, 1),
            (4, 2048, 1, True),
        ]:
            with self.assertRaises(ValueError):
                g.options(["x"] * n, cap, length, depth)


if __name__ == "__main__":
    unittest.main()
