"""Template encoding, matching, endpoints, and first-position effects."""

import unittest

import addition
import operator_check as c


class TestOperator(unittest.TestCase):
    def test_locked(self):
        cells = c.questions()
        prompts = [c.ids(v) for v in cells]
        c.validate_inputs(cells, prompts)
        self.assertEqual(len(set(map(tuple, prompts))), 512)
        old = {tuple(sorted(p)) for p in addition.questions()}
        new = {tuple(sorted((x, y))) for x, y, _ in cells}
        self.assertEqual(len(new), 128)
        self.assertFalse(old & new)
        for case, encoded in zip(cells, prompts, strict=True):
            x, y, name = case
            self.assertEqual(c.expected(case), x + y)
            self.assertEqual(len(encoded), 41 if name.endswith("symbol") else 42)
            a, b = c.task.pair(x, y, name)
            self.assertEqual(
                c.prompt(case).split()[:3],
                [str(a), "+" if name.endswith("symbol") else "더하기", str(b) + "의"],
            )
        with self.assertRaises(ValueError):
            c.validate_inputs(cells[::-1], prompts)
        prompts[3][18] = 220
        with self.assertRaises(ValueError):
            c.validate_inputs(cells, prompts)
        with self.assertRaises(ValueError):
            c.task.pair(1, 2, "arbitrary")

    def test_comparison(self):
        cells = c.questions()
        items = []
        for x, y, name in cells:
            ok = x != 43 or name == "reversed"
            items.append(
                {"strict": ok, "numeric": True, "wrong": False, "unparsed": False}
            )
        table = c.summarize(cells, items)
        self.assertEqual(table["43"]["word"]["strict"], 0)
        self.assertEqual(table["43"]["reversed"]["strict"], 16)
        self.assertEqual(table["all"]["symbol"]["strict"], 112)
        self.assertEqual(
            table["all"]["reversed"]["strict_vs_word"], {"gained": 16, "lost": 0}
        )
        with self.assertRaises(ValueError):
            c.summarize(cells, items[:-1])
        with self.assertRaises(ValueError):
            c.changes([True], [])
        self.assertEqual(
            c.changes([True, True, False], [True, False, True]),
            {"lost": 1, "gained": 1},
        )

    def test_capture(self):
        serial = [{"tokens": 3}, {"tokens": 5}]
        desc = {
            "calls": ["w3_vector_tiles_up", "w3_vector_tiles_down"] * 40,
            "vocab": 1,
            "state": {"batch_delta16_v8": 120},
            "route": 40,
            "name": "gather_tile_vectors_live",
            "released": True,
            "panels": c.panel_names(),
        }
        task = {
            "variant": c.config("vectors"),
            "capture": desc,
            "results": serial,
            "schedule": c.prior.schedule(serial),
        }
        c.queue("vectors", task, serial)
        with self.assertRaises(ValueError):
            c.queue("vectors-reverse", task, serial)
        task["capture"]["panels"][0] = "z_panel_i8_paired_2048_32"
        with self.assertRaises(ValueError):
            c.queue("vectors", task, serial)


if __name__ == "__main__":
    unittest.main()
