"""Reject skipped, invented and out-of-bounds speculative outputs."""

import unittest

import cohort_check as c


class Validation(unittest.TestCase):
    def test_tracker(self):
        proof = [{"tokens": n} for n in (8, 4, 3, 2)]
        self.assertEqual(c.steps(["4321", "3000"], proof, 4), [2, 5, 13])
        for fake in (
            ["4321"],
            ["4321", "3000", "0000"],
            ["5321", "2000"],
            ["1321", "6000"],
            ["0321", "4000", "3000"],
            ["4321", "3001"],
            ["43x1", "3000"],
            ["4321", "３000"],
            ["4321", 3000],
            [],
        ):
            with self.subTest(fake=fake), self.assertRaises(ValueError):
                c.steps(fake, proof, 4)

    def test_eight_slots(self):
        proof = [{"tokens": 5}] * 8
        self.assertEqual(c.steps(["2" * 8] * 2, proof, 8), [2, 16, 32])
        with self.assertRaises(ValueError):
            c.steps(["3" * 8, "1" * 8], proof, 8)
        with self.assertRaises(ValueError):
            c.steps(["2" * 4] * 2, proof, 4)

    def test_wide(self):
        self.assertEqual(c.sequence(False), c.ORDER)
        self.assertEqual(c.sequence(True)[2:4], (("deep", "a"), ("deep", "b")))
        self.assertEqual(c.sequence(True)[4:], c.ORDER[2:])
        for width, block in ((4, 8), (8, 4)):
            proof = [{"tokens": 1 + block}] * width
            row = [str(block) * width]
            self.assertEqual(
                c.steps(row, proof, width, deep=True), [1, width, width * block]
            )
            with self.assertRaises(ValueError):
                c.steps(row, proof, width)
            with self.assertRaises(ValueError):
                c.steps(
                    [str(block + 1) * width],
                    [{"tokens": 2 + block}] * width,
                    width,
                    deep=True,
                )
            graph = {
                "windows": {"verify8": 90 * width},
                "resident": c.base.ctx.common.greedy_check.RESIDENT,
                "calls": {
                    "w3_vector_tiles_up": 40,
                    "w3_vector_tiles_down": 40,
                    "gather_tile_vectors": 40,
                },
            }
            c.capture(graph, c.base.W3, width, "deep")
            with self.assertRaises(ValueError):
                c.capture(graph, c.base.W3, width, "mtp")
            with self.assertRaises(ValueError):
                c.capture(
                    graph | {"calls": {**graph["calls"], "w3_vector_tiles_up": 39}},
                    c.base.W3,
                    width,
                    "deep",
                )

    def test_routes(self):
        graph = {
            "windows": {"verify8": 360},
            "resident": c.base.ctx.common.greedy_check.RESIDENT,
            "calls": {"gather_vectors": 40, "w3_vectors_up": 40, "w3_vectors_down": 40},
        }
        c.capture(graph, c.base.W3, 4, "mtp")
        for key, value in (("calls", {}), ("resident", 1), ("windows", {})):
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.capture(graph | {key: value}, c.base.W3, 4, "mtp")
        with self.assertRaises(ValueError):
            c.capture(graph, c.base.W3, 8, "mtp")


if __name__ == "__main__":
    unittest.main()
