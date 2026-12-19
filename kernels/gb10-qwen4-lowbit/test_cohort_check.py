"""Reject skipped, invented and out-of-bounds speculative outputs."""

import unittest

import cohort_check as c


class Validation(unittest.TestCase):
    def test_vector_tiles(self):
        calls = {"capture_vzip_tiled_up": 40, "capture_vzip_tiled_down": 40}
        c.vector_calls(calls, "tiles32")
        for g in (
            calls | {"capture_vzip_up": 1},
            calls | {"capture_vzip_tiled_down": 39},
            {},
        ):
            with self.assertRaisesRegex(ValueError, "graph"):
                c.vector_calls(g, "tiles32")
        self.assertEqual(c.setup(c.base.DENSE, 4, False, False, True)["deep"], 7)
        self.assertEqual(c.setup(c.base.DENSE, 8, False, False, True)["deep"], 3)
        for args in (
            (c.base.W3, 4, False, False),
            (c.base.DENSE, 8, True, False),
            (c.base.DENSE, 8, False, True),
        ):
            with self.assertRaises(ValueError):
                c.setup(*args, True)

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

    def test_early_commits(self):
        gold = [{"tokens": 128}] * 8

        def run(rows, k=4, mode="every10"):
            return c.schedule({"prefix_steps": k, "commits": rows}, gold, mode)

        rows = (
            ["44440000"] * 4
            + ["44444444"] * 27
            + ["33334444"]
            + ["00004444"] * 3
            + ["00003333"]
        )
        self.assertEqual(run(rows), [[4] * 31 + [3]] * 8)
        self.assertEqual(run(["44444444"] * 31 + ["33333333"], 0, "normal"), run(rows))
        for bad in (
            rows[1:],
            rows[:-1],
            ["44440001"] + rows[1:],
            ["44450000"] + rows[1:],
            rows + ["00000000"],
            ["44400000"] + rows[1:],
            rows[:-1] + ["000033３3"],
        ):
            with self.assertRaises(ValueError):
                run(bad)
        for k in (False, 4.0, 3, 8):
            with self.assertRaises(ValueError):
                run(rows, k)
        for wrong in ((c.base.DENSE, 4, False, True), (c.base.W3, 8, True, True)):
            with self.assertRaises(ValueError):
                c.setup(*wrong)
        with self.assertRaises(ValueError):
            c.experiment(True, True)

    def test_early_ties(self):
        rows = [{"elapsed": 10_000_000, "chunks": [10, 10, 2_000_010]}] * 4 + [
            {"elapsed": 12_000_000, "chunks": [9_000_010, 9_000_010]}
        ] * 4
        r = c.pauses(rows)
        self.assertEqual(
            (
                r["second_gap_ms"],
                r["max_gap_ms"],
                r["first_finish_ms"],
                r["rest_finish_ms"],
            ),
            (0, 2, 10, 12),
        )
        self.assertEqual(r["rest_ms"] - r["first_ms"], 9)

    def test_pending(self):
        for w, d in ((4, 8), (8, 4)):
            g = {
                "resident": c.base.ctx.common.greedy_check.RESIDENT,
                "calls": {},
                "windows": {f"defer{d}": 90 * w},
            }
            c.capture(g, c.base.DENSE, w, "deep", pending=True)
            with self.assertRaises(ValueError):
                c.capture(g, c.base.DENSE, w, "deep")
            with self.assertRaises(ValueError):
                c.capture(g, c.base.DENSE, w, "mtp", pending=True)
            p = c.setup(c.base.W3, w, False, False, buffered=True)
            self.assertFalse(p["bf16_tiles"])
            self.assertGreaterEqual(p["limit"], d)
        with self.assertRaises(ValueError):
            c.experiment(False, True, False, True)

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
