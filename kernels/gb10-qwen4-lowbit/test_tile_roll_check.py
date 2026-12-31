"""Policy selection and launch dimensions for the 32-slot crossover."""

import unittest

import tile_roll_check as roll


class TestPolicy(unittest.TestCase):
    def test_selection(self):
        values = [
            {side: dict.fromkeys(roll.profile.VARIANTS, 100) for side in roll.SIDES}
            for _ in range(2)
        ]
        self.assertEqual(roll.select(values), roll.profile.DEFAULT)
        values[0]["up"].update(r2=50, f4=90)
        values[1]["up"].update(r2=101, f4=95)
        values[0]["down"].update(p16=70, r8=84)
        values[1]["down"].update(p16=87, r8=87)
        selected = roll.select(values)
        self.assertEqual(selected, {"up": "f4", "down": "p16"})
        grid = roll.launches(selected)
        self.assertEqual(len(grid), 80)
        self.assertEqual(
            grid[-2:],
            [
                ["w3_roll_fp32_tiles_up", 16, 256, 128],
                ["w3_planar_tiles_down", 8, 256, 512],
            ],
        )
        self.assertEqual(roll.layout(roll.profile.DEFAULT), roll.wide.launches())
        with self.assertRaises(ValueError):
            roll.select(values[:1])
        for k in ("c", "c1", "f0", "z4", "p32"):
            with self.assertRaises(ValueError):
                roll.config(k)

    def test_indexed_time(self):
        events = [
            {"first_ns": i * 1_000_000, "last_ns": (i + 10) * 1_000_000, "tokens": 3}
            for i in (2, 13)
            for _ in range(32)
        ]
        trials = [{"waves": [{"events": events}]}]
        self.assertEqual(
            roll.ready(trials), {"median_ready_ms": 1.5, "median_interval_ms": 5}
        )
        events[-1]["first_ns"] = 12_000_000
        with self.assertRaises(ValueError):
            roll.ready(trials)


if __name__ == "__main__":
    unittest.main()
