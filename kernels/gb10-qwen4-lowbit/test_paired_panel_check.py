"""Negative controls for paired projections, shapes, and launch counts."""

from copy import deepcopy
from unittest import TestCase, main

import paired_panel_check as extra
import tile_roll_check as roll


class TestSignedPanel(TestCase):
    def test_grid(self):
        selected = {"up": "p8", "down": "p8"}
        self.assertEqual(
            roll.policies(selected, True),
            {roll.ab.BASE: selected, roll.ab.TUNED: selected},
        )
        for tag in (roll.ab.BASE, roll.ab.TUNED):
            paired = tag == roll.ab.TUNED
            row = {
                "setup_ns": 1,
                "attention_grid": extra.launches(paired),
                "calls": extra.names(roll.layout(selected), paired),
                "expert_grid": roll.launches(selected),
            }
            self.assertEqual(len(row["attention_grid"]), 80)
            self.assertEqual(
                [v[1] for v in row["attention_grid"][:8]],
                [384, 256, 384, 256, 384, 256, 256, 256]
                if paired
                else [1536, 512, 1536, 512, 1536, 512, 1024, 512],
            )
            self.assertEqual(sum(k.startswith("z_") for k in row["calls"]), 30)
            roll.arms(row, selected, tag, True)
            for field in ("attention_grid", "calls", "expert_grid"):
                wrong = deepcopy(row)
                wrong[field].pop()
                with self.assertRaises(ValueError):
                    roll.arms(wrong, selected, tag, True)
            with self.assertRaises(ValueError):
                roll.arms(
                    row, selected, roll.ab.BASE if paired else roll.ab.TUNED, True
                )

    def test_projection(self):
        for key in extra.COUNTS:
            row = {
                "elements": extra.COUNTS[key] * extra.ROWS[key] * 32,
                "count": extra.COUNTS[key],
                "expected": "0" * 64,
                "linear": "0" * 64,
                "checks": dict.fromkeys("AB", "0" * 64),
                "order": extra.ORDER,
                "ns": [20 if tag == "A" else 10 for tag in extra.ORDER],
            }
            self.assertEqual(extra.compare(row, key)["speedup"], 2)
            for field, value in (
                ("count", 0),
                ("order", extra.ORDER[::-1] + "B"),
                ("elements", 32),
                ("linear", "1" * 64),
                ("checks", {"A": "0" * 64, "B": "1" * 64}),
                ("ns", [True] * len(extra.ORDER)),
            ):
                with self.assertRaises(ValueError):
                    extra.compare(row | {field: value}, key)


if __name__ == "__main__":
    main()
