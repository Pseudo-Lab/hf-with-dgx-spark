"""Reject missing 32-slot Rust calls and mixed panel modes."""

import unittest
from copy import deepcopy

import rust_qsa_check as c


class Grid(unittest.TestCase):
    def test_grid(self):
        for rust in (False, True):
            row = {
                "qsa": {
                    "append": [[i, 32] for i in range(3, 40, 4)],
                    "kv": [[3 + 4 * (j // 2), 16] for j in range(20)],
                    "capacity": 2048,
                    "requests": 32,
                },
                "rust_grid": deepcopy(c.GRID * 10 if rust else []),
                "rust_panels": [rust] * 10,
            }
            c.layout(row, rust)
            with self.assertRaises(ValueError):
                c.layout(row, not rust)
            row["rust_panels"][7] = not row["rust_panels"][7]
            with self.assertRaises(ValueError):
                c.layout(row, rust)
            row["rust_panels"][7] = not row["rust_panels"][7]
            if rust:
                row["rust_grid"][-1][3] = 1
                with self.assertRaises(ValueError):
                    c.layout(row, rust)
                row["rust_grid"] = c.GRID * 9
                with self.assertRaises(ValueError):
                    c.layout(row, rust)


if __name__ == "__main__":
    unittest.main()
