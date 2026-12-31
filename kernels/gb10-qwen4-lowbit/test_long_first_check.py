"""Malformed launch grids, schedules and mixed-position controls."""

import unittest
from copy import deepcopy

import long_first_check as study


def micro(order, n):
    h = "7" * 64
    return {
        "positions": study.positions(n),
        "inputs": h,
        "cos": h,
        "sin": h,
        "proof": [{k: [h, h] for k in study.group.FIELDS} for _ in range(10)],
        "trials": [
            [[tag, 42 if tag == order[0] else 21] for tag in order[:: (-1) ** i]]
            for i in range(16)
        ],
    }


class Schedule(unittest.TestCase):
    def test_manifest(self):
        from retrieval_check import source

        self.assertEqual({source(n).name for n in study.SOURCES}, study.SOURCES)
        self.assertEqual(
            source("group_qsa.py"),
            study.ev.HERE / "torch-ext" / "gb10_qwen4_lowbit" / "group_qsa.py",
        )
        self.assertTrue(all(source(n).is_file() for n in study.SOURCES))

    def test_positions(self):
        self.assertEqual(len(study.LENGTHS), 7)
        edges = [study.positions(n) for n in range(3)]
        self.assertEqual(len({tuple(t) for t in edges}), 3)
        for p in edges:
            self.assertEqual(len(p), 32)
            self.assertEqual(sorted(p), edges[0])
            self.assertEqual((min(p), max(p)), (0, 2047))
        for n in study.group.LENGTHS:
            self.assertEqual(study.positions(n), study.group.positions(n))
        with self.assertRaises(ValueError):
            study.positions(3)

    def test_layout(self):
        q = {
            "append": [[i, 32] for i in study.group.LAYERS],
            "kv": [[i, 16] for i in study.group.LAYERS for _ in range(2)],
            "capacity": 2048,
            "requests": 32,
        }
        for tag in study.ORDER:
            d = {
                "qsa": q,
                "rust_panels": [True] * 10,
                "rust_grid": [study.GRID[tag][:] for _ in range(10)],
            }
            study.layout(d, tag)
            for bad in (0, 1, 2, 3, 4, 5, 6):
                item = deepcopy(d)
                item["rust_grid"][3][bad] = -1
                with self.assertRaises(ValueError):
                    study.layout(item, tag)

    def test_control(self):
        data = {"original": micro(study.ORDER, 1), "control": micro(study.CONTROL, 1)}
        self.assertEqual(study.micro(data, 1)["original"]["wins"], 8)
        for k in ("proof", "positions", "sin", "inputs", "cos", "trials"):
            item = deepcopy(data)
            item["control"][k] = []
            with self.assertRaises(ValueError):
                study.micro(item, 1)


if __name__ == "__main__":
    unittest.main()
