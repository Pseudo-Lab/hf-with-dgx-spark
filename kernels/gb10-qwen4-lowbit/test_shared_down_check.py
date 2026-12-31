"""Reject missing controls, crossed raw histories and changed projection timings."""

import unittest

import shared_down_check as c


class Shared(unittest.TestCase):
    def test_compilers(self):
        d = {
            k: {"sha256": c.oracle.ASSEMBLERS.get(k), "mismatches": [0] * 16}
            for k in c.oracle.VERSIONS
        }
        c.devices(d)
        d["13.5.79"]["mismatches"][-1] = 1
        with self.assertRaises(ValueError):
            c.devices(d)

    def test_projection_order(self):
        data = {
            "expected": "0" * 64,
            "outputs": dict.fromkeys(c.ORDER, "0" * 64),
            "trials": [
                [
                    [k, 11 if k == "triton" else 10]
                    for k in c.ORDER[:: 1 if i % 2 == 0 else -1]
                ]
                for i in range(16)
            ],
        }
        self.assertEqual(c.micro(data)["wins"], 8)
        data["trials"][5].reverse()
        with self.assertRaises(ValueError):
            c.micro(data)
        data["trials"][5].reverse()
        data["outputs"]["rust"] = "1" * 64
        with self.assertRaises(ValueError):
            c.micro(data)

    def test_layout(self):
        grid = [[16, 512, 2048, 512] for _ in range(80)]
        c.layout(grid)
        grid[-1][0] = 8
        with self.assertRaises(ValueError):
            c.layout(grid)

    def test_edge(self):
        old = {
            k: (
                c.totals(k)
                if k != "rust_delta"
                else dict.fromkeys(map(str, c.WIDTHS), 0)
            )
            for k in c.SHAPES
        }
        sources = dict.fromkeys(c.FILES, "f" * 64)
        now = {k: dict.fromkeys(r, 0) for k, r in old.items()}
        d = {
            "legacy": {"commit": c.PREVIOUS, "sources": sources, "counts": old},
            "current": {"commit": "3" * 40, "sources": sources, "counts": now},
        }
        stats = c.legacy(d, "3" * 40, False)
        self.assertEqual(stats["legacy"]["shared"]["different"], 11611)
        now["keys"]["1"] = 1
        with self.assertRaises(ValueError):
            c.legacy(d, "3" * 40, False)
        now["keys"]["1"] = 0
        old["shared"].update(now["shared"])
        with self.assertRaises(ValueError):
            c.legacy(d, "3" * 40, False)


if __name__ == "__main__":
    unittest.main()
