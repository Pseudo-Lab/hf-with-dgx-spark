"""Controls for BF16 underflow, warp counts and projection order."""

import copy
import unittest

import gate_round_check as c


class GateRound(unittest.TestCase):
    def test_two_roundings(self):
        self.assertEqual(
            [c.rounded(x, 2) for x in (-5, -3, -1, 1, 3, 5)], [-2, -2, 0, 0, 2, 2]
        )
        self.assertEqual([r[0] for r in c.values(True)], [1, -32767, 1, -32767])
        self.assertEqual([r[0] for r in c.values(False)], [0, -32768, 1, -32767])
        self.assertEqual(
            c.edge_errors(1152), [384, 768, 768, 1536, 1536, 2304, 2304, 3072, 3072]
        )
        self.assertEqual(
            c.edge_errors(1664), [555, 1110, 1110, 2220, 2220, 3330, 3330, 4440, 4440]
        )

    def test_lost_positive_control(self):
        old = [[384] + [0] * 8, [555] + [0] * 8]
        new = [[0] * 9, [0] * 9]
        data = {
            v: {
                "previous": old
                if v in ("driver", "13.0.88")
                else [c.edge_errors(n) for n in c.SIZES],
                "fma": new,
            }
            for v in c.VERSIONS
        }
        self.assertEqual(c.edge_audit(data)["driver"]["previous"], 939)
        for k in c.ORDER:
            changed = copy.deepcopy(data)
            changed["13.1.80"][k][0][3] += 1
            with self.assertRaises(ValueError):
                c.edge_audit(changed)

    def test_identical_two_fma_kernels(self):
        grid = {v: {tag: [[0] * 9, [0] * 9] for tag in c.ORDER} for v in c.VERSIONS}
        c.edge_audit(grid, exchange=True)
        with self.assertRaises(ValueError):
            c.edge_audit(grid)
        grid["driver"]["previous"][0][0] = 384
        with self.assertRaises(ValueError):
            c.edge_audit(grid, exchange=True)

    def test_projection_mix(self):
        grid = [[16, 160, 256]] * 80 + [[8, 144, 256]] * 40
        c.launches("fma", grid)
        alt = [[16, 320, 128]] * 80 + grid[-40:]
        c.launches("fma", alt, tuned=True)
        with self.assertRaises(ValueError):
            c.launches("fma", grid, tuned=True)
        with self.assertRaises(ValueError):
            c.launches("fma", alt)
        with self.assertRaises(ValueError):
            c.launches("previous", grid)
        with self.assertRaises(ValueError):
            c.launches("fma", grid[:-1])

    def test_timed_order(self):
        times = [
            [["previous", 2000], ["fma", 1000]],
            [["fma", 1000], ["previous", 2000]],
        ] * 8
        data = {n: times for n in ("1", "8", "16")}
        with self.assertRaises(ValueError):
            c.micro(data, exchange=True)
        c.micro({**data, "4": times}, exchange=True)
        summary = c.micro(data)
        self.assertEqual(summary["16"]["wins"], 8)
        self.assertEqual(summary["1"]["us"], [2.0, 1.0])
        self.assertEqual(summary["8"]["speedup"], 2.0)
        with self.assertRaises(ValueError):
            c.micro(dict(data, **{"8": times[:-1]}))
        with self.assertRaises(ValueError):
            c.micro(dict(data, **{"8": times[::-1]}))


if __name__ == "__main__":
    unittest.main()
