"""Check failures independently of hardware and recomputed file stamps."""

import copy
import json
import unittest

import audit


class Snapshot(unittest.TestCase):
    def test_invariants(self):
        cpu = json.loads((audit.HERE / "cpu.json").read_bytes())
        audit.audit(cpu, "cpu")
        for change in (
            lambda d: d["traces"].pop(),
            lambda d: d["traces"][0]["events"].append("copy"),
            lambda d: d["traces"][6].update(result="verified"),
            lambda d: d["traces"][7]["storage"].append(8),
            lambda d: d["traces"][8]["released"].__setitem__(0, False),
            lambda d: d["cost"].pop(),
            lambda d: d["cost"][-1].update(bytes=4),
            lambda d: d["cost"][1]["elapsed_ns"].pop(),
            lambda d: d["cost"][3]["stride"].__setitem__(-1, 1),
            lambda d: d["cost"][4].update(separate=False),
            lambda d: d["cost"][0].update(allocation=512),
            lambda d: d["cost"][0]["elapsed_ns"].__setitem__(0, 0),
        ):
            d = copy.deepcopy(cpu)
            change(d)
            del d["verified"]
            d["verified"] = audit.digest(d)
            with self.assertRaises(ValueError):
                audit.audit(d, "cpu")

    def test_memory_and_times(self):
        row = {
            "spec": list(audit.SIZES[0]),
            "stride": [2, 1],
            "bytes": 8,
            "allocation": 512,
            "held_after": 0,
            "equal": True,
            "separate": True,
            "elapsed_ns": [1000 * x for x in range(1, 22)],
        }
        r = audit.cost(row, audit.SIZES[0], "cuda")
        self.assertEqual((r["p50_us"], r["p95_us"]), (11, 20))
        for bad in ({"allocation": 0}, {"held_after": 512}):
            with self.assertRaises(ValueError):
                audit.cost(row | bad, audit.SIZES[0], "cuda")

    def test_graph(self):
        row = {
            "case": "correct",
            "source": "snapshot",
            "graph": True,
            "events": [
                "benchmark",
                "sync",
                "copy",
                "sync",
                "reference",
                "sync",
                "compare",
                "capture",
                "capture",
                "host",
                "host",
                "device",
                "device",
            ],
            "released": [True] * 6,
            "result": "verified",
            "storage": [8],
        }

        def probe():
            audit.trace(row, "cuda", "snapshot", "correct", True)

        probe()
        row["events"][7] = "host"
        with self.assertRaises(ValueError):
            probe()


if __name__ == "__main__":
    unittest.main()
