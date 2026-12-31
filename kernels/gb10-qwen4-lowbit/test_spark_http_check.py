"""Reject stream corruption, altered admission and data-dependent retuning."""

import unittest
from copy import deepcopy

import spark_http_check as audit


def session():
    clients = []
    for i in range(64):
        clients.append(
            {
                "start": 1 + (i // 32) * 12000,
                "elapsed": 10240,
                "output": "b" * 64,
                "input": "c" * 64,
                "decoded": "d" * 64,
                "text": "d" * 64,
                "finish": "length",
                "usage": {
                    "prompt_tokens": 15,
                    "completion_tokens": 512,
                    "total_tokens": 527,
                },
                "chunks": [1, 200, 9000],
            }
        )
    return (
        {"clients": clients, "wall": 24000},
        [{"ids": "c" * 64, "length": 15}] * 64,
        [{"output": "b" * 64}] * 64,
    )


class TestHTTP(unittest.TestCase):
    def test_select(self):
        d = {"scalar": {"tps": 10}}
        for name, rate, ratios in (
            ("tiles", 20, [0.99, 3]),
            ("vector", 11, [1.1, 1]),
            ("both", 15, [1.4, 1.6]),
        ):
            d[name] = {"tps": rate}
            d["scalar/" + name] = {"pairs": ratios}
        self.assertEqual(audit.select(d), "both")
        d["scalar/both"]["pairs"][0] = 0.99
        self.assertEqual(audit.select(d), "scalar")

    def test_client(self):
        run, meta, gold = session()
        result = audit.transport(run, meta, gold)
        self.assertEqual(result["chunks"], 192)
        self.assertEqual(result["median_first_ms"], 1e-6)
        for bad in (
            {"chunks": []},
            {"start": 1},
            {"elapsed": 5000},
            {"chunks": [2, 1, 3]},
            {"text": "e" * 64},
            {"decoded": "e" * 64},
            {"output": "f" * 64},
            {"input": "f" * 64},
            {"usage": {"completion_tokens": 512}},
            {"finish": "stop"},
        ):
            changed = deepcopy(run)
            changed["clients"][-1].update(bad)
            with self.assertRaises(ValueError):
                audit.transport(changed, meta, gold)

    def test_occupancy(self):
        run, meta, gold = session()
        run["clients"][0]["elapsed"] = 17000
        with self.assertRaises(ValueError):
            audit.transport(run, meta, gold)

    def test_ids(self):
        y = [81] * 512
        mark = {"tokens": 512, "output": audit.ev.fingerprint(y), "eos": False}
        audit.emitted(0, y, mark)
        for invalid in (
            y[:-1],
            y + [1],
            [True] + y[1:],
            [19] + y[1:],
            [248046] + y[1:],
        ):
            with self.assertRaises(ValueError):
                audit.emitted(0, invalid, mark)


if __name__ == "__main__":
    unittest.main()
