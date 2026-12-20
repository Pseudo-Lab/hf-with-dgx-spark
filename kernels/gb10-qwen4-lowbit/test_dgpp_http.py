"""Exercise both request orders and detect wrong token, logit, stream or clock metadata."""

import copy
import unittest

import dgpp_http_check as app


class HTTP(unittest.TestCase):
    def setUp(self):
        self.old = {
            "serial": {
                k: {"output": str(i), "text": str(100 + i)}
                for i, k in enumerate(app.slots.REQUESTS)
            },
            "runs": [{"commits": [i]} for i in range(2)],
        }

    def make(self, idx):
        run = {"clients": [], "wall": 1000000000, "order": idx, "slots": app.keys(idx)}
        if idx != app.SINGLE:
            run["commits"] = [idx]
        for j, k in enumerate(app.keys(idx)):
            n, h = app.slots.REQUESTS[k]
            run["clients"].append(
                {
                    "start": j + 1,
                    "elapsed": 999999000,
                    "finish": "length",
                    "input": h,
                    "text": "1" * 64,
                    "decoded": "1" * 64,
                    "usage": {
                        "prompt_tokens": n,
                        "completion_tokens": 256,
                        "total_tokens": 256 + n,
                    },
                    "output": self.old["serial"][k]["output"],
                    "full": self.old["serial"][k]["text"],
                    "chunks": [2000000, 3000000],
                }
            )
        return run

    def test_all(self):
        self.assertEqual(
            tuple(i for i in app.ORDER if i != app.SINGLE), app.slots.ORDER
        )
        for idx in app.ORDER:
            row = self.make(idx)
            x = app.response(row, idx, self.old)
            data = app.summarize([row] * 4)
            self.assertEqual(x["tps"], len(app.keys(idx)) * 256)
            self.assertEqual(data["tok_s"], x["tps"])
            self.assertEqual(data["median_first_ms"], 2)
            self.assertEqual(data["max_gap_ms"], 1)

    def test_changed(self):
        for idx in (0, 1, app.SINGLE):
            for k, v in [
                ("input", "wrong"),
                ("output", "wrong"),
                ("full", "wrong"),
                ("start", 1234567),
                ("decoded", "wrong"),
                ("finish", "stop"),
                ("chunks", [1, 1]),
                ("chunks", [1000000000]),
            ]:
                row = self.make(idx)
                row["clients"][-1][k] = v
                with self.assertRaises(ValueError):
                    app.response(row, idx, self.old)
            broken = copy.deepcopy(self.make(idx))
            broken["commits"] = [3]
            with self.assertRaises(ValueError):
                app.response(broken, idx, self.old)


if __name__ == "__main__":
    unittest.main()
