"""Small offline stream checks. No server other than a transient loopback fixture."""

import json
import unittest
from unittest.mock import patch

import receipt_http_check as m
import spark_loopback as wire


class Clock(unittest.TestCase):
    def test_weight(self):
        rows = [
            {"usage": {"completion_tokens": n}, "elapsed": t, "chunks": [10, 20]}
            for n, t in ((2, 40), (4, 80))
        ]
        z = m.aggregate(rows)
        self.assertEqual(z["output_tps"], 60e6)
        self.assertEqual(z["remaining_tps"], 40e6)
        self.assertEqual(z["wall_tps"], 50e6)
        self.assertEqual(z["mean_first_ms"], 1e-5)
        with self.assertRaises(ValueError):
            m.aggregate([dict(rows[0], elapsed=10)])

    def test_config(self):
        for profile in (m.http.DENSE, m.http.W3):
            d = m.config(profile)
            self.assertFalse(d["settings"]["screen_head"])
            self.assertNotIn("screen_bits", d["settings"])
            self.assertEqual(d["capacity"], 2048)
            self.assertEqual(d["depth"], 7)
            self.assertEqual(d["bits"], [8, 4])
        self.assertEqual(m.config(m.http.NATIVE), {"native": True})

    def test_template(self):
        class Single:
            def apply_chat_template(self, msg, **opts):
                self.msg = msg
                self.opts = opts
                return {"input_ids": [[1, 248068]]}

        t = Single()
        self.assertEqual(m.inputs.generate_ids(t, "x"), [1, 248068])
        self.assertEqual(t.msg, [{"role": "user", "content": "x"}])
        self.assertTrue(
            all(
                t.opts[k]
                for k in (
                    "enable_thinking",
                    "add_generation_prompt",
                    "tokenize",
                    "return_dict",
                )
            )
        )

    def test_wire(self):
        text = "첫 줄\nline"
        body = json.loads(wire.body(text, 128))
        self.assertEqual(body["temperature"], 0)
        self.assertEqual(body["max_tokens"], 128)
        with wire.Session([text], 1, 128) as s:
            s.launch()
            self.assertEqual(s.take(0), body["messages"])

            def go(q):
                q.put((0, 1, False))
                q.put((0, 2, True))
                return [[1, 2]]

            tokens = wire.deliver(
                s,
                0,
                go,
                lambda i, t, last: ([str(t)], (41, 2, "stop") if last else None),
            )
            row = s.join()["clients"][0]
        self.assertEqual(tokens, [[1, 2]])
        self.assertEqual(row["text"], m.inputs.digest(b"12"))
        self.assertEqual(row["usage"]["completion_tokens"], 2)
        self.assertEqual(len(row["chunks"]), 2)

    @patch("raw_http_check.inspect_proof", return_value=128)
    def test_mutations(self, _):
        names = m.src.IDS
        self.assertEqual([sorted(col) for col in zip(*m.SCHEDULE)], [sorted(names)] * 3)
        proof = {k: {"output": "b" * 64, "eos": False} for k in names}
        meta = [{"name": k, "count": 1, "ids": k} for k in names]

        def case(k):
            x = {
                "start": 1,
                "elapsed": 99,
                "chunks": [10, 20],
                "input": k,
                "output": "b" * 64,
                "finish": "length",
                "usage": {
                    "completion_tokens": 128,
                    "prompt_tokens": 1,
                    "total_tokens": 129,
                },
                "text": "c" * 64,
                "decoded": "c" * 64,
            }
            return {"name": k, "clients": [x], "wall": 100}

        runs = [[case(k) for k in keys] for keys in m.SCHEDULE]
        self.assertEqual(m.deliveries(runs, meta, proof)["all"]["tokens"], 1152)
        for bad in (
            {"output": "a" * 64},
            {"finish": "stop"},
            {"text": "a" * 64},
            {"input": "wrong"},
            {"elapsed": 100},
            {"chunks": [40, 31]},
            {"usage": {}},
            {"text": "d" * 64, "decoded": "d" * 64},
        ):
            with (
                self.subTest(bad=bad),
                self.assertRaises(ValueError),
                patch.dict(runs[1][1]["clients"][0], bad),
            ):
                m.deliveries(runs, meta, proof)
        with self.assertRaises(ValueError):
            m.deliveries(runs[::-1], meta, proof)


if __name__ == "__main__":
    unittest.main()
