"""Check fixed cohorts and prompt bounds without loading CUDA or weights."""

import json
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock

import generate_cohort as g


class Cohorts(unittest.TestCase):
    def test_read(self):
        a = SimpleNamespace(
            prompts=[],
            capacity=2048,
            depth=None,
            max_new_tokens=128,
            staged_prefill=False,
            w3_cache=None,
            bf16_tiles=False,
            window_limit=0,
        )
        self.assertEqual(
            g.inputs(a, StringIO('["가","나","다","라"]')), (list("가나다라"), 3, 1918)
        )
        for bad in (
            '""',
            "[0,1,2,3]",
            '["","","",""]',
            "[true]",
            "{}",
            "[[1],2,3,4]",
            "not json",
        ):
            with self.assertRaises(ValueError):
                g.inputs(a, StringIO(bad))
        a.prompts = list("abcdefgh")
        a.window_limit = 12
        with self.assertRaisesRegex(ValueError, "--window-limit"):
            g.inputs(a, None)
        a.depth = 3
        self.assertEqual(g.inputs(a, None)[1], 3)
        a.depth = None
        a.window_limit = 0
        self.assertEqual(g.inputs(a, None), (a.prompts, 1, 1920))
        a.staged_prefill = True
        with self.assertRaisesRegex(ValueError, "--w3-cache"):
            g.inputs(a, None)
        a.w3_cache = "w3.safetensors"
        self.assertEqual(g.inputs(a, None), (a.prompts, 1, 1920))

        a.bf16_tiles = True
        a.depth = 3
        with self.assertRaisesRegex(ValueError, "--bf16-tiles"):
            g.inputs(a, None)
        a.w3_cache = None
        a.staged_prefill = False
        self.assertEqual(g.inputs(a, None)[1], 3)
        a.prompts = list("abcd")
        with self.assertRaisesRegex(ValueError, "--bf16-tiles"):
            g.inputs(a, None)
        a.depth = 7
        self.assertEqual(g.inputs(a, None)[1], 7)

    def test_limits(self):
        xs = ["ok"] * 4
        self.assertEqual(g.options(xs, 2048, 128, 7), (7, 1914))
        self.assertEqual(g.options(xs * 2, 2048, 128, 3), (3, 1918))
        self.assertEqual(g.options(xs, 2048, 1, None), (3, 2048))
        self.assertEqual(g.options(xs, 4096, 128, 2), (2, 3967))
        self.assertEqual(g.options(xs, 2048, 2045, 3), (3, 1))
        for n, cap, length, depth in [
            (4, 2048, 2046, 3),
            (4, 2048, 1, 4),
            (8, 2048, 1, 2),
            (3, 2048, 10, 1),
            (5, 4096, 1, 1),
            (0, 4096, 10, None),
            (4, 2048, 0, 2),
            (4, 8192, 1, 1),
            (4, 2048, True, 1),
            (4, 2048, 1, True),
        ]:
            with self.assertRaises(ValueError):
                g.options(["x"] * n, cap, length, depth)

    def defaults(self, **kwargs):
        values = {
            "prompts": [],
            "capacity": 2048,
            "depth": None,
            "max_new_tokens": 128,
            "staged_prefill": False,
            "w3_cache": None,
            "bf16_tiles": False,
            "window_limit": 0,
            "projections": "separate",
            "fixed": False,
            "jsonl": True,
            "join_prefill": 8,
            "thinking": False,
            "include_ids": True,
        }
        return SimpleNamespace(**(values | kwargs))

    def test_jsonl(self):
        four = json.dumps(list("abcd"))
        eight = json.dumps(list("가나다라마바사아"))
        lines = iter([eight, eight])
        batches = g.batches(self.defaults(), lines)
        self.assertEqual(next(batches), (list("가나다라마바사아"), 3, 1918))
        self.assertEqual(next(lines), eight)  # The worker can reply before EOF.
        with self.assertRaises(StopIteration):
            next(batches)
        args = self.defaults(join_prefill=None)
        self.assertEqual(len(list(g.batches(args, [four, four]))), 2)
        self.assertEqual(
            len(list(g.batches(self.defaults(jsonl=False), StringIO(eight)))), 1
        )
        for bad in (four, "", "{}", "[1]", "[NaN]", '["na"'):
            batches = g.batches(args, [eight, bad])
            next(batches)
            with self.assertRaisesRegex(ValueError, "line 2"):
                next(batches)
        with self.assertRaisesRegex(ValueError, "at least one"):
            list(g.batches(args, []))
        with self.assertRaisesRegex(ValueError, "standard input"):
            list(g.batches(self.defaults(prompts=list("abcdefgh")), []))

    def test_join(self):
        for k in (4, 8):
            for w3 in (False, True):
                worker = Mock()
                g.install(worker, None, w3=w3)
                worker.set_prefill_group.assert_not_called()
                g.install(worker, k, w3=w3)
                worker.set_prefill_group.assert_called_once_with(
                    k, projections="chunk" if w3 else "bf16-chunk"
                )
        for change in (
            {"join_prefill": True},
            {"join_prefill": 7},
            {"capacity": 4096},
            {"depth": 1},
        ):
            with self.assertRaisesRegex(ValueError, "join-prefill"):
                g.validate(self.defaults(**change), list("abcdefgh"))
        with self.assertRaisesRegex(ValueError, "join-prefill"):
            g.validate(self.defaults(), list("abcd"))

    def test_ragged(self):
        for k in (4, 8):
            for w3 in (True, False):
                worker = Mock()
                g.install(worker, k, w3=w3, ragged=True)
                worker.set_prefill_group.assert_called_once_with(
                    k, projections="ragged" if w3 else "bf16-ragged"
                )
        for changes in (
            {"pack_chunks": True, "join_prefill": None},
            {"pack_chunks": 1},
        ):
            with self.assertRaisesRegex(ValueError, "pack-chunks"):
                g.validate(self.defaults(**changes), list("abcdefgh"))

    def test_prompt_length(self):
        x = Mock()
        x.size.return_value = 10
        self.assertEqual(
            g.tokenize(["A"], None, lambda *_: x, self.defaults(), 10), [x]
        )
        with self.assertRaisesRegex(ValueError, "Prompt 0"):
            g.tokenize(["A"], None, lambda *_: x, self.defaults(), 9)

    def test_one_response_per_request(self):
        worker = Mock(commits=[1, 2])
        worker.generate_queue.return_value = ([[31, g.EOS[0]]] * 8, None)
        tok = Mock()
        tok.decode.return_value = "답"
        ids = [Mock() for _ in range(8)]
        for i, x in enumerate(ids):
            x.size.return_value = x.numel.return_value = 33 + i
        for batch, n in enumerate([128, 129, 32, 33]):
            ids[0].size.return_value = n
            ids[0].numel.return_value = n
            stdout, stderr = StringIO(), StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                g.respond(
                    self.defaults(),
                    worker,
                    3,
                    ids,
                    tok,
                    synchronize=lambda: None,
                    batch=batch,
                    setup=2 if batch == 0 else None,
                )
            summary = json.loads(stderr.getvalue())
            self.assertEqual(
                (summary["output_tokens"], summary["batch"], summary["join_eligible"]),
                (16, batch, 33 <= n <= 128),
            )
            self.assertEqual("setup_seconds" in summary, batch == 0)
            rows = [json.loads(line) for line in stdout.getvalue().splitlines()]
            self.assertEqual(
                [(r["batch"], r["index"], r["finish"]) for r in rows],
                [(batch, i, "stop") for i in range(8)],
            )
            self.assertEqual(rows[0]["ids"], [31, g.EOS[0]])
        self.assertEqual(worker.generate_queue.call_count, 4)


if __name__ == "__main__":
    unittest.main()
