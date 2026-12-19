"""Test loopback-only token delivery with no model, GPU or external network."""

import hashlib
import http.client
import unittest

import spark_loopback as loop


class TestLoopback(unittest.TestCase):
    def test_matching(self):
        texts = [f"질문 {k}" for k in range(8)]
        with loop.Session(texts, 4, 2) as s:
            self.assertEqual(s.server.server_address[0], "127.0.0.1")
            s.launch()
            for start in (0, 4):
                rows = s.take(start)
                self.assertEqual([r["content"] for r in rows], texts[start : start + 4])

                def send(sink):
                    for idx in range(4):
                        sink.put((idx, 0, False))
                    for idx in reversed(range(4)):
                        sink.put((idx, 1, True))
                    return 8

                def decode(idx, t, done, base=start):
                    return (
                        [str(idx + base)] if t == 0 else ["한글🙂"],
                        (3, 2, "length") if done else None,
                    )

                self.assertEqual(loop.deliver(s, start, send, decode), 8)
            result = s.join()
        for i, entry in enumerate(result["clients"]):
            self.assertEqual(
                entry["text"], hashlib.sha256((str(i) + "한글🙂").encode()).hexdigest()
            )
            self.assertEqual(
                entry["usage"],
                {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            )
            self.assertEqual(len(entry["chunks"]), 2)
            self.assertLessEqual(entry["chunks"][-1], entry["elapsed"])
            self.assertLessEqual(entry["start"] + entry["elapsed"], result["wall"])

    def test_deny(self):
        for job in [
            ([], 1, 1),
            (["a", "a"], 1, 2),
            (["a"], 2, 3),
            (["b"], 1, 0),
            (["x" * 20000], 1, 1),
        ]:
            with self.assertRaises(ValueError):
                loop.Session(*job)
        with loop.Session(["only"], 1, 2) as s:
            for key, text in [("", "only"), ("incorrect", "only"), (s.key, "unlisted")]:
                conn = http.client.HTTPConnection(*s.server.server_address, timeout=5)
                try:
                    conn.request(
                        "POST", loop.PATH, loop.body(text, 2), {"X-Local-Run": key}
                    )
                    self.assertEqual(conn.getresponse().status, 403)
                finally:
                    conn.close()
            self.assertTrue(s.requests.empty())
            self.assertEqual(len(s.allowed), 1)

    def test_failure(self):
        with loop.Session(["a"], 1, 1) as s:
            s.launch()
            s.take(0)

            def bad(*_):
                raise ValueError("test")

            with self.assertRaises(RuntimeError):
                loop.deliver(s, 0, lambda sink: sink.put((0, 3, True)), bad)
            with self.assertRaises(RuntimeError):
                s.join()


if __name__ == "__main__":
    unittest.main()
