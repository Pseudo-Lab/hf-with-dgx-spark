"""Exercise raw completions, barrier and end conditions without a GPU."""

import hashlib
import http.client
import json
import unittest
from queue import SimpleQueue
from types import SimpleNamespace

import localai_loopback as http_local
import spark_loopback as chat


class Raw(unittest.TestCase):
    def test_submit(self):
        for width in (1, 4, 8):
            texts = [str(i) + "a" * 73681 for i in range(width)]
            with http_local.Burst(texts) as s:
                self.assertEqual(s.server.server_address[0], "127.0.0.1")
                self.assertEqual(s.path, "/v1/completions")
                sample = json.loads(s.jobs[0])
                self.assertEqual(sample["prompt"], texts[0])
                self.assertNotIn("messages", sample)
                self.assertFalse(sample["cache_prompt"] or sample["ignore_eos"])
                self.assertEqual(
                    (sample["seed"], sample["temperature"], sample["max_tokens"]),
                    (1, 0, 128),
                )
                s.launch()
                self.assertEqual(s.take(0), texts)
                for i, q in enumerate(s.answers):
                    q.put("원문")
                    q.put(str(i))
                    q.put((16384, 128, "length"))
                row = s.join()
            for i, client in enumerate(row["clients"]):
                self.assertEqual(
                    client["text"],
                    hashlib.sha256(("원문" + str(i)).encode()).hexdigest(),
                )
                a, b = client["chunks"]
                self.assertTrue(0 < a <= b <= client["elapsed"])
                self.assertLessEqual(client["start"] + client["elapsed"], row["wall"])

    def test_deny(self):
        for texts in ([], ["a", "b"], ["x"] * 4, ["a" * 98304]):
            with self.assertRaises(ValueError):
                http_local.Burst(texts)
        with http_local.Burst(["test"]) as s:
            for path, content, key in [
                (s.path, s.jobs[0], ""),
                (chat.PATH, s.jobs[0], s.key),
                (s.path, chat.body("test", 128), s.key),
            ]:
                c = http.client.HTTPConnection(*s.server.server_address, timeout=5)
                try:
                    c.request("POST", path, content, {"X-Local-Run": key})
                    self.assertEqual(c.getresponse().status, 403)
                finally:
                    c.close()
            self.assertTrue(s.requests.empty())

    def test_commit(self):
        for limit, eos in [(2, []), (128, [9])]:
            sink = SimpleQueue()
            s = http_local.Stream(sink, 512, limit, eos)
            with self.assertRaises(ValueError):
                s.put(SimpleNamespace(shape=(512,)))
            s.put(SimpleNamespace(shape=(1, 512)))
            with self.assertRaises(ValueError):
                s.end()
            s.put(SimpleNamespace(shape=(1,), item=lambda: 5))
            self.assertEqual(sink.get_nowait(), (0, 5, False))
            s.put(SimpleNamespace(shape=(1,), item=lambda: 9))
            self.assertEqual(sink.get_nowait(), (0, 9, True))
            s.end()
            self.assertTrue(s.ended)
            with self.assertRaises(ValueError):
                s.end()
            with self.assertRaises(ValueError):
                s.put(SimpleNamespace(shape=(1,)))


if __name__ == "__main__":
    unittest.main()
