"""One barrier-synchronized HTTP /v1/completions burst with known raw inputs."""

import json
import threading
from time import perf_counter_ns

from spark_loopback import Session


class Burst(Session):
    """Fixed payloads only. No prompt template, prefix reuse or open listener."""

    path = "/v1/completions"
    max_body = 96 * 1024
    stamp_on_read = True

    def __init__(self, texts):
        if len(texts) not in (1, 4, 8):
            raise ValueError("Use one public cohort")
        super().__init__(texts, len(texts), 128)
        self.barrier = threading.Barrier(self.width, timeout=45)

    @staticmethod
    def payload(text, limit):
        return json.dumps(
            {
                "model": "qwen4",
                "prompt": text,
                "stream": True,
                "seed": 1,
                "temperature": 0,
                "max_tokens": limit,
                "cache_prompt": False,
                "ignore_eos": False,
                "stream_options": {"include_usage": True},
            }
        ).encode("ascii")

    @staticmethod
    def prompt(data):
        return data["prompt"]

    @staticmethod
    def piece(chunk):
        return {"text": chunk or ""}

    @staticmethod
    def content(choice):
        return choice["text"]

    def start_request(self, index):
        # Serialize before the barrier as in the upstream timing harness.
        ready = self.jobs[index]
        self.barrier.wait()
        return perf_counter_ns(), ready


class Stream:
    """Report exactly the tokens committed by the single-stream verifier."""

    def __init__(self, sink, length, limit, eos):
        self.sink = sink
        self.length = length
        self.limit = limit
        self.eos = eos
        self.prompt = False
        self.tokens = []
        self.done = False
        self.ended = False

    def put(self, item):
        if self.done or self.ended:
            raise ValueError("Unexpected late output")
        if not self.prompt:
            if tuple(item.shape) != (1, self.length):
                raise ValueError("Expected one full prompt")
            self.prompt = True
            return
        if tuple(item.shape) != (1,):
            raise ValueError("Expected one committed token")
        t = item.item()
        self.tokens.append(t)
        self.done = t in self.eos or len(self.tokens) == self.limit
        self.sink.put((0, t, self.done))

    def end(self):
        if self.ended or not self.done:
            raise ValueError("Incomplete or repeated end")
        self.ended = True
