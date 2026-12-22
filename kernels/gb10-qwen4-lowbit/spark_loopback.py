"""A fixed-input HTTP timing harness for the local GB10, never a public server.

Each session accepts only a known set of requests on a fresh IPv4 loopback port.
It has no route to a general chat model and stores neither input nor output text.
"""

import hashlib
import http.client
import json
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from queue import SimpleQueue
from time import perf_counter_ns

PATH = "/v1/chat/completions"
MODEL = "Qwen/Qwen4-35B-A3B"
TIMEOUT = 900
MAX_BODY = 16384


def body(text, limit):
    request = {
        "model": MODEL,
        "messages": [{"role": "user", "content": text}],
        "max_tokens": limit,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    return json.dumps(request).encode("ascii")


def packet(message):
    return (
        b"data: "
        + json.dumps(message, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        + b"\n\n"
    )


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    disable_nagle_algorithm = True

    def log_message(self, *_):
        pass

    def do_POST(self):
        self.connection.settimeout(TIMEOUT)
        session = self.server.session
        secret = self.headers.get("X-Local-Run", "")
        size = self.headers.get("Content-Length", "")
        if not (
            self.path == session.path
            and self.headers.get("Transfer-Encoding") is None
            and secret.isascii()
            and secrets.compare_digest(secret, session.key)
            and size.isascii()
            and size.isdecimal()
            and len(size) <= len(str(session.max_body))
            and 0 < int(size) <= session.max_body
        ):
            self.send_error(403)
            return
        data = self.rfile.read(int(size))
        with session.lock:
            i = session.allowed.pop(data, None)
        if i is None:
            self.send_error(403)
            return
        # Reparse the actual HTTP message; only a byte-for-byte match to the
        # submitted fixture can enter the worker's queue.
        message = session.prompt(json.loads(data))
        session.requests.put((i, message))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        while True:
            chunk = session.answers[i].get(timeout=TIMEOUT)
            if chunk is None:
                return
            if isinstance(chunk, str):
                self.wfile.write(
                    packet(
                        {
                            "choices": [
                                {
                                    "index": 0,
                                    **session.piece(chunk),
                                    "finish_reason": None,
                                }
                            ]
                        }
                    )
                )
                continue
            n, m, finish = chunk
            self.wfile.write(
                packet(
                    {
                        "choices": [
                            {"index": 0, **session.piece(None), "finish_reason": finish}
                        ]
                    }
                )
            )
            self.wfile.write(
                packet(
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": n,
                            "completion_tokens": m,
                            "total_tokens": n + m,
                        },
                    }
                )
            )
            self.wfile.write(b"data: [DONE]\n\n")
            return


class Local(ThreadingHTTPServer):
    request_queue_size = 128
    allow_reuse_address = False
    daemon_threads = True

    def get_request(self):
        conn, addr = super().get_request()
        conn.settimeout(30)
        return conn, addr


class Session:
    """Run fixed, sequential client jobs per thread, with one shared work list."""

    path = PATH
    max_body = MAX_BODY
    payload = staticmethod(body)

    @staticmethod
    def prompt(data):
        return data["messages"][0]

    @staticmethod
    def piece(chunk):
        return {"delta": {"content": chunk} if chunk is not None else {}}

    @staticmethod
    def content(choice):
        return choice["delta"].get("content")

    stamp_on_read = False

    def start_request(self, index):
        return perf_counter_ns(), None

    def __init__(self, texts, width, limit):
        self.key = secrets.token_hex(24)
        self.texts = texts
        self.width = width
        self.limit = limit
        self.jobs = [self.payload(t, limit) for t in texts]
        self.allowed = {v: i for i, v in enumerate(self.jobs)}
        if not (
            len(texts) == len(self.allowed)
            and 1 <= width <= 64
            and len(texts) % width == 0
            and len(texts) > 0
            and 1 <= limit <= 512
            and max(map(len, self.jobs)) <= self.max_body
        ):
            raise ValueError("Invalid fixed request list")
        self.lock = threading.Lock()
        self.requests = SimpleQueue()
        self.answers = [SimpleQueue() for _ in texts]
        self.results = [None for _ in texts]
        self.clients = []
        self.errors = SimpleQueue()
        self.abort = threading.Event()
        self.todo = iter(range(len(texts)))

    def __enter__(self):
        self.server = Local(("127.0.0.1", 0), Handler)
        self.server.session = self
        self.thread = threading.Thread(
            target=self.server.serve_forever, args=(0.05,), daemon=True
        )
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.abort.set()
        for q in self.answers:
            q.put(None)
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        for c in self.clients:
            c.join(timeout=3)

    def read(self, index):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=TIMEOUT)
        stamps = []
        digest = hashlib.sha256()
        finish = usage = None
        done = False
        start, ready = self.start_request(index)
        try:
            conn.request(
                "POST",
                self.path,
                ready
                if ready is not None
                else self.payload(self.texts[index], self.limit),
                {"Content-Type": "application/json", "X-Local-Run": self.key},
            )
            response = conn.getresponse()
            if response.status != 200:
                raise RuntimeError("Unexpected local response code")
            for line in response:
                received = perf_counter_ns() if self.stamp_on_read else None
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                if line == b"data: [DONE]":
                    done = True
                    continue
                item = json.loads(line[5:])
                if done or "error" in item:
                    raise RuntimeError("Invalid event order")
                if item.get("usage") is not None:
                    if usage is not None or finish is None:
                        raise RuntimeError("Early or repeated usage")
                    usage = item["usage"]
                for choice in item["choices"]:
                    text = self.content(choice)
                    if finish is not None:
                        raise RuntimeError("Late text")
                    if text:
                        stamps.append((received or perf_counter_ns()) - start)
                        digest.update(text.encode("utf-8"))
                    finish = choice.get("finish_reason")
            end = perf_counter_ns()
        finally:
            conn.close()
        if not (done and stamps and usage and finish in ("stop", "length")):
            raise RuntimeError("Missing text, end or token counts")
        return {
            "start": start - self.start,
            "elapsed": end - start,
            "text": digest.hexdigest(),
            "chunks": stamps,
            "usage": usage,
            "finish": finish,
        }

    def client(self):
        while not self.abort.is_set():
            with self.lock:
                index = next(self.todo, None)
            if index is None:
                return
            try:
                self.results[index] = self.read(index)
            except Exception as exc:  # noqa: BLE001 - propagate thread failures to owner
                self.abort.set()
                self.errors.put(exc)
                self.requests.put(None)
                return

    def launch(self):
        self.start = perf_counter_ns()
        self.clients = [
            threading.Thread(target=self.client, daemon=True) for _ in range(self.width)
        ]
        for c in self.clients:
            c.start()

    def take(self, begin):
        pending = []
        for _ in range(self.width):
            item = self.requests.get(timeout=TIMEOUT)
            if item is None:
                raise RuntimeError(
                    "Client failed before admission"
                ) from self.errors.get_nowait()
            pending.append(item)
        # The device receives one cohort of identically ordered requests, even
        # if the HTTP handshakes arrive out of order.
        pending.sort(key=lambda x: x[0])
        if [i for i, _ in pending] != list(range(begin, begin + self.width)):
            raise RuntimeError("Different admission cohort")
        return [message for _, message in pending]

    def join(self):
        for c in self.clients:
            c.join(timeout=TIMEOUT)
        wall = perf_counter_ns() - self.start
        if self.abort.is_set():
            raise RuntimeError("Client failed") from self.errors.get_nowait()
        if (
            self.allowed
            or any(c.is_alive() for c in self.clients)
            or any(x is None for x in self.results)
        ):
            raise RuntimeError("Missing response")
        return {"wall": wall, "clients": self.results}


def relay(sink, targets, decode, errors):
    """No tensor access. Each event carries two integers and a boolean."""
    closed = set()
    try:
        while True:
            event = sink.get()
            if event is None:
                break
            i, token, done = event
            if (
                type(i) is not int
                or not 0 <= i < len(targets)
                or i in closed
                or type(token) is not int
                or type(done) is not bool
            ):
                raise ValueError("Invalid committed token")
            pieces, counts = decode(i, token, done)
            if done != (counts is not None):
                raise ValueError("Misplaced completion")
            for text in pieces:
                if text:
                    targets[i].put(text)
            if counts is not None:
                targets[i].put(counts)
                closed.add(i)
        if len(closed) != len(targets):
            raise ValueError("Incomplete stream")
    except Exception as exc:  # noqa: BLE001 - propagate thread failures to owner
        errors.put(exc)
        for channel in targets:
            channel.put(None)


def deliver(session, offset, generate, decode):
    tokens = SimpleQueue()
    errors = SimpleQueue()
    channels = session.answers[offset : offset + session.width]
    thread = threading.Thread(
        target=relay, args=(tokens, channels, decode, errors), daemon=True
    )
    thread.start()
    try:
        result = generate(tokens)
    finally:
        tokens.put(None)
        thread.join(timeout=TIMEOUT)
    if thread.is_alive():
        raise RuntimeError("Unfinished token stream")
    if not errors.empty():
        raise RuntimeError("Text conversion failed") from errors.get_nowait()
    return result
