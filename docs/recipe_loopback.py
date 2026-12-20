"""One synchronous raw completion over loopback. The GPU stays on its owner thread."""

import json
import time
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer

from pentatonic_files import LIMIT, check

PATH = "/v1/completions"
HOST = "127.0.0.1"


def body(prompt):
    return {
        "model": "qwen4-35b-a3b",
        "prompt": prompt,
        "max_tokens": LIMIT,
        "temperature": 0,
        "top_k": 1,
        "ignore_eos": True,
    }


def send(port, request):
    conn = HTTPConnection(HOST, port, timeout=120)
    try:
        conn.request(
            "POST", PATH, body=request, headers={"Content-Type": "application/json"}
        )
        reply = conn.getresponse()
        check(reply.status == 200, "Completion unavailable")
        return json.loads(reply.read())
    finally:
        conn.close()


class Raw(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        # Only the expected, finite fixture can reach the model. Do not expose a
        # general endpoint or accept parameters supplied by other processes.
        s = self.server
        try:
            self.connection.settimeout(10)
            n = int(self.headers.get("Content-Length", "-1"))
            if (
                self.path != PATH
                or n != len(s.expected)
                or self.rfile.read(n) != s.expected
            ):
                self.send_error(400)
                return
            start = time.perf_counter_ns()
            result = s.complete(json.loads(s.expected)["prompt"])
            s.elapsed = time.perf_counter_ns() - start
            data = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as exc:  # noqa: BLE001 - rethrow on calling thread
            s.failure = exc
            self.send_error(500)


class Local(HTTPServer):
    allow_reuse_address = False
    timeout = 10

    def __init__(self):
        super().__init__((HOST, 0), Raw)

    def get_request(self):
        client, peer = super().get_request()
        client.settimeout(10)
        return client, peer

    def roundtrip(self, prompt, complete):
        self.complete = complete
        self.failure = None
        self.expected = json.dumps(body(prompt)).encode()
        self.elapsed = None
        start = time.perf_counter_ns()
        try:
            with ThreadPoolExecutor(1) as pool:
                pending = pool.submit(self.request, prompt)
                self.handle_request()
                if self.failure is not None:
                    raise self.failure
                response = pending.result()
                total = time.perf_counter_ns() - start
        finally:
            self.complete = None
            self.expected = None
        check(
            self.elapsed is not None and 0 < self.elapsed <= total,
            "Invalid loopback time",
        )
        return response, self.elapsed, total

    def request(self, prompt):
        return send(self.server_port, json.dumps(body(prompt)).encode())
