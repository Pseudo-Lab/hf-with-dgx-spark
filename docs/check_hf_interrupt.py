"""Run the pinned kernel-builder upload CLI against an in-memory loopback Hub.

Only synthetic, tiny inline files are used. No personal credentials are read
by the CLI. The fixture accepts only loopback requests and never signs a kernel.
"""

import argparse
import base64
import json
import subprocess
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from check_hf_batches import PATCH, REVISION
from check_hf_snapshot import require
from check_hf_upload import sources

REPO = "test-only/fixture"
API = "/api/kernels/" + REPO
SHA = "a" * 40
V = "v1"
CARD = b"test card"
BRANCHES = ("main", V)


class Hub:
    """Accept complete commits, or reject one version commit before applying it."""

    def __init__(self, old):
        self.files = {"main": {}, V: old.copy()}
        self.commits = []
        self.errors = []
        self.fail = None
        self.next_page = None

    def commit(self, branch, body):
        header, *ops = map(json.loads, body.splitlines())
        require(header["key"] == "header" and 0 < len(ops) <= 1000, "Invalid batch")
        staged = self.files[branch].copy()
        seen = set()
        for op in ops:
            path = op["value"]["path"]
            require(path not in seen, "Repeated path")
            seen.add(path)
            if op["key"] == "deletedFile":
                del staged[path]
            else:
                require(op["key"] == "file", "Only inline files are supported")
                staged[path] = base64.b64decode(op["value"]["content"], validate=True)
        if branch == V and self.fail is not None:
            self.fail -= 1
            if self.fail == 0:
                return 400, {"error": "simulated interruption"}
        self.files[branch] = staged
        self.commits.append((branch, len(ops)))
        return 200, {"commitOid": SHA}

    def respond(self, verb, path, body, query=""):
        if verb == "POST" and path == "/api/repos/create":
            return 200, {"url": "https://fixture.invalid/" + REPO}
        if verb == "GET" and path == API + "/refs":
            refs = [
                {"ref": "refs/heads/" + b, "name": b, "targetCommit": SHA}
                for b in BRANCHES
            ]
            return 200, {"branches": refs, "tags": []}
        for b in BRANCHES:
            if verb == "GET" and path.rstrip("/") == API + "/tree/" + b:
                return 200, [
                    {"path": k, "size": len(data), "oid": SHA, "type": "file"}
                    for k, data in self.files[b].items()
                ]
            if verb == "POST" and path == API + "/preupload/" + b:
                return 200, {
                    "files": [
                        {"path": f["path"], "uploadMode": "regular"}
                        for f in json.loads(body)["files"]
                    ]
                }
            if verb == "POST" and path == API + "/commit/" + b:
                return self.commit(b, body)
        raise ValueError((verb, path))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def respond(self):
        hub = self.server.hub
        try:
            require(self.headers["Host"] == self.server.address, "Unexpected host")
            payload = self.rfile.read(int(self.headers.get("Content-Length", 0)))
            url = urlsplit(self.path)
            hub.next_page = None
            code, result = hub.respond(self.command, url.path, payload, url.query)
        except (KeyError, ValueError, TypeError, OSError) as exc:
            hub.errors.append(repr(exc))
            code, result = 400, {"error": "fixture failure"}
        raw = json.dumps(result).encode()
        self.send_response(code)
        if code == 200 and hub.next_page is not None:
            nxt = f"http://{self.server.address}{url.path}?page={hub.next_page}"
            self.send_header("Link", f'<{nxt}>; rel="next"')
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    do_POST = do_GET = respond


def execute(binary, folder, hub, *options):
    # No shell, inherited HF or proxy variables, user cache, or custom endpoint.
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.address = "127.0.0.1:" + str(server.server_port)
        server.hub = hub
        env = {
            "HOME": str(folder),
            "HF_HOME": str(folder / "home"),
            "HF_ENDPOINT": "http://" + server.address,
            "NO_PROXY": "127.0.0.1",
            "ALL_PROXY": "http://" + server.address,
        }
        worker = threading.Thread(target=server.serve_forever, args=(0.02,))
        worker.start()
        try:
            proc = subprocess.run(
                [
                    binary,
                    "upload",
                    "--quiet",
                    "--repo-id",
                    REPO,
                    "--branch",
                    V,
                    *options,
                    ".",
                ],
                env=env,
                cwd=folder,
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        finally:
            server.shutdown()
            worker.join()
    require(not hub.errors, repr(hub.errors))
    return proc


# Counts include one stale-file deletion per previously existing variant.
# The card adds one operation to each branch, including the version branch.
def example(folder, counts, stale):
    build = folder / "build"
    build.mkdir()
    (build / "CARD.md").write_bytes(CARD)
    old = {"build/unrelated/keep.py": b"untouched"}
    new = {**old, "README.md": CARD}
    prefixes = []
    for index, count in enumerate(counts):
        prefix = f"build/kernel-{index}/"
        prefixes.append(prefix)
        if stale:
            old[prefix + "obsolete.py"] = b"previous"
            old[prefix + "metadata.json"] = b'{"version":0}'
        # The metadata follows all the data files in lexical path order.
        new[prefix + "metadata.json"] = b'{"version":1}'
        for i in range(count - int(stale) - 1):
            new[prefix + f"data/{i:04}.txt"] = f"{index}/{i}".encode()
    for path, data in new.items():
        if path.startswith(tuple(prefixes)):
            target = folder / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    return old, new, prefixes


def broken(old, new, current, prefixes):
    def subset(files, prefix):
        return {p: v for p, v in files.items() if p.startswith(prefix)}

    return [
        prefix
        for prefix in prefixes
        if subset(current, prefix) not in (subset(old, prefix), subset(new, prefix))
    ]


def trial(binary, folder, name, counts, stale, lengths, partial):
    old, new, prefixes = example(folder, counts, stale)
    hub = Hub(old)
    proc = execute(binary, folder, hub)
    if not lengths:
        require(proc.returncode and "1001" in proc.stderr, proc.stderr)
        require(not hub.commits and hub.files == {"main": {}, V: old}, "Late refusal")
        print(name, "rejected before file commits")
        return
    target = {"main": {"README.md": CARD}, V: new}
    order = [("main", 1)] + [(V, n) for n in lengths]
    require(proc.returncode == 0, proc.stderr)
    require(hub.files == target and hub.commits == order, repr(hub.commits))
    damaged = []
    for k in range(1, len(lengths) + 1):
        hub = Hub(old)
        hub.fail = k
        proc = execute(binary, folder, hub)
        require(proc.returncode and hub.fail == 0, "Missed failure injection")
        require(hub.commits == order[:k], "Commit after interruption")
        require(hub.files["main"] == target["main"], "Incorrect main branch")
        keep = "build/unrelated/keep.py"
        require(hub.files[V].get(keep) == old[keep], "Damaged a sibling build")
        errors = broken(old, new, hub.files[V], prefixes)
        if not stale and errors:
            require(
                all(p + "metadata.json" not in hub.files[V] for p in errors),
                "Expected missing metadata for an interrupted new variant",
            )
        damaged.append(len(errors))
        # A rerun must reconcile stale deletes against what already succeeded.
        hub.fail = None
        proc = execute(binary, folder, hub)
        require(proc.returncode == 0 and hub.files == target, "Recovery failed")
    require(damaged == partial, f"{name} partial variants: {damaged}")
    print(name, lengths, "partial", damaged, "retries", len(damaged), flush=True)


def check(binary, root, fixed):
    cases = [
        ("new", [998, 12], False, ([1000, 11], [0, 1]), ([999, 12], [0, 0])),
        (
            "replacement",
            [600, 600, 600],
            True,
            ([1000, 801], [0, 2]),
            ([601, 600, 600], [0, 0, 0]),
        ),
        ("limit", [1000], True, ([1000, 1], [0, 1]), ([1, 1000], [0, 0])),
        ("oversized", [1001], True, ([1000, 2], [0, 1]), ([], [])),
    ]
    print("Patched" if fixed else "Original", flush=True)
    for name, counts, stale, before, after in cases:
        folder = root / name
        folder.mkdir(parents=True)
        trial(binary, folder, name, counts, stale, *(after if fixed else before))


def build(tree, env, root):
    # An existing target may hold a patched binary newer than the archive.
    env["CARGO_TARGET_DIR"] = str(root / "cargo-target")
    (tree / "kernel-builder/src/upload.rs").touch()
    run = subprocess.run(
        [
            "cargo",
            "build",
            "--offline",
            "--locked",
            "-p",
            "hf-kernel-builder",
            "--bin",
            "kernel-builder",
            "--message-format=json",
        ],
        env=env,
        cwd=tree,
        capture_output=True,
        text=True,
        check=False,
    )
    require(run.returncode == 0, run.stderr + run.stdout[-2000:])
    paths = [
        d["executable"]
        for d in map(json.loads, run.stdout.splitlines())
        if d.get("executable") and d["target"]["name"] == "kernel-builder"
    ]
    require(len(paths) == 1, "Cannot identify kernel-builder executable")
    return Path(paths[0]).resolve()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        for fixed, tree, env in sources(args.archive, root, PATCH, REVISION):
            check(build(tree, env, root), root / str(fixed), fixed)


if __name__ == "__main__":
    main()
