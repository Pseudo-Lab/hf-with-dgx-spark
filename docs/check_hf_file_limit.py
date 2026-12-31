"""Run the optional per-ref budget patch on the real CLI with a local Hub.

Use the same pinned archive and offline Cargo cache as check_hf_interrupt.py.
The mock rejects a commit that would exceed its own limit. We additionally
require the guarded client to refuse before sending even the first commit.
"""

import argparse
import subprocess
import tempfile
from itertools import islice
from pathlib import Path
from urllib.parse import parse_qs, unquote

import check_hf_interrupt as cli
from check_hf_snapshot import require
from check_hf_upload import sources

LIMIT = 50_000  # Example from issue #1021. Not a default for other repositories.
OPTION = "--max-files-per-ref"
PATCH = Path(__file__).resolve().with_name("kernel-builder-file-limit.diff")


class CountedHub(cli.Hub):
    def __init__(self, old, page_size=2_000, reject_page=None):
        super().__init__(old)
        self.page_size = page_size
        self.reject_page = reject_page
        self.pages = []
        self.requests = []
        self.payloads = []

    def respond(self, verb, path, body, query=""):
        path = unquote(path)
        if verb == "GET" and path == "/api/whoami-v2":
            return 200, {"name": "test-only"}
        if verb == "GET" and path == cli.API + "/discussions":
            item = {"num": 7, "title": "Uploaded using `kernel-builder`."}
            return 200, {"discussions": [item], "count": 1}
        if verb == "GET" and path == cli.API + "/discussions/7":
            return 200, {"changes": {"base": "refs/heads/v1"}}
        for b in self.files:
            if verb == "POST" and path == cli.API + "/preupload/" + b:
                self.payloads.append(b)
            if verb == "GET" and path.rstrip("/") == cli.API + "/tree/" + b:
                page = int(parse_qs(query).get("page", ["1"])[0])
                self.pages.append((b, page))
                if (b, page) == self.reject_page:
                    return 400, {"error": "synthetic listing failure"}
                end = page * self.page_size
                if end < len(self.files[b]):
                    self.next_page = page + 1
                entries = islice(self.files[b].items(), end - self.page_size, end)
                return 200, [
                    {"type": "directory", "path": "build", "oid": cli.SHA, "size": 0},
                    *(
                        {"type": "file", "path": p, "oid": cli.SHA, "size": len(s)}
                        for p, s in entries
                    ),
                ]
        return super().respond(verb, path, body, query)

    def commit(self, branch, body):
        previous = self.files[branch]
        result = super().commit(branch, body)
        total = len(self.files[branch])
        self.requests.append((branch, total))
        if total > LIMIT:
            self.files[branch] = previous
            self.commits.pop()
            return 400, {"error": "mock server file limit"}
        return result


def fill(count):
    return {f"build/other/{i:05}.txt": b"prior" for i in range(count)}


def run(binary, directory):
    def attempt(hub, message=None):
        initial = {k: v.copy() for k, v in hub.files.items()}
        proc = cli.execute(binary, folder, hub, OPTION, str(LIMIT))
        if message is None:
            require(proc.returncode == 0, proc.stderr)
        else:
            require(proc.returncode and message in proc.stderr, proc.stderr)
            require(
                not hub.requests and not hub.payloads and hub.files == initial,
                "Client already sent files",
            )
        print(
            folder.name,
            "pages",
            len(hub.pages),
            "commits",
            hub.requests,
            message or "allowed",
            flush=True,
        )

    # Match the reported final count with synthetic inputs, not the real repository.
    folder = directory / "last"
    folder.mkdir()
    old, _, _ = cli.example(folder, [1000, 1000], False)
    old.update(fill(48_711 - len(old)))
    baseline = CountedHub(old)
    result = cli.execute(binary, folder, baseline)
    require(
        result.returncode
        and baseline.requests
        == [("main", 1), ("v1", 48_712), ("v1", 49_712), ("v1", 50_712)]
        and len(baseline.files["v1"]) == 49_712,
        "Server did not reject the last batch",
    )
    print("unguarded", baseline.requests, flush=True)
    hub = CountedHub(old)
    attempt(hub, "Batch 3/3 would leave 50712 files on `v1`")
    require(("v1", 25) in hub.pages, "Missing last page")

    # An overwrite of an existing file does not increase the count. The card
    # replaces the deleted path in the same commit at 999 operations, but
    # must be sent in a separate commit if a whole variant needs 1,000.
    for size in (999, 1000):
        folder = directory / f"replace-{size}"
        folder.mkdir()
        old, new, prefixes = cli.example(folder, [size], True)
        old.update({p: b"old" for p in new if p.startswith(tuple(prefixes))})
        extra = fill(LIMIT - len(old))
        old.update(extra)
        new.update(extra)
        require(len(old) == len(new) == LIMIT, "Wrong threshold control")
        hub = CountedHub(old)
        attempt(hub, None if size == 999 else "Batch 1/2 would leave 50001")
        if size == 999:
            require(
                hub.files["v1"] == new and hub.commits == [("main", 1), ("v1", 1000)],
                "Wrong count at the limit",
            )

    folder = directory / "main"
    folder.mkdir()
    old, _, _ = cli.example(folder, [4], True)
    hub = CountedHub(old)
    hub.files["main"] = fill(LIMIT)
    attempt(hub, "50001 files on `main`")
    for branch, page in [("main", 1), ("v1", 2)]:
        hub = CountedHub(old, page_size=2, reject_page=(branch, page))
        attempt(hub, f"Cannot count files at `{branch}`")
        require((branch, page) in hub.pages, "Listing failure missed")
    hub = CountedHub(old)
    result = cli.execute(binary, folder, hub, OPTION, "0")
    require(
        result.returncode
        and OPTION in result.stderr
        and not hub.pages
        and not hub.requests,
        "Expected a positive count",
    )

    # A PR being updated can already differ from its base branch.
    folder = directory / "open-pr"
    folder.mkdir()
    old, _, _ = cli.example(folder, [2], False)
    hub = CountedHub(old)
    ref = "refs/pr/7"
    hub.files[ref] = fill(5)
    result = cli.execute(binary, folder, hub, "--create-pr", OPTION, "6")
    require(
        result.returncode
        and "8 files on `refs/pr/7`" in result.stderr
        and (ref, 1) in hub.pages
        and ("v1", 1) not in hub.pages
        and not hub.requests
        and not hub.payloads,
        result.stderr,
    )
    print("Existing PR", hub.pages, "no writes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve()
        for grouped, tree, env in sources(args.archive, root, cli.PATCH, cli.REVISION):
            if not grouped:
                continue
            for extra in (["--check"], []):
                subprocess.run(
                    ["git", "apply", *extra, PATCH], cwd=tree, env=env, check=True
                )
            binary = cli.build(tree, env, root)
            # Ensure skipping the new option still passes the interruption tests.
            cli.check(binary, root / "regression", True)
            run(binary, root)


if __name__ == "__main__":
    main()
