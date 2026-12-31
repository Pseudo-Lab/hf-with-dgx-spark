"""Inspect the pinned builder inside an offline Linux container, on loopback.

Use only reviewed packages and an already built kernel-builder. The fake API
has empty main and v1 branches. It accepts inline files only, without auth.
"""

import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_hf_interrupt as fixture
import check_hf_snapshot as snap
from check_krew_release import inventory, preview


class Recorder(fixture.Hub):
    requested = False

    def respond(self, verb, path, body, query=""):
        if path == "/api/repos/create":
            expected = {
                "name": "fixture",
                "organization": "test-only",
                "private": True,
                "type": "kernel",
            }
            snap.require(json.loads(body) == expected, "Unexpected creation request")
            self.requested = True
        return super().respond(verb, path, body, query)


def rehearse(binary, source, revision):
    repo, proposed = preview(source, revision)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for name in ("build.toml", "CARD.md", "LICENSE", "NOTICE"):
            if (source / name).exists():
                shutil.copyfile(source / name, folder / name)
        for name in ("benchmarks", "build"):
            shutil.copytree(source / name, folder / name)
        hub = Recorder({})
        # The fixture overrides the destination with test-only/fixture, v1.
        result = fixture.execute(binary, folder, hub, "--private")
        snap.require(result.returncode == 0 and hub.requested, result.stderr)
        report = {}
        for branch, files in proposed.items():
            actual = hub.files[branch]
            missing = sorted(set(files) - actual.keys())
            snap.require(
                missing == sorted({"LICENSE", "NOTICE"} & files.keys())
                and {**actual, **{k: files[k] for k in missing}} == files,
                f"Unexpected builder contents for {repo} {branch}",
            )
            report[branch] = {**inventory(actual), "supplement": missing}
        return repo, report


if __name__ == "__main__":
    snap.require(
        {p.name for p in Path("/sys/class/net").iterdir()} == {"lo"},
        "Run inside the documented container with --network=none",
    )
    (builder,) = Path("/nix/store").glob("*-kernel-builder-0.19.1/bin/kernel-builder")
    (source_sha,) = sys.argv[1:]
    print(
        json.dumps(
            {
                "kind": "offline-loopback",
                "source_commit": source_sha,
                "repositories": dict(
                    rehearse(builder, snap.PACKAGES / name, source_sha)
                    for name in snap.NAMES
                ),
            },
            indent=2,
        )
    )
