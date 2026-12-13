"""Launch one process per input set, mode and seed. No GPU is needed for --dry-run."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SUITES = ("sweep", "followup", "dense")


def jobs(output):
    paths = [ROOT / "inputs" / f"{name}.json" for name in SUITES]
    manifests = {path: json.loads(path.read_text()) for path in paths}
    for mode in ("eager", "default", "reduce-overhead", "max-autotune"):
        for path, manifest in manifests.items():
            for split in sorted({case["split"] for case in manifest["cases"]}):
                for seed in manifest["seeds"]:
                    result = output / path.stem / f"{split}-{mode}-{seed}.json"
                    yield [sys.executable, str(ROOT / "sweep.py"), "--manifest", str(path),
                           "--mode", mode, "--split", split, "--seed", str(seed), "--output", str(result)]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    for command in jobs(args.output):
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)
