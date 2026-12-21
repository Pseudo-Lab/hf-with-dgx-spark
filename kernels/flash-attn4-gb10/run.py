"""Launch one process per input set, mode and seed. No GPU is needed for --dry-run."""
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SUITES = ("sweep", "followup", "dense")


def jobs(output, allow_unsafe_asymmetric=False):
    paths = [ROOT / "inputs" / f"{name}.json" for name in SUITES]
    manifests = {path: json.loads(path.read_text()) for path in paths}
    for mode in ("eager", "default", "reduce-overhead", "max-autotune"):
        for path, manifest in manifests.items():
            for split in sorted({case["split"] for case in manifest["cases"]}):
                for seed in manifest["seeds"]:
                    result = output / path.stem / f"{split}-{mode}-{seed}.json"
                    command = [sys.executable, str(ROOT / "sweep.py"), "--manifest", str(path),
                               "--mode", mode, "--split", split, "--seed", str(seed)]
                    yield command + ["--output", str(result)]
                    if allow_unsafe_asymmetric:
                        for case in manifest["cases"]:
                            if case["split"] == split and case["shape"][6] > case["shape"][5]:
                                filename = f"{split}-{mode}-{seed}-{case['id']}.json"
                                isolated = output / path.stem / "unsafe-asymmetric" / filename
                                yield command + ["--output", str(isolated), "--case-id", case["id"],
                                                 "--allow-unsafe-asymmetric"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-unsafe-asymmetric", action="store_true",
                        help="Run Dv > D cases separately in a fresh process per case")
    args = parser.parse_args()
    failed = False
    for command in jobs(args.output, args.allow_unsafe_asymmetric):
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            result = subprocess.run(command, check=False)
            if result.returncode:
                if "--allow-unsafe-asymmetric" not in command:
                    raise SystemExit(result.returncode)
                print(f"Isolated case exited {result.returncode}: {command[command.index('--case-id') + 1]}", flush=True)
                failed = True
    if failed:
        raise SystemExit(1)
