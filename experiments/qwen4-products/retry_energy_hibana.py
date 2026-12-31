"""Run the pinned Hibana energy study with its final metadata folder fix.

All model calls, output checks and meter intervals use the pinned study and
engine files. The folder is created only when extra_peer saves run.json after
the six measured requests.
"""

import runpy
import sys
from pathlib import Path


def main():
    args = sys.argv[1:]
    if not args or args[0] != "hibana":
        raise SystemExit("First argument must be hibana")
    try:
        index = args.index("--study")
        study = Path(args[index + 1]).resolve(strict=True)
        del args[index : index + 2]
        engine = Path(args[args.index("--engine") + 1]).resolve(strict=True)
    except (ValueError, IndexError, OSError) as error:
        raise SystemExit(
            "Pass --study and --engine with existing checkout paths"
        ) from error

    source = study / "experiments/qwen4-products/run_energy.py"
    if not source.is_file():
        raise SystemExit("Pinned study is missing run_energy.py")

    sys.path.insert(0, str(engine / "experiments/qwen4-products"))
    import run

    original_save = run.save

    def save_with_parent(path, record):
        path = Path(path)
        if path.name == "run.json" and path.parent.name == "hibana":
            path.parent.mkdir(parents=True, exist_ok=True)
        return original_save(path, record)

    run.save = save_with_parent
    sys.path.insert(0, str(source.parent))
    sys.argv = [str(source), *args]
    runpy.run_path(str(source), run_name="__main__")


if __name__ == "__main__":
    main()
