"""The two measurement packages contain different files with the same names."""

import subprocess
import sys
from pathlib import Path


def test_standalone_tile_benchmark():
    # Use a new interpreter so earlier tests cannot resolve either collision.
    src = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            """from pathlib import Path
import tile_bench
import long_context
here = Path.cwd()
assert Path(tile_bench.summarize.__file__).resolve() == here / 'summarize.py'
assert Path(long_context.__file__).resolve() == here / 'long_context.py'
assert tile_bench.summarize.ATTN == here.parent / 'gb10-qwen4-attention'
assert tile_bench.study.experiment.ROOT == tile_bench.summarize.ATTN
""",
        ],
        cwd=src,
        check=True,
    )
