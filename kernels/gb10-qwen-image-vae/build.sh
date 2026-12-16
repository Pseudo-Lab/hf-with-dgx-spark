#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

kernel-builder check-config .
variant_id="$(python - <<'PY'
from hashlib import sha256
from pathlib import Path

digest = sha256(Path("build.toml").read_bytes())
for path in sorted(Path("torch-ext").rglob("*.py")):
    if path.name != "_ops.py":
        digest.update(path.read_bytes())
print(digest.hexdigest()[:10])
PY
)"
kernel-builder create-pyproject --force --unique-id "$variant_id" .
python setup.py build_kernel --backends=cuda
kernel-builder hash .
kernel-builder check-builds .
