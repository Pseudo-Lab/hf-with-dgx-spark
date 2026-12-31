"""Check the two FA4 files discussed in PR #2 without importing any Hub code."""

import argparse
import base64
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

HUB = "https://huggingface.co/kernels/kernels-community/flash-attn4/resolve"
MEASURED = "58c4304249110a304016ad2507259f9e63a3e752"
REBUILT = "5b43f33de6ddb7eb8f9da0fdbb451ded39420379"
MAIN = "28e1e06bff5a62f62d569cfc3a1045b2cb68fcff"
METADATA = {
    MEASURED: (2, "d00abc447a0a88b025b418b90c2d5b5361949288e5cc9446d7edb97a221f85e6"),
    REBUILT: (2, "098ce7c025fd80ad65c552dcd58cae8ebd102c7256cd987c7fbe0221b182fb7c"),
    MAIN: (1, "76dd9f95bc0e1e7273c3b84348fbcbdc5d8efa182720b5f06186f7f05161c365"),
}
FILES = {
    "interface.py": "5926ab3c6c9b134c2f1f72bab589c6ae576bff3d80ed34288c171dec3cfb8967",
    "flash_fwd.py": "0890827a8b1d6a6b6cf8aa0cb97db06330932bc77dbde5385bdc4377c42bc374",
}


def read(rev, name, folder):
    if folder is not None:
        return (folder / rev / name).read_bytes()
    with urlopen(f"{HUB}/{rev}/build/torch-cuda/{name}", timeout=30) as response:
        return response.read(1_000_000)


def check(folder):
    manifests = {}
    for rev, (version, expected) in METADATA.items():
        raw = read(rev, "metadata.json", folder)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError(f"{rev} metadata.json changed")
        meta = json.loads(raw)
        if meta["version"] != version or meta["digest"]["algorithm"] != "sha256":
            raise ValueError(f"{rev} unexpected build")
        manifest = manifests[rev] = meta["digest"]["files"]
        for name, target in FILES.items():
            digest = hashlib.sha256(read(rev, name, folder)).digest()
            if digest.hex() != target or digest != base64.b64decode(
                manifest[name], validate=True
            ):
                raise ValueError(f"{rev} {name} does not match")
        print(f"{rev} v{version} checked both files")
    old, new = manifests[MEASURED], manifests[REBUILT]
    changed = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
    if len(old) != 62 or len(new) != 62 or changed != ["_ops.py", "symbols.json"]:
        raise ValueError("unexpected v2 manifest delta")
    print("v2 manifests agree on 60/62 paths. Changed:", ", ".join(changed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", type=Path, help="read <directory>/<commit>/<file>")
    check(parser.parse_args().offline)
