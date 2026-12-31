"""Hash an internal safetensors cache without depending on the map's key order."""

import hashlib
import json


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def shared_weights(path):
    """Check every cache byte, normalizing only safetensors metadata key order."""
    with path.open("rb") as f:
        prefix = f.read(8)
        n = int.from_bytes(prefix, "little")
        require(0 < n < 2**20, "Unexpected header length")
        header = f.read(n)
        values = json.loads(header)["__metadata__"]
        require(set(values) == {"layout", "format"}, "Unexpected cache metadata")

        def encoded(sort):
            text = json.dumps(values, sort_keys=sort, separators=(",", ":"))
            return b'{"__metadata__":' + text.encode() + b","

        actual = encoded(False)
        require(header.startswith(actual), "Unexpected cache header")
        expected = encoded(True)
        h = hashlib.sha256(prefix + expected + header[len(actual) :])
        return hashlib.file_digest(f, lambda: h).hexdigest()
