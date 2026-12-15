"""Fail closed on ABI, architecture, HF digest, and source mismatches."""

import base64
import hashlib
import json

import pytest

import check_ptx as audit

HEADER = ".version 9.0\n.target sm_121\n.address_size 64\n"
ENTRY = ".visible .entry test(\n .param .u64 .ptr .align 1 test_param_0\n) { ret; }\n"
MODULE = HEADER + ENTRY


def test_signature():
    assert audit.signatures(MODULE) == {"test": 1}


@pytest.mark.parametrize(
    "text",
    (
        MODULE.replace("9.0", "8.9"),
        MODULE.replace("sm_121", "sm_120"),
        MODULE.replace("size 64", "size 32"),
        MODULE + ENTRY,
        MODULE.replace(".u64", ".u32"),
        MODULE.replace("test_param_0", "test_param_1"),
        MODULE.replace(".visible ", ""),
        MODULE + ".target sm_121\n",
    ),
)
def test_bad_abi(text):
    with pytest.raises(ValueError):
        audit.signatures(text)


def test_build_mismatch(tmp_path):
    root = tmp_path / audit.BINARY
    target = root / "build/torch-cuda"
    src = root / "source"
    target.mkdir(parents=True)
    src.mkdir()
    for folder in (target, src):
        (folder / "device.ptx").write_text(MODULE)
    raw = MODULE.encode()
    digest = base64.b64encode(hashlib.sha256(raw).digest()).decode()
    info = {
        "name": root.name,
        "backend": {"type": "cuda", "archs": ["12.1"]},
        "digest": {"algorithm": "sha256", "files": {"device.ptx": digest}},
    }
    meta = target / "metadata.json"
    meta.write_text(json.dumps(info))
    audit.verify_build(root, src)
    (src / "device.ptx").write_bytes(raw + b"// changed")
    with pytest.raises(ValueError, match="Stale"):
        audit.verify_build(root, src)
    (target / "device.ptx").write_bytes(raw + b"// changed")
    with pytest.raises(ValueError, match="digest"):
        audit.verify_build(root, src)
    info["backend"]["archs"] = ["12.0"]
    meta.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="target"):
        audit.verify_build(root, src)


def test_public_api():
    meta = {"id": "example", "digest": {"files": {"symbols.json": "hash"}}}
    symbol = {"name": "prepare_binary_draft", "kind": "function", "signature": {}}
    other = dict(symbol, name="prepare_block_linear")
    vec = dict(symbol, name="prepare_mtp_projection")
    data = {"schema_version": 1, "module": "example", "functions": [symbol, other, vec]}
    audit.verify_api(audit.BINARY, meta, data)
    with pytest.raises(ValueError, match="manifest"):
        audit.verify_api(audit.BINARY, meta, dict(data, module="other"))
    for exports in (
        [],
        [symbol],
        [other],
        [symbol, other],
        [symbol, vec],
        [other, vec],
        [dict(symbol, signature=None), other, vec],
        [dict(symbol, kind="class"), other, vec],
    ):
        with pytest.raises(ValueError, match="Missing HF exports"):
            audit.verify_api(audit.BINARY, meta, dict(data, functions=exports))
