"""Fail closed on ABI, architecture, HF digest, and source mismatches."""

import base64
import hashlib
import json
from pathlib import Path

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


def test_scan_control():
    args = [f".param .u64 .ptr .align 1 delta_scan_param_{i}" for i in range(9)]
    args.append(".param .u64 delta_scan_param_9")
    module = HEADER + ".visible .entry delta_scan(" + ", ".join(args) + ") { ret; }"
    assert audit.signatures(module) == {"delta_scan": 10}
    with pytest.raises(ValueError, match="integer control"):
        audit.signatures(
            module.replace(".u64 delta_scan", ".u64 .ptr .align 1 delta_scan")
        )
    with pytest.raises(ValueError, match="device pointer"):
        audit.signatures(module.replace(".ptr .align 1 ", "", 1))


@pytest.mark.parametrize("op", ["fma.rn.f32", "mul.rn.f32", "add.rn.f32", "bar.sync"])
def test_scan_instructions(op):
    path = audit.BASE / audit.ATTENTION / "torch-ext/gb10_qwen4_attention/device.ptx"
    text = path.read_text()
    audit.scan_ptx(text)
    with pytest.raises(ValueError, match="delta_scan"):
        audit.scan_ptx(text.replace(op, "nop"))


@pytest.mark.parametrize(
    "op",
    [
        "vote.sync.ballot",
        "m16n8k8",
        "ld.global.v4",
        "st.shared.v4",
        "ld.shared.v4",
        "fma.rn.f32",
    ],
)
def test_prefetch_instructions(op):
    path = audit.BASE / audit.ATTENTION / "torch-ext/gb10_qwen4_attention/device.ptx"
    text = path.read_text()
    audit.prefetch_ptx(text)
    with pytest.raises(ValueError, match="attend_prefetch"):
        audit.prefetch_ptx(text.replace(op, "nop"))


@pytest.mark.parametrize(
    "op", ["mma.sync", "bar.sync", "add.rn.f32", "vote.sync.ballot.b32", "ld.shared.v4"]
)
def test_empty_value_panels(op):
    path = audit.BASE / audit.ATTENTION / "torch-ext/gb10_qwen4_attention/device.ptx"
    text = path.read_text()
    begin = text.index(".visible .entry attend_sparse(")
    end = text.index("\n}", begin)
    revised = text[:begin] + text[begin:end].replace(op, "nop", 1) + text[end:]
    with pytest.raises(ValueError, match="attend_sparse"):
        audit.prefetch_ptx(revised)


@pytest.mark.parametrize(
    "op",
    [
        "fma.rn.f32",
        "sub.rn.f32",
        "bar.sync",
        "rsqrt.approx",
        "shfl.sync",
        "ld.global.v2",
    ],
)
def test_fused_prepare_instructions(op):
    path = audit.BASE / audit.ATTENTION / "torch-ext/gb10_qwen4_attention/device.ptx"
    text = path.read_text()
    audit.fused_prepare_ptx(text)
    with pytest.raises(ValueError, match="fused_delta_prepare"):
        audit.fused_prepare_ptx(text.replace(op, "nop"))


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
    leftover = target / "obsolete.py"
    leftover.touch()
    with pytest.raises(ValueError, match="Unexpected packaged files"):
        audit.verify_build(root, src)
    info["digest"]["files"][leftover.name] = base64.b64encode(
        hashlib.sha256(b"").digest()
    ).decode()
    meta.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="Unexpected packaged files"):
        audit.verify_build(root, src)
    del info["digest"]["files"][leftover.name]
    meta.write_text(json.dumps(info))
    leftover.unlink()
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


def test_card_and_benchmark(tmp_path):
    root = tmp_path / audit.RMS
    build = root / "build"
    for folder in root, build:
        (folder / "benchmarks").mkdir(parents=True)
        (folder / "benchmarks/benchmark.py").write_bytes(b"# test")
    repo = f"huggingface-KREW/{root.name}"
    (root / "build.toml").write_text(
        f'[general]\nversion = 1\n[general.hub]\nrepo-id = "{repo}"\n'
    )
    (root / "CARD.md").write_text("{{ repo_id }} v{{ version }}\n")
    card = build / "CARD.md"
    card.write_text(f"{repo} v1")
    audit.verify_extras(root)
    card.write_text(f"{repo} v2")
    with pytest.raises(ValueError, match="card"):
        audit.verify_extras(root)
    card.write_text(f"{repo} v1")
    old = build / "benchmarks/benchmark_old.py"
    old.touch()
    with pytest.raises(ValueError, match="benchmark"):
        audit.verify_extras(root)
    old.unlink()
    (build / "benchmarks/benchmark.py").write_bytes(b"# older test")
    with pytest.raises(ValueError, match="benchmark"):
        audit.verify_extras(root)


def test_projection_exchange():
    path = Path(audit.__file__).parent / "torch-ext/gb10_qwen4_lowbit/device.ptx"
    raw = path.read_text()
    entry = ".visible .entry gate_kv_d16("
    head, tail = raw.split(entry, 1)
    for old, new in (
        ("recv,send,16,31", "recv,send,8,31"),
        ("bits,0;", "bits,1;"),
        ("selp.b32 send", "selp.b32 stay"),
    ):
        bad = head + entry + tail.replace(old, new, 1)
        with pytest.raises(ValueError, match="Unexpected exchange"):
            audit.gate_kv_ptx(bad)


def test_shared_down_ptx():
    path = Path(audit.__file__).parent / "torch-ext/gb10_qwen4_lowbit/device.ptx"
    text = path.read_text()
    audit.shared_down_ptx(text)
    for d in (1, 2, 4, 8, 16):
        entry = f".visible .entry shared_down_d{d}("
        a, b = text.split(entry, 1)
        for old, changed in (
            ("fma.rn.f32 ", "fma.rn.ftz.f32 "),
            ("ld.global.v4.u32", "ld.global.v2.u32"),
            ("shfl.sync.bfly.b32", "shfl.sync.down.b32"),
        ):
            with pytest.raises(ValueError, match=f"shared_down_d{d}"):
                audit.shared_down_ptx(a + entry + b.replace(old, changed, 1))


def test_projection_fma():
    path = Path(audit.__file__).parent / "torch-ext/gb10_qwen4_lowbit/device.ptx"
    text = path.read_text()
    audit.gate_kv_ptx(text)
    for name, operation in (
        ("gate_kv_d1", "fma.rn.f32 "),
        ("gate_kv_d16", "fma.rn.f32.bf16 "),
    ):
        head, tail = text.split(".visible .entry " + name + "(", 1)
        bad = (
            head
            + ".visible .entry "
            + name
            + "("
            + tail.replace(operation, "mul.rn.f32 ", 1)
        )
        with pytest.raises(ValueError, match="Unexpected FMA"):
            audit.gate_kv_ptx(bad)


def test_state_sass():
    name = "batch_delta4_e8"
    body = f"Function : {name}\nFMUL FADD BAR.SYNC BAR.SYNC"
    audit.state_sass(body, name)
    for invalid in (
        body + " FFMA",
        body + " LDL",
        body + " STL",
        body[:-9],
        body.replace(name, "other"),
    ):
        with pytest.raises(ValueError, match=name):
            audit.state_sass(invalid, name)


def test_state_ptx():
    path = audit.BASE / audit.ATTENTION / "torch-ext/gb10_qwen4_attention/device.ptx"
    src = path.read_text()
    audit.state_ptx(src)
    for name in ("batch_delta16_e8", "batch_delta4_e8"):
        start = src.index(".visible .entry " + name + "(")
        left, right = src[:start], src[start:]
        for old, new in (
            ("bar.sync", " "),
            ("mul.rn.f32", "mul.rn.f32x2"),
            ("add.rn.f32", "fma.rn.f32"),
            ("redux.sync", " "),
        ):
            with pytest.raises(ValueError, match=name):
                audit.state_ptx(left + right.replace(old, new, 1))


def test_linked_shared_order():
    path = Path(audit.__file__).parent / "torch-ext/gb10_qwen4_lowbit/device.ptx"
    text = path.read_text()
    audit.linked_shared_ptx(text)
    for name, load in (
        ("linked_gate", "ld.global.v8.b32"),
        ("linked_down", "ld.global.v4.u32"),
    ):
        marker = f".visible .entry {name}("
        a, b = text.split(marker, 1)
        for old, new in (
            (load, "ld.global.b32"),
            ("fma.rn.f32.bf16 ", "fma.rn.ftz.f32.bf16 "),
            ("shfl.sync.bfly.b32", "shfl.sync.down.b32"),
            ("st.global.b16", "st.global.b32"),
        ):
            with pytest.raises(ValueError, match=name):
                audit.linked_shared_ptx(a + marker + b.replace(old, new, 1))
