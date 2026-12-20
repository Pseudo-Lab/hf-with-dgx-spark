"""Reassemble the two committed PTX files and compare executable sections.

Checks the offline sm_121 cubins, not the driver's private JIT output.
Uses CUDA 13.0.88, GNU readelf and Git. No model, driver or GPU needed.
"""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

import evidence as ev
import sign_decode_check as study

OLD = "3bf981fa662668e7acd5b0945170402cc561b9a3"
OLD_PTX = "af57f62cfa4b62c56d7dd5557f70adcf3ec7c9b0484eefed8fdd936fac8f8fa1"
BASE = "7f0cb797f4976c0cec28315611d28dcfcd0b26cd597909fa44a644c1d2341a8b"
TOKENS = {
    "sign128_23_token_down": "9092d4448679f00dab4a545ac3a2ddefbbb815883def29d477b4ed9f63a1eb32",
    "sign128_23_token_up": "8a462c9fdd3b5d1cd520318581630fe4759c11f39e5c769ea5ea242a0cd2c69a",
    "sign128_31_token_down": "ad303e2912ec754756a4cc2e99b64b027c90b25600113ccba0f6dcd22d5901b1",
    "sign128_31_token_up": "362ac5c6cf977bf9463a6ce8811a063b273acf93f725e507c1a670178ebc6efe",
}
SYMBOL = re.compile(r"\.text\.(\S+)\s+PROGBITS\s+[\da-f]+\s+([\da-f]+)\s+([\da-f]+) ")
TARGET = "kernels/gb10-qwen4-lowbit/torch-ext/gb10_qwen4_lowbit/device.ptx"
VERSION = "Cuda compilation tools, release 13.0, V13.0.88"
REPORT = ev.OUT.parent / "sign-decode/code.json"


def digest(x):
    return hashlib.sha256(x).hexdigest()


def image(rev, expected):
    data = subprocess.check_output(["git", "show", rev + ":" + TARGET], cwd=ev.ROOT)
    ev.check(digest(data) == expected, "Changed PTX")
    return data


def read_code(binary, headers):
    entries = {}
    for name, pos, length in SYMBOL.findall(headers):
        start = int(pos, 16)
        end = start + int(length, 16)
        ev.check(
            start < end <= len(binary) and name not in entries, "Invalid code section"
        )
        entries[name] = digest(binary[start:end])
    return entries


def assemble(data):
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)
        src = path / "device.ptx"
        dst = path / "device.cubin"
        src.write_bytes(data)
        subprocess.run(["ptxas", "--gpu-name", "sm_121", src, "-o", dst], check=True)
        headers = subprocess.check_output(
            ["readelf", "-WS", dst], text=True, stderr=subprocess.DEVNULL
        )
        return read_code(dst.read_bytes(), headers)


def compare(old, new):
    ev.check(
        set(new) == set(old) | set(TOKENS) and not set(old) & set(TOKENS),
        "Unexpected kernel list",
    )
    changed = [key for key in old if new[key] != old[key]]
    ev.check(not changed, f"Changed controls {changed}")
    return {
        "assembler": VERSION,
        "target": "sm_121",
        "controls": len(old),
        "common": ev.fingerprint(old),
        "changed": changed,
        "added": {k: new[k] for k in sorted(TOKENS)},
        "stream_alias": new["sign128_31_token_up"] == old["sign128_31_stream_up"],
    }


def verify(record):
    ev.check(
        record
        == {
            "assembler": VERSION,
            "target": "sm_121",
            "controls": 536,
            "common": BASE,
            "changed": [],
            "added": TOKENS,
            "stream_alias": True,
        },
        "Unexpected control code",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--git", action="store_true")
    p.add_argument("--assemble", action="store_true")
    p.add_argument("--write", type=Path)
    a = p.parse_args()
    if a.write and not a.assemble:
        p.error("--write requires --assemble")
    if a.git or a.assemble:
        prior = image(OLD, OLD_PTX)
        current = image(study.KERNEL, study.PTX)
    file = a.write or REPORT
    if a.assemble:
        ev.check(
            VERSION
            in subprocess.check_output(["ptxas", "--version"], text=True).splitlines(),
            "Use CUDA 13.0.88",
        )
        actual = compare(assemble(prior), assemble(current))
        verify(actual)
        if a.write:
            a.write.write_text(json.dumps(actual, indent=2) + "\n")
        ev.check(ev.read(file) == actual, "Stale executable fingerprints")
    verify(ev.read(file))
    print("536 unchanged .text sections, four single-row entries")


if __name__ == "__main__":
    main()
