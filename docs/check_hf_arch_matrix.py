"""Compile the same Rust router for several CUDA targets and check HF's GB10 selection."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "kernels/gb10-qwen4-lowbit/src/routes.rs"
PATCH = ROOT / "docs/kernels-cuda-target.diff"
RESULTS = ROOT / "reports/qwen4-gb10/gb10-01/hf-arch"
REVISIONS = {
    "0.19.1": "a7d7093ce2185dcc8da4c7dd11f7ed646f1f565f",
    "0.20.0.dev0": "668d09cb75f62ddd58ee01199b2d058562ac8bd1",
}
ARCH_MODULE = "62ab296bf7857e2f7756581758dc850f59b1319a8ad73e312ef09e0f8b9f5794"
ARCHS = (
    "90",
    "90a",
    "100",
    "100a",
    "100f",
    "120",
    "120a",
    "120f",
    "121",
    "121a",
    "121f",
)
TRIPLE = "nvptx64-nvidia-cuda"
MANIFEST = """[package]
name = "route_probe"
version = "0.1.0"
edition = "2021"
publish = false

[lib]
crate-type = ["cdylib"]
path = "device.rs"

[profile.release]
panic = "abort"
codegen-units = 1
"""

DEVICE = """#![no_std]
#![feature(abi_ptx, asm_experimental_arch, stdarch_nvptx)]
use core::arch::nvptx::trap;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe { trap() }
}

#[inline(always)]
unsafe fn ld<T: Copy>(p: *const T, i: u32) -> T {
    *p.add(i as usize)
}

mod routes;
"""


def require(x, message):
    if not x:
        raise RuntimeError(message)


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def label(arch, ptx):
    split = -2 if arch[-1] in "af" else -1
    return arch[:split] + "." + arch[split:] + ("+PTX" if ptx else "")


def build(source, dest):
    """Build both an ELF-only and an ELF-with-PTX CUDA fatbin, like the Oxide builder."""
    dest = dest.resolve()
    dest.mkdir(exist_ok=False)

    def run(*args, cpu=None):
        return subprocess.check_output(
            args,
            cwd=dest,
            env={
                **os.environ,
                "CARGO_TARGET_DIR": str(dest / "target"),
                "RUSTFLAGS": "-C target-feature=+ptx90 -C panic=abort"
                + (f" -C target-cpu=sm_{cpu}" if cpu else ""),
            },
            text=True,
        ).strip()

    shutil.copyfile(source, dest / "routes.rs")
    (dest / "device.rs").write_text(DEVICE)
    (dest / "Cargo.toml").write_text(MANIFEST)
    record = {
        "rustc": run("rustc", "-V"),
        "ptxas": run("ptxas", "--version").splitlines()[-2],
        "fatbinary": run("fatbinary", "--version").splitlines()[-2],
        "routes": sha(dest / "routes.rs"),
        "targets": {},
    }
    run("cargo", "generate-lockfile", "--offline")
    for arch in ARCHS:
        run(
            "cargo",
            "build",
            "--release",
            "--locked",
            "--offline",
            "--lib",
            "--target",
            TRIPLE,
            "-Zbuild-std=core",
            cpu=arch,
        )
        ptx = dest / f"sm_{arch}.ptx"
        shutil.copyfile(dest / "target" / TRIPLE / "release/route_probe.ptx", ptx)
        body = ptx.read_text()
        require(
            f".target sm_{arch}\n" in body and ".entry gather_many(" in body,
            "Changed target or kernel symbol",
        )
        cubin = ptx.with_suffix(".cubin")
        run("ptxas", f"-arch=sm_{arch}", ptx.name, "-o", cubin.name)
        for fallback in (False, True):
            key = label(arch, fallback)
            images = [f"--image3=kind=elf,sm={arch},file={cubin.name}"]
            if fallback:
                images.append(f"--image3=kind=ptx,sm={arch},file={ptx.name}")
            filename = key + ".fatbin"
            run("fatbinary", "--create=" + filename, *images)
            record["targets"][key] = sha(dest / filename)
        print("built", arch, flush=True)
    (dest / "manifest.json").write_text(json.dumps(record, indent=2) + "\n")


def inspect_images(file):
    """Keep cuobjdump's literal image names, including family PTX suffixes."""
    images = {}
    for kind in ("elf", "ptx"):
        output = subprocess.check_output(
            ["cuobjdump", "--list-" + kind, file.name],
            cwd=file.parent,
            stderr=subprocess.PIPE,
            text=True,
        )
        images[kind] = re.findall(
            r"\.sm_(\d+[af]?)\.(?:ptx|cubin)$", output, flags=re.MULTILINE
        )
    return images


def images(arch, with_ptx):
    # cuobjdump 13.0 lists the family ELF using its base SM number.
    return {"elf": [arch.removesuffix("f")], "ptx": [arch] if with_ptx else []}


def cases():
    """64 routes, with frequent experts and groups that need padding."""
    return [
        [
            255,
            0,
            1 + i % 3,
            5 + i % 9,
            16 + (i * 7) % 48,
            64 + (i * 23) % 64,
            128 + (i * 3) % 64,
            192 + (i * 11) % 63,
        ]
        for i in range(64)
    ]


MASKS = (None, 0, 0xAAAAAAAAAAAAAAAA, 0xC000010000000003)


def expected(mask):
    routed = {}
    for i, row in enumerate(cases()):
        if mask is None or mask & (1 << i):
            for j, expert in enumerate(row):
                routed.setdefault(expert, []).append(8 * i + j)
    result = [[-1] * 9 for _ in range(512)]
    for expert, slots in routed.items():
        for pos in range(0, len(slots), 8):
            chunk = slots[pos : pos + 8]
            result[chunk[0]][: len(chunk) + 1] = [expert, *chunk]
    return result


def compatible(name):
    """Ask both the existing runtime check and the proposed download check."""
    from kernels._internals.archs import (
        CudaCapabilityValidator,
        _check_arch_incompatibility,
    )
    from kernels._rust import Metadata

    md = Metadata.from_bytes(
        json.dumps(
            {
                "name": "route-probe",
                "id": "route_probe_cuda",
                "version": 1,
                "license": "Apache-2.0",
                "python-depends": [],
                "backend": {"type": "cuda", "archs": [name]},
            }
        ).encode()
    )
    try:
        _check_arch_incompatibility(md, "torch-cuda")
    except RuntimeError as exc:
        if "CUDA capability 12.1" not in str(exc):
            raise
        runtime = False
    else:
        runtime = True
    try:
        CudaCapabilityValidator("12.1").validate_metadata(
            metadata=md, variant="torch-cuda"
        )
    except ValueError as exc:
        if "CUDA capability 12.1" not in str(exc):
            raise
        preflight = False
    else:
        preflight = True
    return runtime, preflight


def probe(file):
    import ctypes

    import torch
    from cuda.bindings import driver as cu

    def ok(pair):
        status, *values = pair
        require(status == cu.CUresult.CUDA_SUCCESS, f"Unexpected CUDA status {status}")
        if values:
            return values[0]

    def launch(name, *buffers):
        kernel = ok(cu.cuModuleGetFunction(module, name))
        args = (ctypes.c_uint64 * len(buffers))(*(t.data_ptr() for t in buffers))
        pointers = (ctypes.c_void_p * len(args))(
            *(ctypes.addressof(args) + 8 * i for i in range(len(args)))
        )
        stream = cu.CUstream(torch.cuda.current_stream().cuda_stream)
        ok(
            cu.cuLaunchKernel(
                kernel, 512, 1, 1, 32, 1, 1, 0, stream, ctypes.addressof(pointers), 0
            )
        )
        torch.cuda.synchronize()

    labels = torch.tensor(cases(), device="cuda", dtype=torch.int64)
    status, module = cu.cuModuleLoadData(file.read_bytes())
    if status == cu.CUresult.CUDA_ERROR_NO_BINARY_FOR_GPU:
        return {"status": int(status), "outputs": []}
    ok((status,))
    outputs = []
    try:
        for mask in MASKS:
            out = torch.full((512, 9), -7, device="cuda", dtype=torch.int32)
            if mask is None:
                launch(b"gather_many", labels, out)
            else:
                signed = mask - (1 << 64) if mask & (1 << 63) else mask
                live = torch.tensor([signed], device="cuda", dtype=torch.int64)
                launch(b"gather_live", labels, out, live)
            cpu = out.cpu()
            require(cpu.tolist() == expected(mask), "Different route jobs")
            outputs.append(hashlib.sha256(cpu.numpy().tobytes()).hexdigest())
    finally:
        ok(cu.cuModuleUnload(module))
    return {"status": int(status), "outputs": outputs}


def fingerprint(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def commit(folder):
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=folder, text=True
    ).strip()


def device(folder):
    import torch
    from cuda.bindings import driver as cu

    import kernels

    require(
        os.environ.get("CUDA_MODULE_LOADING") == "EAGER",
        "Set CUDA_MODULE_LOADING=EAGER",
    )
    require(torch.cuda.get_device_capability() == (12, 1), "Use the GB10")
    torch.cuda.init()
    torch.empty(1, device="cuda")
    info = json.loads((folder / "manifest.json").read_text())
    driver_status, version = cu.cuDriverGetVersion()
    require(driver_status == cu.CUresult.CUDA_SUCCESS, "No CUDA driver")
    from kernels._internals import archs

    client = Path(archs.__file__).resolve()
    require(sha(client) == ARCH_MODULE, "Use the reviewed HF target patch")
    info.update(
        head=commit(ROOT),
        probe=sha(Path(__file__)),
        patch=sha(PATCH),
        hf_commit=commit(client.parent),
        hf_archs=sha(client),
        torch=str(torch.__version__),
        kernels=str(kernels.__version__),
        driver=version,
        device=torch.cuda.get_device_name(),
        results={},
    )
    for arch in ARCHS:
        for with_ptx in (False, True):
            key = label(arch, with_ptx)
            file = folder / (key + ".fatbin")
            require(sha(file) == info["targets"][key], "Changed local fatbin")
            inspected = inspect_images(file)
            require(inspected == images(arch, with_ptx), "Unexpected image targets")
            runtime, preflight = compatible(key)
            evidence = probe(file)
            info["results"][key] = dict(
                evidence, images=inspected, runtime=runtime, preflight=preflight
            )
            print(
                key,
                runtime,
                preflight,
                evidence["status"],
                len(evidence["outputs"]),
                flush=True,
            )
    info["verified"] = fingerprint(info)
    return info


def validate(record, git=False):
    import struct

    require(
        record["verified"]
        == fingerprint({k: v for k, v in record.items() if k != "verified"})
        and re.fullmatch("[a-f0-9]{40}", record["head"])
        and record["kernels"] in REVISIONS
        and REVISIONS[record["kernels"]] == record["hf_commit"]
        and record["hf_archs"] == ARCH_MODULE
        and record["device"] == "NVIDIA GB10"
        and type(record["driver"]) is int
        and record["driver"] >= 13000
        and all(
            re.fullmatch("[a-f0-9]{64}", s)
            for s in [
                record["probe"],
                record["patch"],
                record["routes"],
                *record["targets"].values(),
            ]
        ),
        "Changed inputs, device or result digest",
    )
    if git:
        for key, src in (
            ("routes", SOURCE),
            ("patch", PATCH),
            ("probe", Path(__file__).resolve()),
        ):
            raw = subprocess.check_output(
                ["git", "show", record["head"] + ":" + str(src.relative_to(ROOT))],
                cwd=ROOT,
            )
            require(
                hashlib.sha256(raw).hexdigest() == record[key],
                f"Changed source at {key}",
            )
    binaries = {label(a, b): images(a, b) for a in ARCHS for b in (False, True)}
    keys = binaries.keys()
    require(
        keys == record["targets"].keys() == record["results"].keys(),
        "Missing architecture",
    )
    gold = [
        hashlib.sha256(
            b"".join(struct.pack("<9i", *row) for row in expected(mask))
        ).hexdigest()
        for mask in MASKS
    ]
    for name, result in record["results"].items():
        allowed = result["status"] == 0
        require(
            type(result["status"]) is int
            and result["status"] in (0, 209)
            and result["images"] == binaries[name]
            and result["outputs"] == (gold if allowed else [])
            and result["runtime"] is allowed
            and result["preflight"] is allowed,
            f"Loader, preflight, device or CPU output mismatch for {name}",
        )


def verify_pair(source, git):
    runs = [json.loads((source / (ver + ".json")).read_text()) for ver in REVISIONS]
    for run, ver in zip(runs, REVISIONS, strict=True):
        require(run["kernels"] == ver, "Wrong record version")
        validate(run, git)

    def common(run):
        return {
            k: v
            for k, v in run.items()
            if k not in ("kernels", "hf_commit", "verified")
        }

    require(common(runs[0]) == common(runs[1]), "Different device, fatbins or outcomes")
    result = runs[0]["results"]
    good = [s for s, v in result.items() if v["runtime"]]
    require(0 < len(good) < len(result), "Missing positive or negative controls")
    print(len(good), "compatible per client", good)
    print(len(result) - len(good), "rejected per client")
    print(len(good) * len(MASKS) * len(runs) * 512 * 9, "int32 results checked")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, help="Compile and execute, then save a new record"
    )
    parser.add_argument("--records", type=Path, default=RESULTS)
    parser.add_argument("--git", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        verify_pair(args.records, args.git)
        return
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory() as root:
        folder = Path(root) / "arch-probe"
        build(SOURCE, folder)
        report = device(folder)
        with args.output.open("x") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")
        validate(report, args.git)


if __name__ == "__main__":
    main()
