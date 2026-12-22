"""Check a locally compiled TVM module and its wheel without loading them."""

import argparse
import base64
import csv
import hashlib
import io
import json
import re
import subprocess
import tempfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "krew_oxide_gated"
VARIANT = "tvm-ffi01-cu130-aarch64-linux"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def inspect(so, tmp):
    lib = so.resolve()
    content = lib.read_bytes()
    dynamic = subprocess.check_output(["readelf", "-d", lib], text=True)
    require(
        "RPATH" not in dynamic
        and "RUNPATH" not in dynamic
        and "libtvm_ffi.so" in dynamic,
        "Unexpected library lookup",
    )
    require(
        not any(word in content for word in (b"/home/", b"/Users/", b"/tmp/")),
        "Embedded build path",
    )
    subprocess.run(
        ["cuobjdump", "--extract-elf", "all", lib],
        cwd=tmp,
        check=True,
        stdout=subprocess.PIPE,
    )
    images = list(tmp.glob("*.cubin"))
    require(
        len(images) == 1 and images[0].name.endswith(".sm_121.cubin"), "Wrong GPU image"
    )
    usage = subprocess.check_output(
        ["cuobjdump", "--dump-resource-usage", lib], text=True
    )
    require(
        usage.count("Function ") == 1
        and "Function norm:" in usage
        and "REG:24 STACK:0 SHARED:0 LOCAL:0" in usage,
        "Unexpected register or stack use",
    )
    return {
        "so": sha(content),
        "bytes": len(content),
        "cubin": sha(images[0].read_bytes()),
    }


def metadata(variant):
    path = variant / "metadata.json"
    m = json.loads(path.read_bytes())
    require(
        m["name"] == NAME.replace("_", "-")
        and m["version"] == 1
        and m["license"] == "Apache-2.0"
        and m["backend"] == {"type": "cuda", "archs": ["12.1"]}
        and m["build-layout"] == "files"
        and m["digest"]["algorithm"] == "sha256"
        and re.fullmatch("_krew_oxide_gated_cuda_[a-f0-9]{7}", m["id"]),
        "Unexpected variant",
    )
    files = m["digest"]["files"]
    lib = m["id"] + ".so"
    expected = {"__init__.py", "_ops.py", lib}
    require(
        set(files) == expected
        and {p.name for p in variant.iterdir()} == expected | {"metadata.json"},
        "Unexpected snapshot files",
    )
    for name in sorted(expected):
        p = variant / name
        require(p.is_file() and not p.is_symlink(), "Invalid file")
        digest = base64.b64encode(hashlib.sha256(p.read_bytes()).digest()).decode()
        require(digest == files[name], "Invalid file digest")
    require(
        (variant / "__init__.py").read_bytes()
        == (HERE / "tvm-ffi-ext" / NAME / "__init__.py").read_bytes()
        and lib in (variant / "_ops.py").read_text(),
        "Unexpected loader",
    )
    return variant / lib


def wheel_bytes(wheel):
    with zipfile.ZipFile(wheel) as z:
        names = z.namelist()
        require(len(names) == len(set(names)), "Duplicate wheel files")
        dist = NAME + "-0.1.0.dist-info/"
        libs = [
            item
            for item in names
            if re.fullmatch(NAME + "/_" + NAME + "_cuda_[a-f0-9]{7}\\.so", item)
        ]
        require(len(libs) == 1, "Unexpected wheel library")
        allowed = {
            dist + v
            for v in (
                "RECORD",
                "WHEEL",
                "METADATA",
                "top_level.txt",
                "licenses/LICENSE",
            )
        }
        require(
            set(names) == allowed | {NAME + "/__init__.py", NAME + "/_ops.py", libs[0]},
            "Unexpected wheel layout",
        )
        records = list(csv.reader(io.StringIO(z.read(dist + "RECORD").decode())))
        require(
            len(records) == len(names) and {row[0] for row in records} == set(names),
            "Incomplete RECORD",
        )
        for name, digest, size in records:
            if name == dist + "RECORD":
                require(digest == size == "", "Unexpected RECORD hash")
                continue
            content = z.read(name)
            encoded = (
                base64.urlsafe_b64encode(hashlib.sha256(content).digest())
                .rstrip(b"=")
                .decode()
            )
            require(
                digest == "sha256=" + encoded and size == str(len(content)),
                "Invalid RECORD",
            )
        require(
            z.read(NAME + "/__init__.py")
            == (HERE / "tvm-ffi-ext" / NAME / "__init__.py").read_bytes()
            and Path(libs[0]).name in z.read(NAME + "/_ops.py").decode(),
            "Wrong wheel loader",
        )
        meta = BytesParser().parsebytes(z.read(dist + "METADATA"))
        require(
            meta.get_all("Requires-Dist") == ["apache-tvm-ffi<0.2.0,>=0.1.9"],
            "Wrong TVM runtime requirement",
        )
        return z.read(libs[0])


def check(out):
    variant = out / "build" / VARIANT
    with tempfile.TemporaryDirectory() as work:
        t = Path(work)
        local = t / "local"
        packaged = t / "packaged"
        local.mkdir()
        packaged.mkdir()
        result = {"local": inspect(metadata(variant), local)}
        wheels = list((out / "wheel-src/dist").glob("*.whl"))
        require(len(wheels) == 1, "Build one wheel with BUILD_WHEEL=1")
        wheel = wheels[0]
        lib = packaged / "wheel.so"
        lib.write_bytes(wheel_bytes(wheel))
        result["installed_image"] = inspect(lib, packaged)
        require(
            result["local"]["cubin"] == result["installed_image"]["cubin"],
            "GPU code changed",
        )
        result["wheel"] = sha(wheel.read_bytes())
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    print(json.dumps(check(p.parse_args().directory), indent=2))
