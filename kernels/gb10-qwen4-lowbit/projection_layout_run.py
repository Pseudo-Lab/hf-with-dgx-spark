"""Measure the same BF16 projections from different storage addresses on a GB10."""

import argparse
import hashlib
import json
from importlib import import_module
from pathlib import Path

import kernels
import torch
from torch.nn.functional import linear

from projection_layout import OFFSETS, WIDTHS, order, packed, triples, words


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def raw_bits(t):
    vals = t.reshape(-1).view(torch.int16).tolist()
    if any(v not in (0, 0x3F80) for v in vals):
        raise ValueError("expected positive zero or one")
    return [int(bool(x)) for x in vals]


@torch.inference_mode()
def collect(folder):
    lib = kernels.get_local_kernel(folder / "build")
    mod = import_module(lib.__name__ + ".qkv")
    dev = torch.device("cuda", torch.cuda.current_device())
    binding = mod.qualify(dev, projections=True)
    if torch.cuda.get_device_capability(dev) != (12, 1):
        raise RuntimeError("expected sm_121")
    (ptx,) = (folder / "build").rglob("device.ptx")
    out = {
        "ptx": digest(ptx),
        "gpu": torch.cuda.get_device_name(dev),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "inputs": digest(Path(__file__).with_name("projection_layout.py")),
        "run": digest(Path(__file__)),
        "records": {},
    }
    for (m, k), cols in triples():
        ref = [order(t, 16) for t in cols]
        x = torch.ones((8 * k + 8,), device=dev, dtype=torch.bfloat16)
        buf = x.new_empty(m * k + 8)
        if x.data_ptr() % 16 or buf.data_ptr() % 16:
            raise ValueError("unaligned base allocation")
        indices = torch.tensor(cols, dtype=torch.long, device=dev)
        triple = x.new_tensor([2.0**26, -(2.0**26), 1.0])
        ideal = x.new_tensor(ref).view(torch.int16)
        sequences = {}
        rows = []
        for wpos in OFFSETS:
            w = buf[wpos : wpos + m * k].view(m, k)
            w.zero_()
            w.scatter_(1, indices, triple.expand(m, 3))
            layer = mod.Projection(w.view(-1, 2048, k), binding)
            for apos in OFFSETS:
                data = x[apos : apos + 8 * k].view(8, k)
                direct = raw_bits(linear(data[:1], w))
                key = words(direct)
                sequences[key] = packed(direct)
                checks = []
                for enabled in (False, True):
                    with mod.narrow(dev, enabled):
                        for n in WIDTHS:
                            result = layer.linear(data[:n]).view(torch.int16)
                            checks.append((result != ideal).sum())
                rows.append([wpos, apos, key, torch.stack(checks).tolist()])
            del layer
        out["records"][str(m)] = {"sequences": sequences, "rows": rows}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, help="built gb10-qwen4-lowbit source checkout")
    ap.add_argument("record", type=Path)
    args = ap.parse_args()
    data = collect(args.folder.resolve())
    with args.record.open("x", encoding="utf-8") as fp:
        json.dump(data, fp, indent=1, sort_keys=True)
        fp.write("\n")
    print("Measured all projection address pairs")
