"""Cross the eight Walsh masks and eight initial scales on weight-only panels."""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import adaptive_run
import evidence as ev
import lane_fit
import walsh_grid_check as check


def header(inputs, cmd):
    def git(*args):
        return subprocess.check_output(["git", *args], text=True, cwd=ev.HERE).strip()

    ev.check(not git("status", "--porcelain", "--", "."), "Dirty source")
    return {
        "model": ev.REVISION,
        "revision": git("rev-parse", "HEAD"),
        "source": {k: adaptive_run.file_hash(ev.HERE / k) for k in check.SOURCES},
        "action": cmd,
        "inputs": inputs,
        "sets": {},
    }


def dump(folder, name, data):
    target = folder / (name + ".json")
    tmp = target.with_suffix(".pending")
    ev.check(not target.exists() and not tmp.exists(), "Choose a fresh output")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, target)


def store(path, levels):
    values = [v for row in levels for v in row]
    path.write_bytes(struct.pack(f"<{len(values)}H", *values))


def fit(a, folder, refs):
    prior, _, extended = refs
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        work = Path(tmp)
        files, meta = lane_fit.prepare(a.root, work)
        result = header(meta["inputs"], "fit")
        result["parent"] = extended["verified"]
        exe = work / "fit"
        subprocess.run(
            ["rustc", "--edition=2021", "-O", ev.HERE / "fit_lanes.rs", "-o", exe],
            check=True,
        )
        for b in ("2", "3"):
            start = work / ("start" + b)
            store(start, prior["grids"][b])

            def sweep(label, b=b, start=start):
                # Only the first two files reach the training process.
                text = adaptive_run.run_cmd(exe, "sweep", b, label, start, *files[:2])
                _, levels, _, trace = lane_fit.unpack(text)
                return label, {"levels": levels, "trace": trace}

            with ThreadPoolExecutor(max_workers=3) as pool:
                trials = dict(pool.map(sweep, check.LABELS))
            label, step = check.select(trials)
            item = {"trials": trials, "winner": label, "step": step}
            book = work / ("book" + b)
            store(book, trials[label]["levels"])
            for name, path in zip(("third", "last"), files[2:], strict=True):
                binary = work / (name + b)
                text = adaptive_run.run_cmd(exe, "replay", b, book, path, binary)
                item[name] = {
                    "rows": lane_fit.unpack(text)[0],
                    "words": adaptive_run.file_hash(binary),
                }
            result["sets"][b] = item
            print("selected", b, label, step, flush=True)
        result["verified"] = ev.fingerprint(result)
        summary = check.audit(result, refs, git=True)
        dump(folder, "fit", result)
        dump(folder, "summary", summary)


def digest(t):
    import torch

    return hashlib.sha256(
        t.detach().contiguous().view(torch.uint8).cpu().numpy()
    ).hexdigest()


def project(mod, enc, raw, levels, op):
    import torch

    import lane_model_run as lane

    # The held-out rows are not full experts. Repeat them to fill legal
    # projection shapes without adding any new weights or changing tags.
    m, k = check.GEOMETRY[op]
    data = raw.view(40, 5, -1)
    words = (data[:, :4] if op == "gate_up" else data[:, 4:]).flatten()
    count = 8 * m * k // 8
    tile = words.repeat((count + words.numel() - 1) // words.numel())[:count].view(
        8, m, k // 8
    )
    weights = mod.reference(tile, levels, walsh=True, sign128=True)
    ids = torch.arange(8, device=tile.device).roll(1).repeat(2, 1)
    # Dyadic inputs avoid dependence on changes in the random number generator.
    rows = 2 if k == 2048 else 16
    x = (
        ((torch.arange(rows * k, device=tile.device) * 37 % 127 - 63).float() / 64)
        .bfloat16()
        .view(rows, k)
    )
    vec = x.repeat_interleave(8, 0) if k == 2048 else x
    expected = torch.cat(
        [
            torch.bmm(weights[r], z.unsqueeze(-1)).squeeze(-1)
            for r, z in zip(ids, vec.split(8), strict=True)
        ]
    )
    ev.check(
        torch.isfinite(expected).all().item() and expected.count_nonzero().item() > 0,
        "Empty projection",
    )
    tests = {}
    for padded in (False, True):
        obj = enc.pack(tile, padded=padded)
        lane.complete(levels, tile, obj, walsh=True, sign128=True)
        for stream in (False,) if padded else (False, True):
            value = obj.project(x, ids, stream=stream)
            ev.check(
                torch.equal(expected.view(torch.int16), value.view(torch.int16)),
                "Different BF16 product",
            )
            label = "padded" if padded else "stream" if stream else "compact"
            tests[label] = {
                "bytes": obj.low.nbytes,
                "table": obj.table.nbytes,
                "packed": digest(obj.low),
                "result": digest(value),
            }
    return {
        "words": digest(tile),
        "reference": digest(expected),
        "elements": expected.numel(),
        "paths": tests,
    }


def gpu(a, folder, refs):
    from importlib import import_module

    import kernels
    import torch

    import record as r
    import study

    r.setup()
    fit = ev.read(folder / "fit.json")
    check.audit(fit, refs, git=True)
    package = a.kernel.resolve()
    build = study.experiment.check_build(package)
    ev.check(build["kernel"]["commit"] == check.KERNEL, "Use the pinned encoder")
    api = kernels.get_local_kernel(package / "build")
    mod = import_module(api.__name__ + ".lane_tables")
    with tempfile.TemporaryDirectory(dir=folder) as tmp, torch.inference_mode():
        files, meta = lane_fit.prepare(a.root, Path(tmp))
        d = header(meta["inputs"], "gpu")
        d.update(
            parent=fit["verified"],
            build=build,
            device=torch.cuda.get_device_name(0),
            torch=str(torch.__version__),
        )
        for b, item in fit["sets"].items():
            level = item["trials"][item["winner"]]["levels"]
            levels = (
                torch.tensor(level, device="cuda", dtype=torch.int32)
                .short()
                .view(torch.bfloat16)
            )
            enc = mod.Encoder(levels, walsh=True, sign128=True)
            d["sets"][b] = {}
            for name, f in zip(("third", "last"), files[2:], strict=True):
                panel = (
                    torch.frombuffer(bytearray(f.read_bytes()), dtype=torch.bfloat16)
                    .cuda()
                    .view(8, 1600, 512)
                )
                raw = enc.encode(panel)
                word = digest(raw)
                ev.check(word == item[name]["words"], "Different GPU assignment")
                d["sets"][b][name] = {
                    "words": word,
                    "elements": raw.numel(),
                    "projection": {
                        k: project(mod, enc, raw, levels, k) for k in check.GEOMETRY
                    },
                }
                print("matched", b, name, raw.numel(), flush=True)
        d["verified"] = ev.fingerprint(d)
        check.gpu(d, fit, git=True)
        dump(folder, "gpu", d)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument(
        "--kernel",
        type=Path,
        help="Run GPU verification with this built kernel instead of fitting",
    )
    a = p.parse_args()
    folder = a.inputs / "walsh-grid"
    folder.mkdir(parents=True, exist_ok=True)
    refs = check.references(a.inputs, git=True)
    (gpu if a.kernel else fit)(a, folder, refs)
