"""Compare the same signed Qwen4 weights in a 4-bit carrier and native lanes."""

import argparse
import gc
import hashlib
import json
from importlib import import_module
from pathlib import Path

import dash_run as dash
import evidence as ev
import holdout
import lane_model_check as check
import many_run
import nested_run as base
import record as r
import retrieval_check
import search_check
import study
import torch
import wiki_trace


def signed(mod, fit, bits, *, walsh=False, sign128=False):
    v = (
        torch.tensor(fit["grids"][str(bits)], dtype=torch.int32, device="cuda")
        .short()
        .view(torch.bfloat16)
    )
    if sign128:
        return mod.Encoder(v, walsh=walsh, sign128=True)
    return mod.Encoder(v, walsh=True) if walsh else mod.Encoder(v)


def walsh_table(book, grid):
    """Reconstruct both tag mirrors from Sylvester's recursion, not the encoder's index formula."""
    ev.check(torch.equal(book[::2], grid[::2]), "Changed Walsh base levels")
    h = torch.ones(1, 1, dtype=torch.int16)
    for _ in range(3):
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)))
    mask = (torch.stack((h, -h), dim=1) < 0).to(
        device=book.device, dtype=torch.uint8
    ) * 128
    mask = mask.repeat(len(book) // 16, 1, 1)
    actual = book[1::2].transpose(1, 2)
    ev.check(torch.equal(mask, actual), "Changed Walsh signs")
    mirrored = grid[::2].clone()
    mirrored[:, :, 1] ^= 128
    ev.check(torch.equal(mirrored, grid[1::2]), "Expected exact BF16 mirrors")


def parity_table(book, grid):
    """Reconstruct each eight-bit sign byte from its first seven signs."""
    ev.check(torch.equal(book[::2], grid[::2]), "Changed base levels")
    masks = []
    for index in range(64):
        # The even member starts positive. The odd member is its complement.
        low = index << 1
        high = (low.bit_count() & 1) << 7
        line = [128 if (low | high) & (1 << j) else 0 for j in range(8)]
        masks.append([line, [128 - v for v in line]])
    want = torch.tensor(masks, dtype=torch.uint8, device=book.device)
    ev.check(torch.equal(book[1::2].transpose(1, 2), want), "Changed sign parity")
    mirrored = grid[::2].clone()
    mirrored[:, :, 1] ^= 128
    ev.check(torch.equal(mirrored, grid[1::2]), "Expected exact BF16 mirrors")


def tag_pairs(words, start, count):
    """Use byte offsets, independently of the GPU's 32-bit funnel shifts."""
    ev.check(not start % 2 and not count % 2, "Unpaired lane check")
    data = words.view(torch.uint8).view(-1, 7)[start // 2 : (start + count) // 2].int()
    tail = data[:, 3]
    left = data[:, 0] | (data[:, 1] << 8) | (data[:, 2] << 16) | ((tail & 15) << 24)
    right = (tail >> 4) | (data[:, 4] << 4) | (data[:, 5] << 12) | (data[:, 6] << 20)
    return torch.stack([left, right], dim=1).flatten()


def packet_tags(words, start, count):
    """Independent base-84 integer division, outside recorded inference."""
    group, skip = divmod(start, 5)
    n = (skip + count + 4) // 5
    a = words.view(-1, 4)[group : group + n].long() & 0xFFFFFFFF
    values = []
    for _ in range(5):
        row = a.remainder(84)
        values.append(
            row[:, 0] | (row[:, 1] << 7) | (row[:, 2] << 14) | (row[:, 3] << 21)
        )
        a = torch.div(a, 84, rounding_mode="floor")
    return torch.stack(values, dim=1).flatten()[skip : skip + count].int()


def complete(panel, raw, encoded, *, walsh=False, sign128=False):
    """Compare every symbol and tag, after undoing the tile permutation."""
    n, m, k = encoded.validate()
    words = encoded.low
    if encoded.pairs:
        grid = panel.view(torch.int32).view(16, -1)
        if encoded.padded and encoded.bits == 2:
            grid = grid.repeat(1, 4)
        ev.check(torch.equal(encoded.table, grid.flatten()), "Changed pair table")
    else:
        if encoded.bits == 2:
            grid = panel.repeat(1, 2)
        else:
            grid = panel
        size = 128 if sign128 else 16
        book = encoded.table.view(torch.uint8).view(size, 2, 8).transpose(1, 2)
        grid = grid.view(torch.uint8).view(size, 8, 2)
        ev.check(
            encoded.walsh is walsh and encoded.sign128 is sign128,
            "Wrong decoder family",
        )
        if walsh:
            walsh_table(book, grid)
        elif sign128:
            parity_table(book, grid)
        else:
            ev.check(torch.equal(book, grid), "Different decoder table")
    width = k // 32
    rows = m // 16
    step = 4
    plane = n * m * k // 32
    passed = torch.ones((), device=raw.device, dtype=torch.bool)
    packet = getattr(encoded, "radix84", False)
    if packet:
        meta = words[2 * plane :].long() & 0xFFFFFFFF
        passed &= (meta < 84**5).all() & (meta[-4:] < 84 ** (plane % 5 or 5)).all()
        del meta
    for first in range(0, n, step):
        start = first * m * width
        count = step * m * width
        view = raw[first : first + step].view(step, rows, 2, 8, width // 2, 2, 4)
        expected = view.permute(0, 1, 4, 3, 6, 5, 2).reshape(count, 4)
        if encoded.padded:
            recovered = words.view(plane, 4)[start : start + count]
            passed &= (recovered == expected).all()
            continue
        low = words[: 2 * plane].view(plane, 2)[start : start + count]
        meta = words[encoded.bits * plane :]
        tags = (
            packet_tags(meta, start, count)
            if packet
            else tag_pairs(meta, start, count)
            if sign128
            else meta.view(torch.int16)[start : start + count].int()
        )
        high = (
            words[2 * plane + start : 2 * plane + start + count]
            if encoded.bits == 3
            else None
        )
        for j in range(4):
            if encoded.pairs:
                x = (low[:, j // 2] >> (16 * (j % 2))) & 65535
                if high is not None:
                    x |= ((high >> (8 * j)) & 255) << 16
                x |= ((tags >> (4 * j)) & 15) << 24
                passed &= (x == expected[:, j]).all()
                continue
            x = (low[:, j // 2] >> (2 * (j % 2))) & 0x33333333
            if high is not None:
                x = x | (((high >> j) & 0x11111111) << 2)
            span = 7 if sign128 else 4
            for i in range(span):
                x = x | (((tags >> (span * j + i)) & 1) << (4 * i + 3))
            passed &= (x == expected[:, j]).all()
    ev.check(passed.item(), "A packed value, tag or destination differs")


def selected(raw, i, op, m):
    slot = torch.arange(64, device=raw.device)
    expert = slot * 4 + (3 * i + op + 3) % 4
    row = (317 * expert + 71 * i + 127 * op + 211 * slot + 27) % m
    row = (row + (row % 128 == (29 * i + op * 13) % 128)) % m
    return raw[expert, row].cpu().view(torch.uint8).numpy().tobytes()


def prepare(
    root,
    mod,
    fit,
    bits,
    d,
    *,
    compact_only=False,
    pairs=None,
    walsh=False,
    sign128=False,
):
    ev.check(pairs is None or not (walsh or sign128), "Choose a single table family")
    if pairs is None:
        enc = signed(mod, fit, bits, walsh=walsh, sign128=sign128)
        levels = enc.levels
        sample = fit["words"][str(bits)]
    else:
        levels = pairs
        enc = mod.Encoder(levels)
        ev.check(enc.bits == bits, "Wrong pair width")
        sample = fit["sets"][str(bits)]["words"]
    shards = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    bank = {
        tag: []
        for tag in check.modes(bits)
        if not compact_only or tag.startswith("packed")
    }
    buf = torch.empty(16 * 2**20, dtype=torch.uint8)
    d["matrices"] = []
    panel = hashlib.sha256()
    for i in range(40):
        for op, (side, (m, k)) in enumerate(check.SHAPES.items()):
            host, source = base.read(root, shards, i, side, m, k)
            x = host.cuda()
            del host
            start = r.clock()
            raw = enc.encode(x)
            ns = r.clock() - start
            del x
            panel.update(selected(raw, i, op, m))
            record = {
                "input": source,
                "layer": i,
                "side": side,
                "encode_ns": ns,
                "canonical": wiki_trace.digest(raw, buf),
                "stores": {},
            }
            for tag, weights in bank.items():
                start = r.clock()
                w = enc.pack(raw, padded=tag.startswith("wide"))
                elapsed = r.clock() - start
                complete(levels, raw, w, walsh=walsh, sign128=sign128)
                record["stores"][tag] = {
                    "ns": elapsed,
                    "bytes": w.low.nbytes,
                    "values": 256 * m * k,
                    "sha256": wiki_trace.digest(w.low, buf),
                }
                weights.append(w)
            d["matrices"].append(record)
            del raw
        if i % 5 == 4:
            print("encoded", bits, i + 1, torch.cuda.memory_allocated(), flush=True)
    d["sample"] = panel.hexdigest()
    ev.check(
        d["sample"] == sample,
        "CPU and GPU words differ on the fourth split",
    )
    return {k: list(zip(v[::2], v[1::2], strict=True)) for k, v in bank.items()}


def setup(args, spec, bits, *, refs=None, extra_sources=()):
    if refs is None:
        refs = check.references(args.inputs, True)
    _, base_panel, _, sha, fit, _ = refs
    path = args.private / "channel4.safetensors"
    ev.check(study.file_hash(path) == sha, "Wrong base checkpoint")
    d = r.named_environment(
        {
            n: retrieval_check.source(n)
            for n in sorted(spec.SOURCES.union(extra_sources))
        }
    )
    d.update(
        source=sha,
        panel=base_panel["verified"],
        inputs=holdout.INPUT_SHA,
        fit=fit["verified"],
        bits=bits,
        capacity=2048,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    packages = dash.modules()
    api = packages[0]
    nested = import_module(api.__name__ + ".nested")
    torch.cuda.reset_peak_memory_stats()
    model = api.load_cache(args.root, path)
    api.prepare_(model)
    return refs, packages, nested, model, d


@torch.inference_mode()
def run(a):
    r.setup()
    bits = a.bits
    dest = a.folder / f"model{bits}.json"
    pending = dest.with_suffix(".pending")
    a.folder.mkdir(exist_ok=True, parents=True)
    ev.check(not dest.exists() and not pending.exists(), "Choose a new directory")
    refs, packages, nested, model, d = setup(a, check, bits)
    tok, work = many_run.inputs(a.root, refs[1], check.INDICES)
    cases = list(holdout.questions(r.q))
    d.update(order=check.order(bits), passes=[])
    start = r.clock()
    banks = prepare(a.root, nested.lane_tables, refs[4], bits, d)
    d["prepare_ns"] = r.clock() - start
    check.matrices(d, refs[-1])
    first = None
    for j, name in enumerate(d["order"]):
        gc.collect()
        torch.cuda.empty_cache()
        entry = base.evaluate(
            packages,
            nested,
            model,
            banks[name],
            name,
            first,
            tok,
            work,
            cases,
            j >= 2,
            spec=check,
        )
        if first is None:
            first = entry
        d["passes"].append(entry)
        print(
            "pass",
            j,
            name,
            entry["target_bytes"],
            [x["short"]["ns"] for x in entry["runs"]],
            flush=True,
        )
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    print("quality", check.audit(d, refs, True, bits)["quality"]["bf16"], flush=True)
    pending.rename(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "private", "inputs", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("--bits", type=int, choices=(2, 3), required=True)
    run(p.parse_args())
