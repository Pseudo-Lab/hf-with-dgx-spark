"""Run a packed or an independently restored Qwen4 exception model on GB10."""

import argparse
import gc
import hashlib
from contextlib import contextmanager
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import evidence as ev
import holdout
import lane_model_run as build
import many_run
import nested_run
import pair_model_check as base
import record as r
import repair_model_check as check
import study
import torch
import weight_repair_check as screen
import wiki_trace


def lanes(x):
    return x.reshape(len(x), -1, 4, 4, 2).transpose(2, 3).reshape(len(x), -1, 8)


def restore(codes, side, book, mod):
    """Decode markers using separate selector and tag bit extraction."""
    parts = []
    limit = side.shape[1]
    for chunk, bank in zip(codes.split(4), side.split(4), strict=True):
        plain = mod.reference(chunk, book, walsh=True, sign128=True)
        u = chunk.view(len(chunk), -1)
        tag = torch.zeros_like(u)
        for j in range(7):
            tag += ((u >> (4 * j + 3)) & 1) << j
        if limit == 320:
            flag = (u & 0x77777777) < 4
            positions = tag * 4 + (u & 3)
        else:
            flag = (u & 0x77777777) < 32
            positions = tag * 16 + (u & 7) + 8 * ((u >> 4) & 1)
        index = positions.masked_fill(~flag, 0).long()
        extra = bank.gather(1, index[:, :, None].expand(-1, -1, 8))
        decoded = torch.where(flag[:, :, None], extra, lanes(plain))
        parts.append(decoded.reshape(-1, 4, 4, 2).transpose(1, 2).reshape_as(plain))
    return torch.cat(parts)


def threshold(x, n):
    """Select by a floating cutoff then a prefix sum over equal values."""
    edge = x.topk(n, dim=1).values[:, -1:]
    larger = x > edge
    ties = x == edge
    return larger | (
        ties
        & (ties.int().cumsum(1, dtype=torch.int32) <= n - larger.sum(1, keepdim=True))
    )


def literal(x, raw, levels, mod, limit):
    """Independent conversion from BF16 and unmodified quantized words."""
    parts = []
    for chunk, truth in zip(raw.split(4), x.split(4), strict=True):
        plain = mod.reference(chunk, levels, walsh=True, sign128=True)
        if limit == 320:
            # Use lane-local differences, sequential FP32 addition.
            errors = (
                (truth.float() - plain.float()).square().reshape(len(truth), -1, 32)
            )
            score = None
            for offset in (0, 8, 16, 24):
                for j in range(2):
                    a = errors[:, :, offset + j : offset + j + 8 : 2]
                    score = a if score is None else score + a
            scores = score.reshape(len(truth), -1)
            q = chunk.reshape(len(truth), -1) & 0x77777777
            forced = q <= 3
            ev.check(bool((forced.sum(1) <= limit).all()), "Too many forced records")
            chosen = threshold(scores.masked_fill(forced, 1e6), limit)
            mask = chosen.reshape(-1, 1, 4, 1).expand(-1, 4, 4, 2).reshape_as(truth)
        else:
            count = 1335 if truth.size(2) == 2048 else 1119
            delta = (truth.float() - plain.float()).abs().view(len(truth), -1)
            mask = threshold(delta, count).view_as(truth)
        parts.append(torch.where(mask, truth, plain))
    return torch.cat(parts)


def metrics(x, raw, dst, book, mod):
    loss = torch.zeros(2, dtype=torch.float64, device=x.device)
    peak = torch.zeros(2, dtype=torch.float32, device=x.device)
    exact = torch.zeros(2, dtype=torch.int64, device=x.device)
    for chunk, truth, out in zip(raw.split(4), x.split(4), dst.split(4), strict=True):
        plain = mod.reference(chunk, book, walsh=True, sign128=True)
        for j, value in enumerate((plain, out)):
            gap = truth.float() - value.float()
            loss[j] += gap.double().square().sum()
            peak[j] = torch.maximum(peak[j], gap.abs().amax())
            exact[j] += (truth.view(torch.int16) == value.view(torch.int16)).sum()
    return {"loss": loss.tolist(), "peak": peak.tolist(), "exact": exact.tolist()}


def convert(root, api, nested, enc, model, d, limit, role, expected):
    mod = nested.lane_tables
    patcher = import_module(api.__name__ + ".exception_tables")
    exponent = import_module(api.__name__ + ".exponent")
    binding = exponent.qualify(enc.levels.device) if role == "literal" else None
    shards = ev.read(root / "model.safetensors.index.json")["weight_map"]
    buf = torch.empty(16 * 2**20, dtype=torch.uint8)

    def digest(t):
        return wiki_trace.digest(t, buf)

    d["matrices"] = []
    d["overrides"] = []
    panel = hashlib.sha256()
    control = []
    target = []
    for i, layer in enumerate(model.model.language_model.layers):
        expert = screen.choose(i)
        updown = []
        regular = []
        for op, (side, m, k) in enumerate(screen.GEOMETRY):
            cpu, input_sha = nested_run.read(root, shards, i, side, m, k)
            x = cpu.cuda()
            del cpu
            start = r.clock()
            raw = enc.encode(x)
            ns = r.clock() - start
            panel.update(build.selected(raw, i, op, m))
            timing = r.clock()
            canonical = enc.pack(raw)
            pack_ns = r.clock() - timing
            build.complete(enc.levels, raw, canonical, walsh=True, sign128=True)
            d["matrices"].append(
                {
                    "layer": i,
                    "input": input_sha,
                    "side": side,
                    "encode_ns": ns,
                    "canonical": digest(raw),
                    "stores": {
                        "packed3": {
                            "ns": pack_ns,
                            "bytes": canonical.low.nbytes,
                            "values": x.numel(),
                            "sha256": digest(canonical.low),
                        }
                    },
                }
            )
            selected = expected["sets"]["3"][i * 2 + op]
            study.equal(
                digest(raw[expert]),
                selected["words"],
                "CPU and GPU assignment disagree",
            )
            study.equal(
                digest(x[expert]),
                expected["samples"][i * 2 + op][-1],
                "Different expert sample",
            )
            timing = r.clock()
            if role == "literal":
                # Keep the first numerically independent path separate from
                # the packed marker builder. No table code is used at runtime.
                y = literal(x, raw, enc.levels, mod, limit)
                dst = exponent.Exponents(y, binding)
                physical = dst.nbytes
                more = {}
            else:
                words, values, pages = patcher.repairs(enc, raw, x, limit=limit)
                dst = patcher.pack(enc, words, values)
                physical = dst.low.nbytes + dst.table.nbytes
                view = replace(dst, low=dst.low[: canonical.low.numel()], exceptions=0)
                build.complete(enc.levels, words, view, walsh=True, sign128=True)
                sidebits = dst.low[canonical.low.numel() :]
                ev.check(
                    torch.equal(sidebits, values.view(torch.int32).flatten()),
                    "Wrong exception values",
                )
                y = restore(words, values, enc.levels, mod)
                collision = (
                    ((raw & 0x77777777) < (4 if limit == 320 else 32))
                    .view(256, -1)
                    .sum(1)
                )
                more = {
                    "collisions": int(collision.sum()),
                    "most": int(collision.max()),
                    "marked": digest(words),
                    "weights": digest(dst.low),
                }
                if limit == 2048:
                    test = selected["steps"][-1]["pages"]
                    study.equal(
                        digest(pages[expert]),
                        test["side"],
                        "Changed serialized page table",
                    )
                    more.update(
                        pages=digest(pages),
                        page_bytes=pages.nbytes,
                        page_sample=digest(pages[expert]),
                    )
                del view, words, pages, values, sidebits, collision
                regular.append(canonical)
            elapsed = r.clock() - timing
            sample = digest(y[expert])
            if limit == 2048:
                study.equal(
                    sample,
                    selected["steps"][-1]["pages"]["sha256"],
                    "Different BF16 page result",
                )
            row = {
                "layer": i,
                "side": side,
                "ns": elapsed,
                "resident": physical,
                "sample": sample,
                "restored": digest(y),
                "sample_words": digest(raw[expert]),
                **more,
            }
            if role != "literal":
                row.update(metrics(x, raw, y, enc.levels, mod))
            d["overrides"].append(row)
            updown.append(dst)
            del x, raw, y, dst, canonical
        if role == "literal":
            # Drop the old expert at each layer to bound resident memory.
            bank = layer.mlp.experts
            layer.mlp.experts = type(bank)(bank, *updown)
            del bank
        else:
            control.append(tuple(regular))
            target.append(tuple(updown))
        if i % 5 == 4:
            print(
                "converted",
                role,
                limit,
                i + 1,
                torch.cuda.memory_allocated(),
                flush=True,
            )
    d["sample"] = panel.hexdigest()
    return {"control": control, "patched": target}


@contextmanager
def independent_experts(api, model):
    """Use a separate, lossless BF16 format with direct top-eight products.

    Avoid grouped_mm's different accumulation order in this control only.
    Conversion already checked Exponents.restore against all BF16 words.
    Its qualification checks direct products against torch.bmm.
    """
    cls = type(model.model.language_model.layers[0].mlp.experts)
    ex = import_module(api.__name__ + ".exponent").Exponents
    project = ex.project

    def traced(self, x, ids, *, mapped=None):
        result = project(self, x, ids, mapped=mapped)
        api.front._hit("literal_" + self.suffix)
        return result

    def forward(self, hidden_states, top_k_index, top_k_weights):
        ev.check(
            self._signature() == self._storage and not self.training,
            "Expert state changed",
        )
        values = []
        for x, ids, gates in zip(
            hidden_states.split(128),
            top_k_index.split(128),
            top_k_weights.split(128),
            strict=True,
        ):
            up = self.up.project(x, ids)
            gate, value = up.chunk(2, dim=-1)
            out = self.down.project(self.act_fn(gate) * value, ids)
            values.append((out.view(-1, 8, 2048) * gates.unsqueeze(-1)).sum(1))
        return torch.cat(values)

    with patch.object(ex, "project", traced), patch.object(cls, "forward", forward):
        yield


def stamp(events):
    return base.prompt.stamp(
        [v for v in events if v.startswith(("literal_", "sign128_", "lane"))]
    )


def measure(api, worker, tok, work, cases, mode, capture, width, passes, limit):
    fixed = r.inputs(tok)
    entry = {
        "mode": mode,
        "bytes": width,
        "decode": stamp(capture),
        "prefill": {},
        "traces": {},
        "runs": [],
    }
    for k, x in fixed.items():
        with api.front.observe() as events:
            entry["traces"][k] = r.trace_runner(worker, x)
        entry["prefill"][k] = stamp(events)
    print("calls", mode, entry["decode"], entry["prefill"], flush=True)
    check.projection(entry, limit)
    before = next((v for v in passes if v["mode"] == mode), None)
    if before:
        study.equal(entry["traces"], before["traces"], "Changed replay")
    if not before and mode in ("patched", "literal"):
        start = r.clock()
        answers = []
        for j in range(0, 450, 25):
            part = slice(j, j + 25)
            answers.extend(
                nested_run.proof(
                    worker, tok, work[part], cases, base.panel.INDICES[part]
                )
            )
            print(
                "checked",
                mode,
                len(answers),
                sum(v["result"]["correct"] for v in answers),
                (r.clock() - start) / 1e9,
                flush=True,
            )
        entry.update(answers=answers, validation_ns=r.clock() - start)
    worker.generate(fixed["short"].input_ids, 4, fixed=True)
    for _ in range(base.prompt.REPS):
        for seq in (("short", "code"), ("code", "short")):
            entry["runs"].append(
                {
                    k: nested_run.time_one(worker, fixed[k], entry["traces"][k])
                    for k in seq
                }
            )
    print(mode, base.prompt.metrics(entry["runs"])["both"], flush=True)
    return entry


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(parents=True, exist_ok=True)
    out = a.folder / f"{a.role}-{a.limit}.json"
    temp = out.with_suffix(".pending")
    ev.check(not out.exists() and not temp.exists(), "Pick new outputs")
    inputs = check.references(a.inputs, git=True)
    (refs, controls), screened = inputs
    _, modules, nested, model, d = build.setup(
        a, base, 3, refs=refs, extra_sources=check.EXTRA
    )
    api, _, att, rms = modules
    tok, work = many_run.inputs(a.root, refs[1], base.panel.INDICES)
    cases = list(holdout.questions(r.q))
    d.update(
        role=a.role,
        limit=a.limit,
        controls={k: v["verified"] for k, v in controls.items()},
        screening=screened["verified"],
        passes=[],
    )
    start = r.clock()
    levels = base.item(refs[4], 3, "cross128")["levels"]
    enc = build.signed(
        nested.lane_tables, {"grids": {"3": levels}}, 3, walsh=True, sign128=True
    )
    banks = convert(a.root, api, nested, enc, model, d, a.limit, a.role, screened)
    d["prepare_ns"] = r.clock() - start
    del enc
    check.conversion(d, inputs, git=False, preflight=True)
    for mode in check.ORDER[a.role]:
        gc.collect()
        torch.cuda.empty_cache()
        activation = (
            independent_experts(api, model)
            if mode == "literal"
            else nested.activate(
                model, banks["patched" if mode == "general" else mode], grouped=True
            )
        )
        with (
            activation,
            nested.lane_tables.single_route_tables(
                enabled=mode != "general",
                down_only=mode == "control",
            ),
            api.front.observe(graph_only=True) as launches,
            api.decoder(
                model,
                att,
                rms=rms,
                router=True,
                capacity=2048,
                accelerated=True,
                retain_prefill=True,
                rust_gate_kv=True,
                rust_delta=True,
            ) as worker,
        ):
            ev.check(
                worker.predictor is None and worker.head is None,
                "Expected full vocabulary",
            )
            width = sum(w.nbytes for w in model.state_dict().values())
            d["passes"].append(
                measure(
                    api,
                    worker,
                    tok,
                    work,
                    cases,
                    mode,
                    launches,
                    width,
                    d["passes"],
                    a.limit,
                )
            )
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    result = check.audit(d, inputs, git=True)
    r.save(temp, d)
    study.equal(
        ev.fingerprint(ev.read(temp)), ev.fingerprint(d), "Output did not round trip"
    )
    temp.rename(out)
    print("grade", result["quality"]["bf16"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "private", "inputs", "folder"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--limit", type=int, choices=(320, 2048), required=True)
    parser.add_argument("--role", choices=tuple(check.ORDER), required=True)
    run(parser.parse_args())
