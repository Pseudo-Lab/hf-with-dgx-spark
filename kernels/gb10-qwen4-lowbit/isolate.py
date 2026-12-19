"""Cross six independently switchable weight groups on fixed first-token inputs.

Only the first prediction is studied. Reuse the same final hidden vector for
both output heads. Retain every router, shared expert and all eight selections.
Nothing observed here is used by the weight packing or bit allocator.
"""

import argparse
import gc
import hashlib
import json
from collections import Counter
from pathlib import Path

import kernels
import torch
from transformers import AutoTokenizer

import accuracy
import evidence as ev
import record as r
import study

GROUPS = ("head", "ple", "gdn", "qsa", "hc", "experts")
CONTROL = {0: "lossless-plus", 34: "balanced", 47: "gamma", 63: "compact-fast"}


def parts(api, model):
    out = {}
    for name, module in model.named_modules():
        if name.endswith(".ngram_embedding"):
            key = 1
        elif isinstance(module, api.PackedLinear):
            if name == "lm_head":
                key = 0
            elif ".linear_attn." in name:
                key = 2
            elif ".self_attn." in name:
                key = 3
            elif ".input_mix_weight_" in name:
                key = 4
            else:
                raise ValueError(f"Unexpected projection {name}")
        else:
            continue
        out[name] = (key, module)
    ev.check(
        Counter(k for k, _ in out.values())
        == Counter({0: 1, 1: 1, 2: 90, 3: 20, 4: 162}),
        "Incomplete swap",
    )
    return out


def set_parts(model, options, mask):
    # The experts belong to the host model. Swap the other sets only between
    # decoder contexts. No live graph observes an address change.
    for name, (key, module) in options[0].items():
        choice = options[1][name][1] if mask & (1 << key) else module
        parent, _, slot = name.rpartition(".")
        setattr(model.get_submodule(parent), slot, choice)


@torch.inference_mode()
def first(model, examples, heads):
    saved = [[], []]
    for x, _ in examples:
        state = model.model(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            position_ids=torch.arange(x.size(1), device=x.device)[None, :],
            return_dict=True,
            use_cache=True,
        )[0][:, -1:, :]
        for i, head in enumerate(heads):
            logits = head(state)
            if logits.dtype != torch.bfloat16 or logits.shape != (1, 1, ev.V):
                raise RuntimeError("Unexpected output head")
            saved[i].append(logits.view(-1))
    return [torch.stack(values).float() for values in saved]


def pack_flags(flags):
    return "".join("1" if v else "0" for v in flags)


def score(examples, logits, ref, control):
    if not torch.isfinite(logits).all():
        raise ValueError("Invalid logits")
    free = logits.argmax(dim=-1).tolist()
    choice = (logits[:, 32:36].argmax(dim=-1) + 32).tolist()
    gold = [32 + "ABCD".index(label) for _, label in examples]
    if control is not None:
        for i, (x, y) in enumerate(zip(logits, control, strict=True)):
            if not (
                accuracy.checksum(x) == y["logits_sha256"]
                and free[i] == y["token_id"]
                and choice[i] == 32 + "ABCD".index(y["choice"])
                and (free[i] == gold[i]) == y["correct"]
                and (choice[i] == gold[i]) == y["choice_correct"]
            ):
                raise RuntimeError(f"Failed to reproduce original measurement at {i}")
    losses = [
        accuracy.divergence(a, b)[0]
        for a, b in zip(ref.split(32), logits.split(32), strict=True)
    ]
    return {
        "token_ids": free,
        "choices": "".join("ABCD"[v - 32] for v in choice),
        "correct": pack_flags(x == y for x, y in zip(free, gold, strict=True)),
        "choice_correct": pack_flags(x == y for x, y in zip(choice, gold, strict=True)),
        "mean_kl": sum(losses) / len(free),
        "logits_sha256": accuracy.checksum(logits),
    }


def execute(
    api, model, examples, options, expert_bit, data, target, controls, ref=None
):
    heads = [d["lm_head"][1] for d in options]
    rms = kernels.get_local_kernel(study.experiment.RMS / "build")
    for mask in range(expert_bit, expert_bit + 32, 2):
        key = str(mask)
        if mask and key in data["variants"] and str(mask + 1) in data["variants"]:
            continue
        set_parts(model, options, mask)
        with (
            torch.inference_mode(),
            api.decoder(model, study.experiment.kernel(), rms=rms, router=True),
        ):
            logits = first(model, examples, heads)
            if ref is None:
                ref = logits[0]
            for index, values in enumerate(logits, start=mask):
                metrics = score(examples, values, ref, controls.get(index))
                if str(index) in data["variants"]:
                    study.equal(
                        data["variants"][str(index)], metrics, "repeated control"
                    )
                data["variants"][str(index)] = metrics
                print(
                    index,
                    metrics["correct"].count("1"),
                    metrics["choice_correct"].count("1"),
                    round(metrics["mean_kl"], 4),
                    flush=True,
                )
        temp = target.with_suffix(".part")
        r.save(temp, data)
        temp.replace(target)
        del logits, values
    return ref


def measure(a):
    r.setup()
    api = kernels.get_local_kernel(r.HERE / "build")
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    data = study.environment(api)
    data["build"][study.experiment.RMS.name] = study.experiment.check_build(
        study.experiment.RMS
    )
    data["sources"]["isolate.py"] = hashlib.sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    data["groups"] = GROUPS
    data["variants"] = {}
    controls = {}
    for mask, name in CONTROL.items():
        path = a.records / (name + ".json")
        if name == "gamma" and not path.exists():
            continue
        obj = ev.read(path)
        ev.check(obj["profile"] == name and obj.get("verified"), "Unverified model")
        controls[mask] = obj["quality"]["kmmlu"]
    data["controls"] = {str(k): CONTROL[k] for k in controls}
    examples = [
        (r.q.encode(tok, p).input_ids, gold) for _, _, p, gold in r.q.questions()
    ]
    inputs = [accuracy.digest(x[0].tolist()) for x, _ in examples]
    for stored in controls.values():
        study.equal(inputs, [v["ids_sha256"] for v in stored], "prompts")
    data["inputs"] = study.signature(inputs)
    if a.out.exists():
        if not a.resume:
            raise ValueError(
                "Output exists. Use --resume only for the identical experiment"
            )
        prev = ev.read(a.out)
        for k in data:
            if k != "variants":
                study.equal(json.loads(json.dumps(data[k])), prev[k], k)
        data["variants"] = prev["variants"]

    def low():
        return api.interleave_(
            api.load_cache(a.root, a.private / "compact-fast.safetensors")
        )

    # Hold only the other table and projections; never keep both expert banks.
    changed = parts(api, low())
    gc.collect()
    torch.cuda.empty_cache()
    model = api.interleave_(api.load_lossless(a.root, dense="extended"))
    original = parts(api, model)
    options = (original, changed)
    ref = execute(api, model, examples, options, 0, data, a.out, controls)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    model = low()
    execute(api, model, examples, options, 32, data, a.out, controls, ref)
    ev.check(len(data["variants"]) == 64, "Incomplete design")
    data["verified"] = study.signature(data["variants"])
    r.save(a.out, data)
    print("verified", data["verified"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("private", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--resume", action="store_true")
    measure(parser.parse_args())
