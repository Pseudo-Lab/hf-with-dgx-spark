"""Private MTP confidence pilot. Compare identical target graphs with only proposal changed."""

import importlib
import json
import sys
from pathlib import Path
from types import MethodType

import torch
from transformers import AutoTokenizer

import dash_run as dash
import evidence as ev
import public_suite
import record as r
import study


def longer(branch, threshold):
    def propose(self, take, room, continuation=()):
        if continuation or self.depth != 7 or self.width != 16:
            raise ValueError("plain MTP7 with 16-position verification required")
        self.copied = 0
        budget = min(self.depth, room - 1)
        product = 1.0
        for i in range(budget):
            confidence = self.predict(take)
            self.guesses[i : i + 1].copy_(self.last)
            product *= confidence.item()
            if i == 6 and room >= 16 and threshold <= product <= 1.0:
                for j in range(7, 15):
                    self.predict(0)
                    self.guesses[j : j + 1].copy_(self.last)
                return self.guesses[:15], 15
            keep = branch(product, i + 1, budget, depth=self.depth)
            if keep is not None:
                return self.guesses[:keep], i + 1
            take = 0
        raise ValueError("no room")

    return propose


def events(runner):
    return [
        list(v)
        for v in zip(runner.drafted, runner.checked, runner.accepted, strict=True)
    ]


@torch.inference_mode()
def main(profile, root, priv, out, raw, dest):
    r.setup()
    packed = profile == "ring-mid"
    reference = ev.read(
        out / "parity-model/ring-mid.json" if packed else raw / "reference.json"
    )["traces"]
    api, rust, att, rms = dash.modules()
    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    if packed:
        model = api.load_cache(root, priv / "ring-mid.safetensors")
        api.prepare_(model, rust_w3=True)
    else:
        model = api.load_lossless(root, dense="extended")
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    draft = api.load_mtp(
        root,
        depth=7,
        adaptive=True,
        binary=rust,
        projection_bits=(8, 4),
        wide_suffix=True,
    )
    decoder = api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        capacity=2048,
        accelerated=True,
        draft=draft,
        screen_head=not packed,
        screen_bits=5 if packed else 4,
        retain_prefill=True,
        rust_gate_kv=True,
        rust_delta=True,
        rust_ple=True,
        rust_int8=packed,
    )
    inputs = r.inputs(tok)
    for i, (tag, kind, text) in enumerate(
        public_suite.standard_inputs(out / "gpuwerk-bench.txt", 1)
    ):
        if i in (0, 4, 8, 10):
            encoded = tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda")
            inputs[kind + "-" + tag] = encoded
    print("starting", profile, list(inputs), flush=True)
    data = {"profile": profile, "proof": {}, "measure": [], "proof_events": {}}
    with decoder as runner:
        branch = importlib.import_module(api.__name__ + ".draft").branch
        p = runner.predictor
        modes = {
            "A": p.propose,
            "B": MethodType(longer(branch, 0.75), p),
            "C": MethodType(longer(branch, 0.98), p),
        }
        for mode, func in modes.items():
            p.propose = func
            proofs = {}
            for name, x in inputs.items():
                proofs[name] = r.trace_runner(runner, x)
                data["proof_events"].setdefault(mode, {})[name] = events(runner)
                expected = reference.get(name)
                if expected is not None:
                    study.equal(proofs[name], expected, "original " + name)
                if mode != "A":
                    study.equal(proofs[name], data["proof"][name], "target " + name)
            if mode == "A":
                data["proof"] = proofs
            print("proofs", profile, mode, "match", flush=True)
        for rep, order in enumerate(("ABCCBA", "BCAACB")):
            for name, x in inputs.items():
                for mode in order:
                    p.propose = modes[mode]
                    ids, row = r.stream_runner(runner, x, r.STEPS)
                    study.equal(ids, data["proof"][name]["output"], "timed " + name)
                    e = events(runner)
                    row.update(mode=mode, prompt=name, rep=rep, events=e)
                    print(
                        profile,
                        name,
                        rep,
                        mode,
                        round(row["decode_tok_s"], 2),
                        len(e),
                        sum(k == 15 for _, k, _ in e),
                        flush=True,
                    )
                    data["measure"].append(row)
                dest.with_suffix(".tmp").write_text(json.dumps(data))
        dest.with_suffix(".tmp").replace(dest)
    print("complete", profile, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *map(Path, sys.argv[2:]))
