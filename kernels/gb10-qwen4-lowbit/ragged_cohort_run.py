"""Paired 8-user mixed-length prompt and generation timings on Qwen 4."""

import argparse
from collections import Counter
from importlib import import_module
from pathlib import Path
from time import perf_counter_ns

import dgpp_http_run as base
import evidence as ev
import ragged_cohort_check as check
import torch


def serial(api, att, rms, model, tok, x, strings, d, old):
    for key, (text, n, digest) in check.EXTRA.items():
        strings[key] = text
        prompt = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            enable_thinking=False,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        ev.check(
            prompt.input_ids.shape == (1, n)
            and ev.fingerprint(prompt.input_ids[0].tolist()) == digest,
            "Different Korean prompt",
        )
        x[key] = prompt.to("cuda")
    cfg = d["config"]
    # Before loading the MTP draft, generate independently with the final
    # weights. Do not use the grouped runner to define the expected outputs.
    common = base.previous.common
    with (
        api.decoder(
            model,
            att,
            rms=rms,
            router=True,
            accelerated=True,
            capacity=cfg["capacity"],
            retain_prefill=True,
            draft=None,
            **cfg["settings"],
        ) as runner,
        common.nonstop(runner),
    ):
        ev.check(runner.head is None, "Expected every vocabulary logit")
        d["serial"] = {}
        for key in check.REQUESTS:
            d["serial"][key] = common.solo(runner, tok, key, x[key], spec=check)
            print("independent", key, d["serial"][key]["eos"][:1], flush=True)
    check.serial_check(d["serial"], old)
    torch.manual_seed(42)


def collect(worker, runner, tok, x, strings, d, old):
    front = import_module(type(worker).__module__).front
    bindings = {}
    for mode in check.MODES:
        width, projection = check.plan(d["profile"], mode)
        worker.set_prefill_group(width, projections=projection)
        # All four qualified configurations belong to this worker and
        # CUDA stream. Keep qualification outside the alternating clocks.
        bindings[mode] = worker._prompt_plan
        for idx in (0, 1):
            keys = check.http.keys(idx)
            inputs = [x[k].input_ids.clone() for k in keys]
            with front.observe() as calls:
                rows = list(worker._prefill(inputs))
            seen = dict(
                Counter(k for k in calls if k in (*check.prompts.JOBS, "prompt_rows"))
            )
            ev.check(
                seen == check.jobs(mode), "Unexpected prompt dispatch " + str(seen)
            )
            worker._check_inputs(inputs, rows)
            del rows
            sample = base.previous.common.replay(worker, tok, x, keys, spec=check)
            for k, p in zip(keys, sample["proofs"], strict=True):
                ev.check(
                    ev.fingerprint(p) == ev.fingerprint(d["serial"][k]),
                    "Different generation for " + k,
                )
            d["checked"].append(
                {
                    "mode": mode,
                    "order": idx,
                    "calls": seen,
                    "proof": ev.fingerprint(sample),
                    "commits": sample["commits"],
                }
            )
            print("equal", mode, idx, seen, flush=True)
    control = check.verify_checks(d)
    d["prefill"] = []
    for mode, idx in check.PREFILL:
        worker._prompt_plan = bindings[mode]
        inputs = [x[k].input_ids.clone() for k in check.http.keys(idx)]
        torch.cuda.synchronize()
        start = perf_counter_ns()
        result = list(worker._prefill(inputs))
        torch.cuda.synchronize()
        ns = perf_counter_ns() - start
        del result
        d["prefill"].append({"mode": mode, "order": idx, "ns": ns})
    d["generate"] = []
    for mode, idx in check.ORDER:
        worker._prompt_plan = bindings[mode]
        sample = base.previous.measure(worker, x, check.http.keys(idx))
        d["generate"].append(dict(mode=mode, order=idx, **sample))
        print("model", mode, idx, round(sample["ns"] / 1e9, 4), flush=True)
    # HTTP streams must not expose text after a natural stopping token.
    if check.serial_check(d["serial"], old):
        for mode, idx in check.WARM + check.ORDER:
            worker._prompt_plan = bindings[mode]
            sample = base.request(worker, runner, tok, strings, idx)
            stats = check.http.response(sample, idx, control, requests=check.REQUESTS)
            d["requests"].append({"name": mode, "sample": sample})
            print("HTTP", mode, idx, round(stats["tps"], 3), flush=True)
    worker.set_prefill_group()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "private", "inputs", "folder", "peer"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--profile", choices=check.http.PROFILES, required=True)
    base.run(ap.parse_args(), suite=check, collect=collect, before_draft=serial)
