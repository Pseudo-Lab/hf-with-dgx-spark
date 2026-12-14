"""Offline, one-request-at-a-time comparison in separate pinned environments."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path
from time import perf_counter_ns

HCOMMIT = "c572dd1b2a811ffab69172aa747e35649d409a8e"
HTARGET = "7d83fac3c8f038eebf69d6373e332853fb5001a7"
HDRAFT = "cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
VTARGET = "b5e5f103d0413640b83981af5b9cb932fd0e6d53"
VDRAFT = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"
VIMG = "vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286"
STOPS = (248044, 248046)
TAPS = "5509c884b65fa7b12868db143a758c9ba4d4b0eb"
TAP_FILES = {
    "model_executor/models/config.py": (
        "307e3633a8449cf0f401e976e3247a69504f9061be2eb7894b62b5af5e03848a",
        "b812c567c1f3249116138973d4cd546cfaf663c25222c2126ceb93e54d591742",
    ),
    "models/qwen4_exp/nvidia/model.py": (
        "7231086ca7f183da3806f30ffc9eb4f9e697c81e6471c206a715fcd2dd8a18cb",
        "0af3945513aaa92456d40eaa45e3d3810fe891a6661a539bf1d32984ecbab999",
    ),
}


def write(path, data):
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )


def digest(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()


def workload(root, source=None):
    from community import AutoTokenizer, encode, q

    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )

    def task(text, n):
        ids = encode(tok, text)
        return {"ids": ids, "ids_sha256": digest(ids), "n": n}

    inputs = {
        "cases": {k: task(v, 128) for k, v in q.b.PROMPTS.items()},
        "kmmlu": [task(text, 32) for _, _, text, _ in q.questions()],
        "checks": [task(text, 48) for _, text, _ in q.exercises()],
    }

    if source is not None:
        import public_suite as suite

        samples = []
        for tag, kind, text in suite.standard_inputs(source, 2):
            ids = tok.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
            )["input_ids"]
            samples.append(
                {
                    "tag": tag,
                    "kind": kind,
                    "input_sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "ids": ids,
                    "ids_sha256": digest(ids),
                    "n": 512,
                }
            )
        inputs["public"] = {
            "source": suite.SOURCE,
            "sha256": suite.BENCH_SHA,
            "samples": samples,
        }
    return inputs


def score(root, raw, source=None):
    import grading
    from community import AutoTokenizer, q

    tok = AutoTokenizer.from_pretrained(
        root / "tokenizer-compat", local_files_only=True
    )
    spec = workload(root, source)
    if raw["script_sha256"] != hashlib.sha256(Path(__file__).read_bytes()).hexdigest():
        raise ValueError("Engine driver changed")
    if source is not None:
        for a, b in zip(
            spec["public"]["samples"], raw["public"]["samples"], strict=True
        ):
            if len(a["ids"]) != b["prompt_tokens"] or any(
                a[k] != b[k] for k in ("kind", "tag", "input_sha256", "ids_sha256")
            ):
                raise ValueError("Public prompt changed")
    if raw["workload"] != digest(spec):
        raise ValueError("Workload changed")
    answers = raw.pop("answers")
    for k in ("kmmlu", "checks"):
        if [s["ids_sha256"] for s in spec[k]] != [s["ids_sha256"] for s in answers[k]]:
            raise ValueError("Unpaired prompt IDs")
    raw["scorer_sha256"] = hashlib.sha256(
        Path(grading.__file__).read_bytes()
    ).hexdigest()
    result = {"kmmlu": [], "checks": [], "answers": []}
    codes = {tok.encode(c, add_special_tokens=False)[0]: c for c in q.LETTERS}
    for (subject, row, _, gold), item in zip(
        q.questions(), answers["kmmlu"], strict=True
    ):
        ids = item["output"]
        letter = grading.leading(tok.decode(ids, skip_special_tokens=True))
        result["answers"].append(
            {
                "subject": subject,
                "row": row,
                "output": ids,
                "letter": letter,
                "correct": letter == gold,
                "eos": ids[-1] in STOPS,
            }
        )
        first = ids[0]
        token = codes.get(first, "other")
        result["kmmlu"].append(
            {
                "subject": subject,
                "row": row,
                "ids_sha256": item["ids_sha256"],
                "token_id": first,
                "token": token,
                "correct": token == gold,
            }
        )
    for (name, _, expected), item in zip(q.exercises(), answers["checks"], strict=True):
        ids = item["output"]
        text = tok.decode(ids, skip_special_tokens=True)
        eos = ids[-1] in STOPS
        result["checks"].append(
            {
                "task": name,
                "ids_sha256": item["ids_sha256"],
                "output": ids,
                "eos": eos,
                "correct": eos and q.exact_array(text, expected),
            }
        )
    print("quality", [(k, sum(r["correct"] for r in v)) for k, v in result.items()])
    raw["quality"] = result
    return raw


def hibana(depth, draft):
    import hibana
    import torch
    from hibana.cli import engine_parser, resolved_engine_env
    from hibana.engine.config import EngineConfig, install

    repo = Path(hibana.__file__).resolve().parents[1]

    def git(*opts):
        return subprocess.check_output(
            ["git", "-C", str(repo), *opts], text=True
        ).strip()

    if git("rev-parse", "HEAD") != HCOMMIT or git("status", "--porcelain", "-uno"):
        raise ValueError("Use a clean pinned Hibana checkout")
    if os.environ.get("HIBANA_PROFILE") != "exact":
        raise ValueError("Set HIBANA_PROFILE=exact")
    opts = [
        "--target",
        "qwen4",
        "--proposer",
        "dflash2",
        "--max-batch",
        "1",
        "--context-length",
        "8192",
        "--spec",
        str(depth),
        "--accept-default",
        "off",
    ]
    args = engine_parser().parse_args(opts)
    cfg = EngineConfig.from_env(resolved_engine_env(args))
    install(cfg)
    from hibana import target
    from hibana.cache.spec_budget import SpecConfig
    from hibana.engine.executor import Executor
    from hibana.engine.sampler import SamplingParams

    site = target.get("qwen4")
    if site.model_revision != HTARGET or depth and draft.name != HDRAFT:
        raise ValueError("Expected pinned NVFP4 and DFlash2")
    config = None
    if depth:
        config = SpecConfig(
            "dflash2", depth, args.verify_state, args.draft_precision, str(draft)
        )
    model = target.load_model(site, site.snapshot_dir(), log=print)
    ex = Executor(
        model,
        log=print,
        spec_config=config,
        max_context=8192,
        max_batch=1,
        num_pages=cfg.kv_pool_tokens,
    )
    ex.capture_graphs(log=print)
    ex.warmup(log=print)
    ex.timing = True

    def run(ids, n, fixed):
        ex.flush_cache()
        params = SamplingParams(
            max_new_tokens=n,
            temperature=0.0,
            ignore_eos=fixed,
            seed=741,
            accept_top_k=1,
            accept_margin=0.0,
        )
        start = perf_counter_ns()
        req = ex.generate(ids, params)
        end = perf_counter_ns()
        if req.spec_relaxed or req.prompt_ids != ids:
            raise RuntimeError("Unexpected relaxed acceptance or prompt")
        out = {
            "output": req.output_ids,
            "stop": req.finish_reason,
            "total_ms": (end - start) / 1e6,
        }
        if fixed or n == 512:
            out.update(
                prompt_ms=req.prefill_seconds * 1e3,
                decode_tok_s=(len(req.output_ids) - 1) / req.decode_seconds,
                draft_n=req.spec_proposed,
                draft_n_accepted=req.spec_accepted,
                rounds=req.spec_rounds,
            )
        return out

    return run, {
        "engine": "hibana",
        "version": HCOMMIT,
        "revision": HTARGET,
        "draft": HDRAFT if depth else None,
        "profile": "exact",
        "depth": depth,
        "verify_state": args.verify_state,
        "draft_precision": args.draft_precision,
        "pool_tokens": cfg.kv_pool_tokens,
        "torch": str(torch.__version__),
    }


def vllm_engine(depth, root, draft):
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    if root.name != VTARGET or depth and draft.name != VDRAFT:
        raise ValueError("Use the pinned NVFP4 and DFlash2 snapshots")
    # The pinned vLLM image supports Qwen 4 native MTP only. Use the two
    # explicit, pinned tap changes only for the separate DFlash comparison.
    hashes = {
        name: hashlib.sha256(
            (Path(vllm.__file__).parent / name).read_bytes()
        ).hexdigest()
        for name in TAP_FILES
    }
    if hashes != {name: both[int(bool(depth))] for name, both in TAP_FILES.items()}:
        raise ValueError("Unexpected Qwen4 vLLM model or auxiliary feature taps")
    flags = {
        "dtype": "bfloat16",
        "max_model_len": 8192,
        "max_num_seqs": 1,
        "enable_prefix_caching": False,
        "gpu_memory_utilization": 0.72,
        "disable_log_stats": False,
        "generation_config": "vllm",
        "moe_backend": "marlin",
        "seed": 741,
        "limit_mm_per_prompt": {"image": 0, "video": 0},
    }
    if depth:
        flags["speculative_config"] = {
            "method": "dflash",
            "model": str(draft),
            "num_speculative_tokens": depth,
        }
    llm = LLM(model=str(root), tokenizer=str(root / "tokenizer-compat"), **flags)

    def run(ids, n, fixed):
        params = SamplingParams(
            temperature=0.0,
            max_tokens=n,
            ignore_eos=fixed,
            stop_token_ids=[] if fixed else list(STOPS),
            seed=741,
            detokenize=False,
        )
        t = perf_counter_ns()
        [r] = llm.generate([{"prompt_token_ids": ids}], params, use_tqdm=False)
        end = perf_counter_ns()
        [sample] = r.outputs
        if not r.finished or r.prompt_token_ids != ids or r.num_cached_tokens:
            raise RuntimeError("Unexpected cache reuse or prompt")
        out = {
            "output": list(sample.token_ids),
            "stop": sample.finish_reason,
            "total_ms": (end - t) / 1e6,
        }
        if fixed or n == 512:
            a = r.metrics
            if (
                a is None
                or a.is_corrupted
                or a.num_preemptions
                or a.num_generation_tokens != len(sample.token_ids)
            ):
                raise RuntimeError(f"Unusable metrics {a}")
            out.update(
                prompt_ms=a.first_token_latency * 1000,
                decode_tok_s=(len(sample.token_ids) - 1)
                / (a.last_token_ts - a.first_token_ts),
            )
        return out

    return run, {
        "engine": "vllm",
        "version": vllm.__version__,
        "torch": str(torch.__version__),
        "revision": VTARGET,
        "draft": VDRAFT if depth else None,
        "depth": depth,
        "image": VIMG,
        "taps": TAPS if depth else None,
        "files": hashes,
        "flags": flags,
    }


def profile(a, inputs):
    fn, setup = (
        hibana(a.depth, a.draft)
        if a.mode == "hibana"
        else vllm_engine(a.depth, a.root, a.draft)
    )
    import torch

    if torch.cuda.get_device_name(0) != "NVIDIA GB10":
        raise RuntimeError("Expected GB10")

    def invoke(row, fixed):
        n = row["n"]
        result = fn(row["ids"], n, fixed)
        m = len(result["output"])
        if (
            not 1 <= m <= n
            or fixed
            and m != n
            or digest(row["ids"]) != row["ids_sha256"]
        ):
            raise ValueError("Prompt or generated count changed")
        return result

    cases = {
        k: {
            "ids_sha256": r["ids_sha256"],
            "prompt_tokens": len(r["ids"]),
            "samples": [],
        }
        for k, r in inputs["cases"].items()
    }
    data = {
        "workload": digest(inputs),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "setup": setup,
        "gpu": torch.cuda.get_device_name(0),
        "cases": cases,
        "answers": {},
    }
    for i in range(-1, a.repeats):
        for k in list(cases)[:: 1 if i % 2 == 0 else -1]:
            out = invoke(inputs["cases"][k], True)
            print(
                "sample",
                k,
                i,
                round(out["decode_tok_s"], 2),
                round(out["prompt_ms"], 2),
                flush=True,
            )
            if i >= 0:
                cases[k]["samples"].append(out)
    write(a.out, data)
    for name in ("kmmlu", "checks"):
        rows = []
        for i, row in enumerate(inputs[name][: a.quality]):
            output = invoke(row, False)["output"]
            rows.append({"ids_sha256": row["ids_sha256"], "output": output})
            if not (i + 1) % 50:
                print(name, i + 1, flush=True)
        data["answers"][name] = rows
        write(a.out, data)
    if "public" in inputs and a.quality == 250:
        suite = inputs["public"]
        samples = []
        for row in suite["samples"]:
            stats = invoke(row, False)
            output = stats.pop("output")
            if len(output) < 2 or (len(output) < row["n"] and output[-1] not in STOPS):
                raise ValueError("Truncated public generation")
            stats.update(
                ttft_ms=stats.pop("prompt_ms"),
                output_tokens=len(output),
                output_sha256=digest(output),
                prompt_tokens=len(row["ids"]),
                stop="stop" if output[-1] in STOPS else "length",
            )
            stats.update(
                {key: row[key] for key in ("kind", "tag", "input_sha256", "ids_sha256")}
            )
            samples.append(stats)
            print(
                row["tag"],
                row["kind"],
                len(output),
                round(stats["decode_tok_s"], 2),
                flush=True,
            )
        data["public"] = {**suite, "samples": samples}
        write(a.out, data)
    print("completed", a.mode, a.depth, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "hibana", "vllm", "score"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--public-suite", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--draft", type=Path)
    parser.add_argument("--depth", type=int, default=0)
    parser.add_argument("--quality", type=int, default=250)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.mode == "prepare":
        write(args.out, workload(args.root, args.public_suite))
        args.out.chmod(0o600)
    elif args.mode == "score":
        write(
            args.out,
            score(args.root, json.loads(args.input.read_text()), args.public_suite),
        )
    else:
        profile(args, json.loads(args.input.read_text()))
