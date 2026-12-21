"""Serial ID-only Hibana worker for the separate, longer product workload."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import tasks

sys.path.insert(0, str(tasks.HERE.parents[1] / "kernels/gb10-qwen4-lowbit"))
import engines

CONTEXT = 16384
DEPTH = 12


def require(ok, message):
    if not ok:
        raise ValueError(message)


def send(x):
    print(
        "PRODUCT " + json.dumps(x, ensure_ascii=True, separators=(",", ":")), flush=True
    )


def inputs(n):
    data = json.loads(input())
    require(
        isinstance(data, list)
        and 0 < len(data)
        and len(data) + n + DEPTH + 1 < CONTEXT
        and all(type(k) is int and 0 <= k < 248320 for k in data),
        "Unexpected product token IDs",
    )
    return data


def serve(a):
    engines.fast_profile(a.experts, a.recipe, DEPTH)
    import hibana
    import torch
    from hibana.cli import engine_parser, resolved_engine_env
    from hibana.engine.config import EngineConfig, install

    repo = Path(hibana.__file__).resolve().parents[1]

    def git(*args):
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], text=True
        ).strip()

    require(
        git("rev-parse", "HEAD") == engines.FAST_COMMIT
        and not git("status", "--porcelain", "-uno"),
        "Use the clean Hibana fast checkout",
    )
    opts = engine_parser().parse_args(
        [
            "--target",
            "qwen4",
            "--proposer",
            "dflash2",
            "--max-batch",
            "1",
            "--context-length",
            str(CONTEXT),
            "--spec",
            str(DEPTH),
            "--accept-default",
            "off",
        ]
    )
    cfg = EngineConfig.from_env(resolved_engine_env(opts))
    require(
        cfg.profile == "fast"
        and cfg.w3_decode
        and not cfg.w3_warning
        and cfg.flashnext_experts == "w3"
        and cfg.flashnext_trunk == "nvfp4"
        and Path(cfg.w3_checkpoint).name == engines.FAST_WEIGHTS
        and cfg.moe_budget == 64
        and cfg.moe_budget_per_request == 20
        and cfg.moe_edge_layers == 4
        and cfg.ngram_draft == "6:15"
        and not cfg.accept_soft
        and not cfg.ssd
        and cfg.kv_pool_tokens == CONTEXT
        and cfg.max_context == CONTEXT,
        "Changed fast recipe",
    )
    install(cfg)
    from hibana import target
    from hibana.cache.spec_budget import SpecConfig
    from hibana.engine.executor import Executor
    from hibana.engine.sampler import SamplingParams

    site = target.get("qwen4")
    require(
        site.model_revision == engines.HTARGET and a.draft.name == engines.HDRAFT,
        "Unexpected NVFP4 or DFlash2 weights",
    )
    meta = {
        "version": engines.FAST_COMMIT,
        "target": engines.HTARGET,
        "draft": engines.HDRAFT,
        "experts": engines.FAST_WEIGHTS,
        "manifest": engines.FAST_MANIFEST,
        "recipe": engines.FAST_RECIPE,
        "depth": DEPTH,
        "max_context": CONTEXT,
        "moe_budget": [20, 64],
        "edge_layers": 4,
        "ngram": cfg.ngram_draft,
        "verify_state": opts.verify_state,
        "draft_precision": opts.draft_precision,
        "torch": str(torch.__version__),
    }
    send({"verified": meta})
    if a.verify_only:
        return
    warm = inputs(32)
    torch.cuda.reset_peak_memory_stats()
    model = target.load_model(site, site.snapshot_dir(), log=print)
    config = SpecConfig(
        "dflash2", DEPTH, opts.verify_state, opts.draft_precision, str(a.draft)
    )
    engine = Executor(
        model,
        log=print,
        spec_config=config,
        max_context=CONTEXT,
        max_batch=1,
        num_pages=cfg.kv_pool_tokens,
    )
    engine.capture_graphs(log=print)

    def answer(ids, n):
        engine.flush_cache()
        params = SamplingParams(
            max_new_tokens=n,
            temperature=0.0,
            ignore_eos=False,
            seed=741,
            accept_top_k=1,
            accept_margin=0.0,
        )
        torch.cuda.synchronize()
        start = perf_counter_ns()
        req = engine.generate(ids, params)
        torch.cuda.synchronize()
        end = perf_counter_ns()
        require(
            not req.spec_relaxed and req.prompt_ids == ids,
            "Changed request or acceptance",
        )
        return {
            "output": req.output_ids,
            "input": engines.digest(ids),
            "total_ns": end - start,
            "stop": req.finish_reason,
            "drafted": req.spec_proposed,
            "accepted": req.spec_accepted,
            "rounds": req.spec_rounds,
        }

    answer(warm, 32)
    engine.timing = True
    send({"warm": engines.digest(warm)})
    for _ in range(10):
        line = input()
        if line == "DONE":
            send({"peak": torch.cuda.max_memory_allocated()})
            return
        require(line == "ANSWER", "Invalid message")
        send(answer(inputs(tasks.LIMIT), tasks.LIMIT))
    raise RuntimeError("Unexpected number of tasks")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("experts", "recipe", "draft"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--verify-only", action="store_true")
    serve(p.parse_args())
