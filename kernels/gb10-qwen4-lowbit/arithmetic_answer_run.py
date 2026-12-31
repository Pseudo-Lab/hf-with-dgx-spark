"""Evaluate greedy completions for all 470 expert substitutions on 43 + 19."""

import argparse
from functools import partial
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accuracy
import arithmetic_answer_check as check
import arithmetic_swap_run as exchange
import evidence as ev
import record as r
import retrieval_check
import search_check
import study


def greedy(runner, x, *, tok):
    # An existing graph must never run after replacing a weight. Run the
    # eager warmup body for each new ID, using its own freshly loaded cache.
    ev.check(
        not runner.busy
        and not runner._prefill_graphs
        and not runner.cpu
        and not torch.cuda.is_current_stream_capturing(),
        "Expected eager device execution",
    )
    initial = runner._front(x)
    n = x.size(1)
    runner._load(initial.cache, n)
    current = initial.logits
    del initial
    ids = []
    logits = []
    for i in range(check.LIMIT):
        if i:
            runner.token.fill_(ids[-1])
            current = runner._body()
            runner.length += 1
        z = current.reshape(ev.V).float().clone()
        token = z.argmax().item()
        ids.append(token)
        logits.append(z)
        if token in ev.EOS:
            break
    values = torch.stack(logits)
    ev.check(
        torch.isfinite(values).all() and values.argmax(-1).tolist() == ids,
        "Non-finite or inconsistent logits",
    )
    length = n + len(ids) - 1
    ev.check(length == runner.length == runner.position.item(), "Wrong cache length")
    return {
        "id": ids[0],
        "first_sha256": accuracy.checksum(values[0]),
        "ids": ids,
        "text": tok.decode(ids, skip_special_tokens=True),
        "proof": {
            "tokens": len(ids),
            "output": accuracy.digest(ids),
            "eos": ids[-1] in ev.EOS,
            "logits": accuracy.checksum(values),
            "cache": r.cache_stamp(r.from_runner(runner, length), length),
        },
    }


@torch.inference_mode()
def run(a):
    r.setup()
    a.folder.mkdir(parents=True, exist_ok=True)
    out = a.folder / "result.json"
    pending = out.with_suffix(".pending")
    ev.check(not (out.exists() or pending.exists()), "Use a fresh destination")
    prior = check.controls(a)
    refs, previous, _, order = prior
    paths = {tag: a.private / (tag + ".safetensors") for tag in check.swap.MODELS}
    for tag, path in paths.items():
        ev.check(
            study.file_hash(path) == previous["weights"][tag]["sha"],
            "Wrong packed model",
        )
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    ev.check(
        [tok.decode([i]) for i in (2, 16, 19, 21, 332)] == ["#", "1", "4", "6", "**"],
        "Wrong tokenizer",
    )
    d = r.environment([retrieval_check.source(k) for k in sorted(check.SOURCES)])
    d.update(
        previous=previous["verified"],
        target=43,
        limit=check.LIMIT,
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    with exchange.load(a, paths) as (runner, donors):
        ids = refs[check.swap.MODELS[0]]["inputs"][33]
        tasks = {43: torch.tensor([ids], dtype=torch.long, device=runner.device)}
        measure = partial(greedy, tok=tok)
        # Check both ends before committing to a long sweep.
        ends = [check.swap.label(i) for i in (0, check.swap.ALL)]
        control, restored = exchange.experiment(runner, donors, tasks, ends, measure)
        check.endpoints(control["43"], refs)
        ev.check(control["43"][ends[0]] == restored["43"], "Control restore")
        rows, restored = exchange.experiment(runner, donors, tasks, order, measure)
        d["rows"] = rows["43"]
        d["restored"] = restored["43"]
        ev.check(
            all(d["rows"][k] == v for k, v in control["43"].items()), "Control changed"
        )
    d["peak"] = torch.cuda.max_memory_allocated()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    result = check.audit(ev.read(pending), prior, True)
    print(result["all"], flush=True)
    pending.rename(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.options(p)
    for k in ("root", "private", "folder"):
        p.add_argument(k, type=Path)
    p.set_defaults(git=True)
    run(p.parse_args())
