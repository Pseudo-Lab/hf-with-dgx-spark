"""Compare full and reduced MTP vocabulary searches on the same Qwen4 model."""

import argparse
import hashlib
from pathlib import Path

import torch
from transformers import AutoTokenizer

import accelerated
import compact_mtp_check as check
import dash_run as dash
import evidence as ev
import holdout
import record as r
import retrieval_check
import rust_evaluation as evaluate
import search_check
import study


def projection(policy, prefix):
    h = policy.head
    if prefix is not None:
        rows = h.ids.numel()
        digest = hashlib.sha256(h.ids.cpu().numpy().tobytes()).hexdigest()
        remap = h.ids.nbytes
        sparse = h.search
    else:
        rows = h.rows
        digest = None
        remap = 0
        sparse = h
    ev.check(
        sparse.group == 256 and sparse.rows == rows, "Unexpected binary projection"
    )
    return {
        "prefix": prefix,
        "rows": rows,
        "map_sha256": digest,
        "projection_bytes": sparse.nbytes,
        "map_bytes": remap,
        "draft_bytes": policy.nbytes,
    }


def measure(
    a,
    arm,
    packages,
    model,
    tok,
    cases,
    ctrl,
    labels,
    full,
    *,
    key=None,
    proposal=None,
    preflight=None,
):
    """Rebuild one configuration. Keep validation separate from the timed pass."""
    label = arm if key is None else key
    print(
        "variant",
        a.profile,
        label,
        "proof" if label not in full else "repeat",
        flush=True,
    )
    api, rust, att, rms = packages
    config = check.settings(a.profile, arm)
    prefix = a.prefix if arm == "subset" else None
    torch.cuda.reset_peak_memory_stats()
    t = r.clock()
    draft = api.load_mtp(
        a.root,
        depth=7,
        adaptive=True,
        binary=rust,
        projection_bits=tuple(check.expert_check.PACK),
        ko_prefix=prefix,
        **(proposal or {}),
    )
    geometry = projection(draft, prefix)
    study.equal(geometry, check.layout(prefix), "Vocabulary order, dtype or size")
    with api.decoder(
        model,
        att,
        rms=rms,
        router=True,
        capacity=2048,
        accelerated=True,
        draft=draft,
        retain_prefill=True,
        **config,
    ) as runner:
        item = {
            "arm": arm,
            "settings": config,
            "layout": geometry,
            "setup_ns": r.clock() - t,
            "prefill_bytes": runner.prefill_bytes,
            "signed_bytes": runner.signed_bytes,
            "gate_kv_bytes": runner.gate_kv_bytes,
            "delta_bytes": runner.delta_bytes,
            "rust_ple": runner.rust_ple,
            "packed_layers": sum(
                isinstance(m, rust.DraftVector) for m in draft.network.modules()
            ),
        }
        ev.check(
            (runner.head is not None) == config["screen_head"],
            "Unexpected verification path",
        )
        stamp = r.runner_stamp(runner, tok)
        study.equal(stamp, ctrl["traces"], "Traces with the unmodified target")
        item["traces"] = ev.fingerprint(stamp)
        if preflight is not None:
            item["preflight"] = preflight(label, draft, runner)
        if label not in full:
            full[label] = evaluate.collect(runner, tok, cases, labels, 7)
        item["timed"] = evaluate.time_ids(runner, tok, cases, labels, 7)
        item["peak"] = torch.cuda.max_memory_allocated()
        check.account(item, a.profile, arm, ctrl, prefix=a.prefix)
    return item


@torch.inference_mode()
def run(a):
    order = check.arms(a.profile, prefix=a.prefix)
    r.setup()
    dest = a.folder / (a.profile + ".json")
    pending = dest.with_suffix(".pending")
    ev.check(not dest.exists() and not pending.exists(), "Use fresh outputs")
    refs = check.references(a, a.profile)
    _, ctrl, answers, sha = refs
    d = r.environment([retrieval_check.source(name) for name in sorted(check.SOURCES)])
    d.update(
        profile=a.profile,
        control=ev.fingerprint(ctrl),
        cache=sha,
        answers=answers["verified"],
        inputs=holdout.INPUT_SHA,
        capacity=2048,
        bits=check.expert_check.PACK,
        depth=7,
        prefix=a.prefix,
        full={},
        runs=[],
        build={p.name: study.experiment.check_build(p) for p in search_check.BUILDS},
    )
    packages = dash.modules()
    api = packages[0]
    tok = AutoTokenizer.from_pretrained(
        a.root / "tokenizer-compat", local_files_only=True
    )
    cases = list(holdout.questions(r.q))
    if a.profile == "lossless-plus":
        model = api.load_lossless(a.root, dense="extended")
        api.prepare_(model, rust_experts=True, rust_qkv=True, rust_attn_proj=True)
    else:
        path = a.private / (a.profile + ".safetensors")
        ev.check(study.file_hash(path) == sha, "Different packed cache")
        model = api.load_cache(a.root, path)
        api.prepare_(model, rust_w3=a.profile == "ring-mid")
    labels = answers["results"]
    for arm in order + order[::-1]:
        sample = measure(a, arm, packages, model, tok, cases, ctrl, labels, d["full"])
        d["runs"].append(sample)
        # Check the projection workload and every time-only generation
        # against the FP32-scored pass before starting the next graph.
        result = check.rust.detail(
            {"full": d["full"][arm], "timed": sample["timed"]},
            labels,
            wide=True,
            screened=a.profile == "lossless-plus",
        )
        print(arm, result["rates"]["all"], flush=True)
        r.save(pending, d)
        accelerated.release()
    d["verified"] = ev.fingerprint(d)
    r.save(pending, d)
    check.audit(d, refs, a.profile, a.git, prefix=a.prefix)
    pending.rename(dest)
    print("verified", a.profile, d["verified"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    check.q.args(p)
    for key in ("root", "private", "folder"):
        p.add_argument(key, type=Path)
    p.add_argument("profile", choices=check.PROFILES)
    p.add_argument(
        "--large-prefix",
        action="store_const",
        dest="prefix",
        const=check.LARGE,
        default=check.PREFIX,
    )
    p.set_defaults(git=True)
    run(p.parse_args())
