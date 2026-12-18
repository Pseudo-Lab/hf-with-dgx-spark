"""Check a portable Qwen4 expert cache twice, with the CLI and an offline Hub.

Only --record needs the GB10, trusted build, model snapshot and private weights.
Run once per process to avoid any kernel cache inherited from another experiment.
"""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent
DATA = ROOT / "reports/qwen4-gb10/gb10-01"
OUT = DATA / "expert-snapshot"
sys.path[:0] = [str(DOCS), str(ROOT / "kernels/gb10-qwen4-lowbit")]

import evidence as ev
import summarize
import trace_check

import check_hf_snapshot as snap

PROFILES = ("expert4", "expert35")
# Release inputs are the same four builds as the conversion and reload test.
CONTENTS = {
    "gb10-rmsnorm-gated": [
        10,
        "346208869db5a968216f6cb2825eedc64ab6b157b72bc33ce30643951f190484",
    ],
    "gb10-qwen4-attention": [
        42,
        "65d0383a30722b80d28b8356b94f2829fc6cd70a22951e2de5a9328378b9fd92",
    ],
    "gb10-binary-draft": [
        10,
        "7f5fbf1fd5ab324761cc640efca948c4c5e3750675ae743660963ed917893e65",
    ],
    "gb10-qwen4-lowbit": [
        85,
        "5d05880aa22426afe57d6c0dd0304e071c7a8a918530daf60afee101c97358b7",
    ],
}
SCRIPTS = (DOCS / "check_hf_snapshot.py", Path(__file__).resolve())
POLICY = {
    "ko_prefix": 65536,
    "rust_shortlist": True,
    "thresholds": [0.33, 0.6],
    "wide_suffix": False,
}
SETTINGS = {
    "rust_int8": True,
    "rust_delta": True,
    "rust_ple": True,
    "rust_gate_kv": False,
    "screen_head": False,
    "screen_bits": 5,
}


def expected(root, key):
    ev.check(key in PROFILES, "Unknown allocation")
    ref = ev.read(root / "expert-widths" / key / "native.json")
    cache = ev.read(root / "expert-cache" / key / "reload.json")
    for record in (ref, cache):
        ev.check(
            record["verified"]
            == ev.fingerprint({k: v for k, v in record.items() if k != "verified"}),
            "Modified comparison file",
        )
    ev.check(
        ref["profile"] == cache["profile"] == key
        and cache["native"] == ref["verified"]
        and cache["run"]["model"]["traces"] == ev.fingerprint(ref["traces"]),
        "Mismatched conversion",
    )
    return ref, cache


def validate_cli(row, expected, n):
    ev.check(
        row["profile"] == "user-cache"
        and row["prompt_tokens"] == n
        and row["engine"] == "stream"
        and row["draft"] == "mtp"
        and row["adaptive"] is True
        and row["proposal_depth"] == 7
        and row["mtp_bits"] == [8, 4]
        and row["rust_shortlist"] is True
        and row["rust_draft"] is True
        and row["draft_ko_prefix"] == POLICY["ko_prefix"]
        and row["mtp_thresholds"] == POLICY["thresholds"]
        and all(
            row[k] is SETTINGS[k]
            for k in (
                "rust_int8",
                "rust_delta",
                "rust_ple",
                "rust_gate_kv",
                "screen_head",
            )
        )
        and row["thinking"] is False
        and row["eos"] is False
        and row["generated_ids"] == expected
        and len(expected) == 128
        and all(type(i) is int for i in row["generated_ids"])
        and type(row["verified_proposals"]) is int
        and type(row["matches"]) is int
        and type(row["proposals"]) is int
        and 0 < row["matches"] <= row["verified_proposals"] <= row["proposals"],
        "Unexpected command, proposal count or generated IDs",
    )


def audit(d, root, key, git):
    ref, cache = expected(root, key)
    expect = ev.fingerprint({k: v for k, v in d.items() if k != "verified"})
    ev.check(
        d["verified"] == expect
        and d["profile"] == key
        and d["packages"] == CONTENTS
        and d["weights"] == cache["cache"]
        and d["file_bytes"] == cache["file_bytes"]
        and d["command"] == cache["sources"]["generate.py"]
        and d["settings"] == SETTINGS
        and d["draft"] == POLICY
        and d["native"] == ref["verified"]
        and d["revision"] == ev.REVISION
        and d["traces"] == ref["traces"]
        and set(d["traces"]) == set(ev.CASES) == set(d["cli"]) == set(d["inputs"])
        and type(d["version"]) is int
        and d["version"] == 1
        and re.fullmatch(r"[0-9a-f]{40}", d["experiment"])
        and re.fullmatch(r"[0-9a-f]{40}", d["build"])
        and set(d["sources"]) == {p.name for p in SCRIPTS}
        and set(cache["build"]) == set(CONTENTS)
        and all(s["kernel"]["commit"] == d["build"] for s in cache["build"].values()),
        "Different package, model, CLI or output",
    )
    trace_check.environment(d, cache)
    for h in [*d["sources"].values(), d["weights"], d["command"]]:
        ev.sha(h)
    if git:
        for p in SCRIPTS:
            ev.check(
                summarize.historical(d["experiment"], p) == d["sources"][p.name],
                "Different snapshot test",
            )
    total = 0
    for name, (n, digest) in ev.CASES.items():
        trace = d["traces"][name]
        ev.check(
            d["inputs"][name] == [n, digest]
            and trace["shape"] == [128, ev.V]
            and trace["dtype"] == "torch.float32",
            "Invalid trace extent",
        )
        validate_cli(d["cli"][name], trace["output"], n)
        ev.sha(trace["raw_sha256"])
        ev.sha(trace["scores_sha256"])
        total += ev.cache_size(trace["cache"], n + 127)
    return total


def filehash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def manifest(staged):
    files = {}
    for name, (_, path, count) in staged.items():
        payload = {
            str(q.relative_to(path)): filehash(q)
            for q in path.rglob("*")
            if q.is_file()
        }
        ev.check(len(payload) == count, "Unexpected snapshot writes")
        files[name] = [count, ev.fingerprint(payload)]
    ev.check(files == CONTENTS, "Wrong release package digests")
    return files


def cli(args, prompts):
    script = args.packages / "gb10-qwen4-lowbit/generate.py"
    rows = subprocess.run(
        [
            sys.executable,
            "-B",
            str(script),
            str(args.model),
            "--cached",
            str(args.weights),
            "--rust-int8-mtp7",
            "--rust-shortlist",
            "--draft-ko-prefix",
            "65536",
            "--mtp-thresholds",
            "0.33",
            "0.60",
            "--capacity",
            "2048",
            "--max-new-tokens",
            "128",
            "--jsonl",
            *prompts.values(),
        ],
        cwd=script.parent,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    result = {}
    for k, line in zip(prompts, rows.stdout.splitlines(), strict=True):
        data = json.loads(line)
        for removed in ("ttft_seconds", "decode_tok_s", "total_seconds", "text"):
            data.pop(removed)
        result[k] = data
    return result


def experiment(args, staged):
    # Offline cache locations must already be set before importing any ML packages.
    import record as r
    import torch
    from transformers import AutoTokenizer

    ref, cache = expected(args.inputs, args.record)
    ev.check(
        args.weights.stat().st_size == cache["file_bytes"]
        and filehash(args.weights) == cache["cache"],
        "Use the original trusted cache for this allocation",
    )
    script = args.packages / "gb10-qwen4-lowbit/generate.py"
    ev.check(
        filehash(script) == cache["sources"]["generate.py"],
        "Changed generation command",
    )
    # A fresh Python process exercises the unmodified generate.py and its local builds.
    control = cli(args, r.b.PROMPTS)
    for k, (n, _) in ev.CASES.items():
        validate_cli(control[k], ref["traces"][k]["output"], n)
    print("CLI generated the reference token IDs", flush=True)
    # Exercise get_kernel, with both version and revision resolution, in this process.
    packages = snap.execute(staged, None)
    api = packages["gb10-qwen4-lowbit"]
    r.setup()
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    env = r.environment(SCRIPTS)
    files = manifest(staged)
    env.update(
        profile=args.record,
        build=staged["gb10-qwen4-lowbit"][1].name,
        version=1,
        packages=files,
        experiment=commit,
        weights=cache["cache"],
        file_bytes=cache["file_bytes"],
        native=ref["verified"],
        draft=POLICY,
        settings=SETTINGS,
        command=filehash(script),
        cli=control,
    )
    with torch.inference_mode():
        tok = AutoTokenizer.from_pretrained(
            args.model / "tokenizer-compat", local_files_only=True
        )
        model = api.load_cache(args.model, args.weights)
        api.prepare_(model)
        draft = api.load_mtp(
            args.model,
            depth=7,
            adaptive=True,
            binary=packages["gb10-binary-draft"],
            projection_bits=(8, 4),
            **POLICY,
        )
        with api.decoder(
            model,
            packages["gb10-qwen4-attention"],
            rms=packages["gb10-rmsnorm-gated"],
            router=True,
            capacity=2048,
            accelerated=True,
            draft=draft,
            retain_prefill=True,
            **SETTINGS,
        ) as runner:
            inputs = r.inputs(tok)
            env["inputs"] = {
                k: [x.input_ids.size(1), r.digest(x.input_ids[0].tolist())]
                for k, x in inputs.items()
            }
            env["traces"] = {k: r.trace_runner(runner, x) for k, x in inputs.items()}
    env["verified"] = ev.fingerprint(env)
    count = audit(env, args.inputs, args.record, True)
    dest = args.folder / (args.record + ".json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8") as f:
        json.dump(env, f, indent=2, allow_nan=False)
        f.write("\n")
    print(args.record, "matched", count, "cache elements")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=DATA)
    p.add_argument("--git", action="store_true")
    p.add_argument("--record", choices=PROFILES)
    p.add_argument("--packages", type=Path, default=snap.PACKAGES)
    p.add_argument("--model", type=Path)
    p.add_argument("--weights", type=Path)
    a = p.parse_args()
    if not a.record:
        for key in PROFILES:
            count = audit(ev.read(a.folder / (key + ".json")), a.inputs, key, a.git)
            print(
                key,
                "CLI, offline Hub, 256 tokens,",
                256 * ev.V,
                "FP32 logits and",
                count,
                "cache elements verified",
            )
        return
    if not (a.model and a.weights and sys.flags.isolated and sys.dont_write_bytecode):
        p.error("Record in a fresh python -IB process with --model and --weights")
    for field in ("model", "weights", "packages"):
        setattr(a, field, getattr(a, field).resolve(strict=True))
    with tempfile.TemporaryDirectory() as tmp:
        store = Path(tmp).resolve() / "hub"
        stages = snap.stage(a.packages, store)
        manifest(stages)
        snap.offline(tmp, store)
        experiment(a, stages)


if __name__ == "__main__":
    main()
