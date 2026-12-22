"""Audit mixed one/two-chunk cohorts against independent, non-draft runs."""

import argparse
import json
import statistics
import subprocess
from pathlib import Path

import dgpp_http_check as http
import dgpp_prompt_check as prompts
import evidence as ev
import retrieval_check
import search_check

check = ev.check
OUT = ev.OUT.parent / "ragged-cohort"
SOURCE = prompts.SOURCE | {"ragged_cohort_check.py", "ragged_cohort_run.py"}
BASE = "8870a6f2493fc7fc33a6f3ce4c164cfa64eb2a76"
EXTRA = {
    "request2": [
        "한국어로 태양광 발전의 장단점을 구체적인 사례와 함께 1500자 분량의 글로 설명해 주세요.",
        50,
        "9350aad90807b699835b458952318cda9ba4187815b284792df447554d4b844b",
    ],
    "request4": [
        "도시의 대중교통을 개선하는 방법을 세 가지 이상 제시하고 각각의 효과를 자세히 비교하는 글을 써 주세요.",
        46,
        "aed15e1d13ff645355585b1891a9bd2cd5087fc3310b6f80a0c392baf21f3c41",
    ],
    "request5": [
        "조선 시대 인쇄 기술이 지식의 보급에 미친 영향을 구체적인 예와 함께 긴 글로 설명해 주세요.",
        46,
        "c15794b0058e96a918c422be9fdafa90b7e0a400dd41096e021392cfa8e162b4",
    ],
    "request7": [
        "바닷물이 짠 이유와 바다의 염분이 생태계에 주는 영향을 고등학생도 이해할 수 있도록 단계별로 설명해 주세요.",
        52,
        "7c6b4368986ea0525cee319cd701abb5deda5ed922ac143d91cd734f9564dba7",
    ],
}
REQUESTS = http.slots.REQUESTS | {k: v[1:] for k, v in EXTRA.items()}
N = http.N
WATCH = http.slots.WATCH
schedule = http.slots.schedule
reference = prompts.reference
MODES = ("base", "shared8", "ragged4", "ragged8")
WARM = tuple((m, 0) for m in MODES)
ORDER = tuple(
    (m, i)
    for j, i in enumerate((0, 1, 1, 0))
    for m in (MODES if j % 2 == 0 else MODES[::-1])
)
PREFILL = tuple(
    (m, i)
    for j, i in enumerate((0, 1, 1, 0, 0, 1, 1, 0))
    for m in (MODES if j % 2 == 0 else MODES[::-1])
)


def proof(row, key):
    return http.slots.previous.check_proof(row, key, REQUESTS, N, WATCH)


def plan(profile, mode):
    check(profile in http.PROFILES and mode in MODES, "Invalid mode")
    if mode in ("base", "shared8"):
        return prompts.plan(profile, mode)
    return int(mode[-1]), ("ragged" if profile == http.slots.W3 else "bf16-ragged")


def jobs(mode):
    if mode == "base":
        return {}
    n = 2 if mode == "ragged4" else 1
    calls = {"prompt_projection": 40 * n, "prompt_qkv_z": 30 * n, "prompt_cut": 30 * n}
    if mode != "shared8":
        calls["prompt_rows"] = 30 * n
    return calls


def provenance(d, old, git):
    retrieval_check.provenance(d, old, SOURCE, git, builds=search_check.BUILDS)
    check(
        d["profile"] == old["profile"]
        and d["parent"] == old["verified"]
        and d["config"] == old["config"]
        and d["graph"] == old["graph"]
        and type(d["peak"]) is int
        and 0 < d["peak"] < 95 << 30
        and all(d["sources"][k] == v for k, v in old["sources"].items()),
        "Different decoder or proof code",
    )
    commits = {meta["kernel"]["commit"] for meta in d["build"].values()}
    check(
        len(commits) == 1
        and all(
            d["build"][name]["kernel-builder"] == v["kernel-builder"]
            for name, v in old["build"].items()
        ),
        "Different build",
    )
    if git:
        commit = next(iter(commits))
        subprocess.run(
            ["git", "merge-base", "--is-ancestor", BASE, commit],
            check=True,
            cwd=ev.HERE,
        )
        paths = subprocess.check_output(
            [
                "git",
                "diff",
                "--no-renames",
                "--relative",
                "--name-only",
                BASE,
                commit,
                "--",
                ".",
            ],
            text=True,
            cwd=ev.HERE.parent,
        ).splitlines()
        check(
            set(paths)
            == {
                ev.HERE.name + "/" + name
                for name in (
                    "dgpp_http_run.py",
                    "dgpp_http_check.py",
                    "ragged_cohort_run.py",
                    "ragged_cohort_check.py",
                    "test_ragged_cohort.py",
                )
            },
            "Unexpected kernel changes",
        )


def serial_check(serial, old):
    check(serial.keys() == REQUESTS.keys(), "Incomplete isolated generation")
    for k, v in serial.items():
        proof(v, k)
        if k not in EXTRA:
            check(v == old["serial"][k], "Different public generation")
    return all(not row["eos"] for row in serial.values())


def verify_checks(d):
    check(len(d["checked"]) == 2 * len(MODES), "Incomplete comparison")
    control = []
    for row, (mode, i) in zip(
        d["checked"], ((m, i) for m in MODES for i in (0, 1)), strict=True
    ):
        check(
            row["mode"] == mode
            and type(row["order"]) is int
            and row["order"] == i
            and row["calls"] == jobs(mode)
            and all(type(x) is int for x in row["calls"].values()),
            "Wrong mixed prompt kernels",
        )
        keys = http.keys(i)
        schedule(row["commits"])
        expected = {
            "slots": keys,
            "commits": row["commits"],
            "proofs": [d["serial"][k] for k in keys],
        }
        check(
            row["proof"] == ev.fingerprint(expected),
            "Different tokens, scores or final cache",
        )
        if mode == "base":
            control.append(expected)
        else:
            check(expected == control[i], "Changed draft acceptance")
    return {"serial": d["serial"], "runs": control}


def validate_clocks(rows, order, control, field):
    groups = {m: [] for m in MODES}
    for r, (m, i) in zip(rows, order, strict=True):
        check(
            r["mode"] == m
            and type(r["order"]) is int
            and r["order"] == i
            and type(r["ns"]) is int
            and 0 < r["ns"] < 10**12,
            "Invalid paired clock",
        )
        if field == "generate":
            check(
                r["slots"] == http.keys(i)
                and r["outputs"]
                == [control["serial"][k]["output"] for k in http.keys(i)]
                and r["commits"] == control["runs"][i]["commits"],
                "Wrong timed tokens or commits",
            )
        groups[m].append(r["ns"])
    out = {}
    for m, ns in groups.items():
        row = out[m] = {
            "median_ms": statistics.median(ns) / 1e6,
            "min_ms": min(ns) / 1e6,
            "max_ms": max(ns) / 1e6,
        }
        if field == "generate":
            row["tok_s"] = len(ns) * 8 * N * 1e9 / sum(ns)
        for ref in ("base", "shared8"):
            row[ref + "_wins"] = sum(
                a < b for a, b in zip(ns, groups[ref], strict=True)
            )
            row[ref + "_speed"] = sum(groups[ref]) / sum(ns)
    return out


def stream(rows, control, eligible):
    if not eligible:
        check(not rows, "Unexpected HTTP after EOS")
        return {}
    groups = {m: [] for m in MODES}
    for j, (r, (m, i)) in enumerate(zip(rows, WARM + ORDER, strict=True)):
        check(r["name"] == m, "Wrong HTTP mode")
        http.response(r["sample"], i, control, requests=REQUESTS)
        if j >= len(WARM):
            groups[m].append(r["sample"])
    out = {}
    for m, group in groups.items():
        row = out[m] = http.summarize(group) | prompts.delays(group)
        for ref in ("base", "shared8"):
            row[ref + "_wins"] = sum(
                a["wall"] < b["wall"] for a, b in zip(group, groups[ref], strict=True)
            )
            row[ref + "_speed"] = row["tok_s"] / http.summarize(groups[ref])["tok_s"]
    return out


def audit(d, old, git):
    provenance(d, old, git)
    eligible = serial_check(d["serial"], old)
    control = verify_checks(d)
    return {
        "profile": d["profile"],
        "parent": d["parent"],
        "record": d["verified"],
        "lengths": [n for n, _ in REQUESTS.values()],
        "prompt": validate_clocks(d["prefill"], PREFILL, control, "prompt"),
        "generate": validate_clocks(d["generate"], ORDER, control, "generate"),
        "http": stream(d["requests"], control, eligible),
        "verified_tokens": len(d["checked"]) * 8 * N,
        "http_tokens": len(ORDER) * 8 * N if eligible else 0,
        "peak": d["peak"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", nargs="?", type=Path, default=OUT)
    p.add_argument("--inputs", type=Path, default=ev.OUT.parent)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    result = {}
    for k in http.PROFILES:
        result[k] = audit(
            ev.read(a.folder / (k + ".json")), reference(a.inputs, k, a.git), a.git
        )
    path = a.folder / "summary.json"
    if a.write:
        with path.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    check(result == ev.read(path), "Changed mixed cohort summary")
    print({k: round(v["generate"]["ragged8"]["tok_s"], 3) for k, v in result.items()})
