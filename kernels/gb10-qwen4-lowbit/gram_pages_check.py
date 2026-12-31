"""Verify private copies, page counts and full Qwen4 bit patterns on GB10."""

import argparse
import json

import evidence as ev
import mapped_grams_check as prior

OUT = ev.OUT.parent / "gram-pages"
SOURCES = prior.SOURCES | {"gram_pages_check.py", "gram_pages_run.py"}
control = prior.control
ORDER = prior.ORDER
# LFS SHA-256 and byte count on Qwen/Qwen4-35B-A3B at the pinned revision.
FILES = {
    "model-00001-of-00033.safetensors": [
        3840087952,
        "8c92922add67a7155277f19a690a2c55714d8076cacfee9d773be4a81c1d8980",
    ],
    "model-00002-of-00033.safetensors": [
        3840087968,
        "d2a8ff40a2b7c3b35748dea244a2ccd6e39a8cb7a9fffa27d5bf7e1afd40fefb",
    ],
    "model-00003-of-00033.safetensors": [
        3840087968,
        "cfd22a6460b68b546f030d45ec2b3aadb8533ec7bf892ec7465f5fb17eaebe71",
    ],
    "model-00004-of-00033.safetensors": [
        3840087968,
        "04315039a4bf4e8db8015ea58252997982064e70ff1c05de0f8b012d99e3b1be",
    ],
    "model-00005-of-00033.safetensors": [
        3840087968,
        "41d12065433d708ff932f6afab0023fdf7a11cb739ed48cafd683614f583a044",
    ],
    "model-00006-of-00033.safetensors": [
        3840087968,
        "d1ed925b6c04a25805199b398ddc6b36c13a65fe533a1d5760b98c3e6918fdce",
    ],
    "model-00007-of-00033.safetensors": [
        3840087968,
        "0bd48269eebf069e28e7ae44f1b63313e10a69c2bcfa1319d2240d3a2d892751",
    ],
    "model-00008-of-00033.safetensors": [
        3840087968,
        "c1db7c60efe11de5d13915f2fb76cbaff5377fc10ec1888aaf800c36cb893779",
    ],
    "model-00009-of-00033.safetensors": [
        3840087976,
        "e46d2f21ee3bacce976e531a09bc08b37609e9ed4c4929cf9b973592b9efe640",
    ],
    "model-00010-of-00033.safetensors": [
        3840087976,
        "5351b09ce9de1f430a3c50b90a1b6b6c17eef3b3299d8468ffc378b0908a5017",
    ],
    "model-00011-of-00033.safetensors": [
        3657863056,
        "fffcdb3f48d07ba205a2c268e33de09fdbe8e6f84134a84f61c2f24bba984e81",
    ],
}


def options(i):
    return {"dense": "extended", "rust_pack": True, "mapped_grams": True}


def private_files(state, i):
    ev.check(
        state["slot"] == i
        and state["page"] == 4096
        and state["files"] == FILES
        and state["resident"].keys() == FILES.keys()
        and all(type(n) is int and n == 0 for n in state["resident"].values()),
        "Need non-resident private copies of the 11 n-gram shards before startup",
    )


def audit(d, i, refs, git):
    result = prior.validate(d, i, refs, git, options(i), SOURCES)
    private_files(d["private"], i)
    ev.check(d["hints"] is (ORDER[i] == "B"), "Wrong hint mode")
    prev = d["timing"]["prepared"]
    keys = prior.KEYS
    cold = 0
    for j, row in enumerate(d["cases"]):
        name = ("first_" if j < len(keys) else "repeat_") + row["case"]
        counts = row["pages"]
        if d["hints"]:
            ev.check(
                set(counts) == {"advised", "pages", "lookups"}
                and all(type(x) is int and x > 0 for x in counts.values())
                and counts["advised"] == counts["pages"]
                and counts["lookups"] <= counts["pages"] <= 32 * int(row["case"]),
                "Not all mapped page hints were accepted",
            )
            if j >= len(keys):
                ev.check(
                    counts == d["cases"][j - len(keys)]["pages"],
                    "Different page count on replay",
                )
        else:
            ev.check(counts == {}, "Unexpected read-ahead")
        sample = row["host"]
        result[name + "_major"] = sample["major"] - prev["major"]
        result[name + "_mib"] = (sample["read_bytes"] - prev["read_bytes"]) / 2**20
        if j < len(keys):
            cold += row["first_ns"]
        prev = sample
    result["first_sum_s"] = cold / 1e9
    result["repeat_sum_s"] = sum(r["first_ns"] for r in d["cases"][len(keys) :]) / 1e9
    result["responses_s"] = sum(r["total_ns"] for r in d["cases"]) / 1e9
    return result


def args(p):
    prior.args(p)
    p.set_defaults(folder=OUT)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("--git", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    refs = control(a)
    runs = [ev.read(a.folder / f"{i}.json") for i in range(len(ORDER))]
    ev.check(all(d["build"] == runs[0]["build"] for d in runs), "Mixed packages")
    data = prior.summary([audit(d, i, refs, a.git) for i, d in enumerate(runs)])
    samples = [[r["pages"] for r in d["cases"]] for d in runs if d["hints"]]
    ev.check(samples[0] == samples[1], "Different hint counts")
    raw = json.dumps(data, indent=2, allow_nan=False, sort_keys=True) + "\n"
    out = a.folder / "summary.json"
    if a.write:
        out.write_text(raw)
    ev.check(out.read_text() == raw, "Stale page advice results")
    for key in ["first_sum_s", "repeat_sum_s", "responses_s"]:
        print(key, data[key])


if __name__ == "__main__":
    main()
