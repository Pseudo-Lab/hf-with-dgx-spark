"""Check native output, prepared BF16 experts and all 160,003,584 mapped rows."""

import argparse

import evidence as ev
import expert_pages_check as pages
import retrieval_check
import search_check

OUT = ev.OUT.parent / "expert-restore"
KEY = "256"
SLOTS = (5, 3, 1, 0)
HEIGHT = 1_250_028
PROBES = 64
SOURCES = pages.SOURCES | {"expert_restore_check.py", "expert_restore_run.py"}


def settings():
    return pages.model.old.scan.rows.settings(pages.model.old.PROFILE)


def references(a):
    return pages.control(a), pages.base.reference(a)[1]


def args(p):
    pages.args(p)
    p.set_defaults(folder=OUT)


def details(cache, proof):
    ev.check(cache.keys() == proof["cache"].keys(), "Missing cache family")
    for k, hashes in cache.items():
        ev.check(len(hashes) == proof["cache"][k]["tensors"], "Missing cache tensor")
        for v in hashes:
            ev.sha(v)


def validate(d, i, refs, reference, git, *, host=False, pinned=False):
    options = pages.options(i)
    if pinned:
        ev.check(
            host and i == 5 and d["pinned_reads"] == [16, 8] * 40,
            "Unexpected pinned read counts",
        )
        options["pinned_experts"] = True
    else:
        ev.check("pinned_reads" not in d, "Unexpected pinned stage")
    retrieval_check.provenance(d, refs[0], SOURCES, git, builds=search_check.BUILDS)
    ev.check(
        i in SLOTS
        and type(d["slot"]) is int
        and d["slot"] == i
        and d["options"] == options
        and d["options"]["mapped_pack"] is (i != 0)
        and d["settings"] == settings()
        and d["corpus"] == pages.model.old.scan.rows.CORPUS
        and d["input"] == pages.model.old.scan.INPUTS[KEY]
        and d["native"] == ev.fingerprint(refs[1])
        and d["mapped"] == ev.fingerprint(reference)
        and d["calls"] == {"delta_scan": 30}
        and d["proof"] == refs[1]["cases"][KEY]["proof"]
        and len({b["kernel"]["commit"] for b in d["build"].values()}) == 1,
        "Different model, generation or proof",
    )
    pages.proof(d["population"], pages.ORDER[i])
    counts = [1 << (28 if j % 2 else 29) for j in range(80)]
    ev.check(
        d["page_size"] == pages.PAGE and d["compared"] == (counts if i else []),
        "Incomplete load checks",
    )
    ev.check(
        d["experts"] == [x["checkpoint"] for x in reference["experts"]]
        and len(d["experts"]) == 80,
        "Different restored BF16 matrix",
    )
    ev.check(len(d["grams"]) == len(d["probes"]) == 128, "Missing row range")
    for h in d["grams"] + d["probes"]:
        ev.sha(h)
    if host:
        ev.check(
            d["gram_transport"] == "cpu-host-node" and d["graph_probes"] == d["probes"],
            "Different CPU staged graph probes",
        )
    else:
        ev.check(
            "gram_transport" not in d and "graph_probes" not in d,
            "Use --host for CPU staged rows",
        )
    details(d["cache"], d["proof"])
    return {k: d[k] for k in ("build", "proof", "experts", "grams", "probes", "cache")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    args(p)
    p.add_argument("--git", action="store_true")
    p.add_argument(
        "--host",
        action="store_true",
        help="Verify staged host callbacks including the replay probes",
    )
    p.add_argument(
        "--integrated",
        action="store_true",
        help="Only the additional C start at slot 5 after combining the Rust kernels",
    )
    a = p.parse_args()
    if a.integrated:
        a.host = True
        if a.folder == OUT:
            a.folder = OUT.parent / "joint-host"
    refs, reference = references(a)
    comparisons = [
        validate(
            ev.read(a.folder / f"{i}.json"), i, refs, reference, a.git, host=a.host
        )
        for i in ((5,) if a.integrated else SLOTS)
    ]
    ev.check(
        all(d == comparisons[0] for d in comparisons),
        "Different restore or probe results",
    )
    print(
        len(comparisons),
        "starts each with",
        pages.TOTAL // 2,
        "expert words,",
        128 * HEIGHT,
        "n-gram rows and",
        128 * PROBES,
        "additional eager + graph probes" if a.host else "additional eager probes",
    )


if __name__ == "__main__":
    main()
