"""Check 24 paired GB10 draft jobs and all 24 earlier binary workloads."""

from check_hf_dflux import spec as previous
from check_hf_state_bits import RestoreSuite
from hf_cli_suite import check

KERNEL = "0f25368a45af87d91c654e3de2b492fccfc1cd44"
BENCHMARK = "db8978478a150e1f59904ee215cdc65c5586d4bcfc3584a9abba699f7a3d2a4f"
PROJECTIONS = {
    "q": (2048, 8192, 8),
    "o": (4096, 2048, 8),
    "up": (2048, 1024, 4),
    "down": (512, 2048, 4),
}


def spec():
    old = previous()
    params = dict(old.params)
    modes = dict(old.modes)
    shapes = {}
    for op, (k, n, bits) in PROJECTIONS.items():
        for slots in (4, 8):
            for repeated in (False, True) if op in ("up", "down") else (False,):
                routes = (8 if repeated else slots * 8) if bits == 4 else 0
                for shared in (False, True):
                    tag = (
                        op
                        + ("_repeat" if repeated else "")
                        + str(slots)
                        + ("_shared" if shared else "")
                    )
                    name = "DraftCohort." + tag
                    shapes[tag] = [slots, k, n, bits, routes]
                    modes[name] = "cuda_graph"
                    params[name] = {
                        "operation": op,
                        "slots": slots,
                        "k": k,
                        "n": n,
                        "bits": bits,
                        "routes": routes,
                        "shared": shared,
                    }
    check(
        len(modes) == len(params) == 48 and len(shapes) == 24,
        "Incomplete draft workload list",
    )
    return RestoreSuite(
        old.package,
        "DraftCohort",
        "cohorts",
        old.report.with_name("hf-cohort.json"),
        KERNEL,
        BENCHMARK,
        shapes,
        modes,
        params,
    )


if __name__ == "__main__":
    spec().main(__doc__)
