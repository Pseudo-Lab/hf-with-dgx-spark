"""Measure CPython's oldest-generation collection during the frozen DeltaNet study.

Use a dedicated process. The only intervention is a single optional gc.collect(2)
after model setup, before the first warmup. Both arms keep automatic GC enabled.
"""

import argparse
import gc
import hashlib
import resource
from pathlib import Path
from time import perf_counter_ns

import delta_scan_run as bench
import evidence as ev


class EndOfProbe(Exception):
    pass


def counters():
    usage = resource.getrusage(resource.RUSAGE_SELF)
    fields = {
        line.split(":")[0]: int(line.split()[1])
        for line in Path("/proc/self/status").read_text().splitlines()
        if line.startswith(("VmSwap:", "VmRSS:", "RssAnon:", "RssFile:"))
    }
    return {
        "faults": usage.ru_majflt,
        "minor": usage.ru_minflt,
        "user_us": round(usage.ru_utime * 1e6),
        "system_us": round(usage.ru_stime * 1e6),
        **fields,
    }


def run(a):
    ev.check(gc.isenabled(), "Automatic garbage collection must be enabled")
    zero = perf_counter_ns()
    stamps, events, phases, cases = [], [], {}, {}
    measure = bench.measure
    clock = bench.r.clock

    def observe_clock():
        t = clock()
        stamps.append(t - zero)
        return t

    def callback(action, info):
        if info["generation"] == 2:
            events.append(
                {
                    "phase": action,
                    "at": perf_counter_ns() - zero,
                    "collected": info["collected"],
                    "counters": counters(),
                }
            )

    def observe(runner, att, x, key):
        if key == "256":
            bench.torch.cuda.synchronize()
            phases["before"] = perf_counter_ns() - zero
            if a.mode == "prime":
                gc.collect(2)
            phases["after"] = perf_counter_ns() - zero
        begin = len(stamps)
        case = measure(runner, att, x, key)
        ev.check(len(stamps) - begin == 2 * len(bench.check.ORDER), "Extra clocks")
        cases[key] = case
        if key == "8192":
            phases["finish"] = perf_counter_ns() - zero
            # Charge a final collection to both bounded experiments, including
            # any work still pending after the last proof.
            gc.collect(2)
            phases["settled"] = perf_counter_ns() - zero
            raise EndOfProbe
        return case

    bench.measure = observe
    bench.r.clock = observe_clock
    gc.callbacks.append(callback)
    try:
        bench.run(a)
    except EndOfProbe:
        pass
    finally:
        gc.callbacks.remove(callback)
        bench.r.clock = clock
        bench.measure = measure
    saved = ev.read(a.folder / "lossless-plus.pending")
    ev.check(
        list(saved["cases"]) == list(cases)[:-1]
        and all(saved["cases"][k] == v for k, v in list(cases.items())[:-1]),
        "Different run",
    )
    saved["cases"] = cases
    saved.update(
        mode=a.mode,
        phases=phases,
        events=events,
        limits=list(gc.get_threshold()),
        probe=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    for case in cases.values():
        for r in case["runs"]:
            start, stop = stamps[:2]
            del stamps[:2]
            ev.check(stop - start == r["total_ns"], "Different generation boundary")
            r["start"] = start
    saved["verified"] = ev.fingerprint(saved)
    dest = a.folder / (a.mode + ".json")
    bench.r.save(dest, saved)
    print("verified", a.mode, phases, len(events), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    bench.check.COMMON.q.args(p)
    for name in ("root", "private", "folder"):
        p.add_argument(name, type=Path)
    p.add_argument("mode", choices=("auto", "prime"))
    p.set_defaults(git=True, profile="lossless-plus")
    run(p.parse_args())
