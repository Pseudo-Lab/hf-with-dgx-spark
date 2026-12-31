"""Opt-in startup budget for PyTorch on a unified-memory Linux GB10.

This is a ceiling on this process's CUDA caching allocator, not a reservation
of host pages. File mappings, CPU allocations and other applications can still
change the available physical memory after the snapshot.
"""

import math
from pathlib import Path

GIB = 1 << 30
MIB = 1 << 20


def available(path=Path("/proc/meminfo")):
    for line in path.read_text().splitlines():
        if line.startswith("MemAvailable:"):
            fields = line.split()
            if len(fields) == 3 and fields[2] == "kB" and fields[1].isdigit():
                return int(fields[1]) << 10
    raise ValueError("Missing Linux MemAvailable in kB")


def group_free(proc=Path("/proc/self/cgroup"), root=Path("/sys/fs/cgroup")):
    """Apply visible cgroup v2 hard limits as well as the system estimate.

    Account conservatively for all charged pages including reclaimable cache.
    The root cgroup has no memory.max. Namespaces can hide further ancestors.
    """
    if not proc.is_file():
        return None
    entry = next(
        (s[3:] for s in proc.read_text().splitlines() if s.startswith("0::")), None
    )
    if entry is None:
        return None
    path = Path(entry)
    if not path.is_absolute() or ".." in path.parts:
        raise ValueError("Cannot resolve the current cgroup v2 path")
    limits = []
    for place in (path, *path.parents):
        node = root / place.relative_to("/")
        limit = node / "memory.max"
        if not limit.is_file():
            continue
        hard = limit.read_text().strip()
        if hard == "max":
            continue
        current = (node / "memory.current").read_text().strip()
        if not hard.isdigit() or not current.isdigit():
            raise ValueError("Invalid cgroup v2 memory counter")
        limits.append(max(0, int(hard) - int(current)))
    return min(limits, default=None)


def plan(reserve_gib, mem, group, total, fraction, reserved):
    if type(reserve_gib) is not int or reserve_gib <= 0:
        raise ValueError("Pass a positive integer to --reserve-gib")
    if (
        any(type(v) is not int or v < 0 for v in (mem, total, reserved))
        or not total
        or group is not None
        and (type(group) is not int or group < 0)
        or not 0 < fraction <= 1
    ):
        raise ValueError("Invalid available memory or CUDA allocator limit")
    reserve = reserve_gib * GIB
    headroom = mem if group is None else min(mem, group)
    old = math.floor(total * fraction)
    # Conservatively use the free estimate as a total budget. We do not
    # credit existing CUDA reservations or increase a previous ceiling.
    target = min(old, (headroom - reserve) // MIB * MIB)
    if target < reserved + MIB:
        raise ValueError("Insufficient memory for --reserve-gib before model loading")
    return {
        "reserve_bytes": reserve,
        "available_bytes": mem,
        "cgroup_remaining_bytes": group,
        "device_bytes": total,
        "previous_limit_bytes": old,
        "limit_bytes": target,
    }


def apply(cuda, reserve_gib):
    """Run once in the dedicated CLI process, before allocating model tensors."""
    device = cuda.current_device()
    if cuda.memory.get_allocator_backend() != "native":
        raise ValueError("--reserve-gib requires the native PyTorch CUDA allocator")
    props = cuda.get_device_properties(device)
    if (props.major, props.minor) != (12, 1) or "GB10" not in props.name:
        raise ValueError("--reserve-gib targets the Linux GB10 shared memory system")
    total = props.total_memory
    prior = cuda.memory.get_per_process_memory_fraction(device)
    limits = plan(
        reserve_gib,
        available(),
        group_free(),
        total,
        prior,
        cuda.memory_reserved(device),
    )
    target = limits["limit_bytes"]
    if target < limits["previous_limit_bytes"]:
        cuda.memory.set_per_process_memory_fraction(min(prior, target / total), device)
    effective = math.floor(cuda.memory.get_per_process_memory_fraction(device) * total)
    if not target - 1 <= effective <= target:
        raise RuntimeError("Could not verify the requested CUDA allocator limit")
    limits["limit_bytes"] = effective
    return limits


def report(cuda, limits):
    return dict(
        limits,
        peak_reserved_bytes=cuda.max_memory_reserved(),
        peak_allocated_bytes=cuda.max_memory_allocated(),
    )
