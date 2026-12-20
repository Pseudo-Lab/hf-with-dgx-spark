"""Stable route order within each expert, split into jobs of 32 or 64 slots."""

from functools import cache

import torch

from . import front, refine

WIDTHS = (256, 512, 1024)


def _name(n, expert_major, width=32):
    if type(expert_major) is not bool:
        raise TypeError("Choose a boolean job order")
    if (
        type(width) is not int
        or width not in (32, 64)
        or (width == 64 and not expert_major)
    ):
        raise ValueError("Choose expert-major ordering for 64-slot jobs")
    if width == 64:
        return f"broad_jobs_{n}"
    return f"expert_jobs_{n}" if expert_major else f"rank_jobs_{n}"


def _project(binding, labels, activation, *, expert_major=False, width=32):
    """Only private, live top-eight labels. No batched live mask."""
    if not (
        isinstance(labels, torch.Tensor)
        and labels.is_cuda
        and labels.ndim == 2
        and labels.shape[0] in WIDTHS
    ):
        raise ValueError("Expected 256, 512 or 1024 CUDA top-eight rows")
    n = len(labels)
    dev = torch.device("cuda", torch.cuda.current_device())
    refine._tensor(labels, (n, 8), torch.int64, dev, 8)
    if activation is not None:
        refine._tensor(activation, (n, 2048), torch.bfloat16, dev, 16)
    _, functions, launch = binding
    name = _name(n, expert_major, width)
    jobs = labels.new_empty(
        (256 + (n * 8 - 256) // width, width + 1), dtype=torch.int32
    )
    vectors = None
    if activation is None:
        # Only CTA zero executes. It never dereferences the last two arguments.
        launch(functions[name], 1, 1024, labels, jobs, labels, jobs)
    else:
        vectors = torch.empty_like(activation)
        launch(functions[name], 1 + n, 1024, labels, jobs, activation, vectors)
    front._hit(name)
    return jobs, vectors


@cache
@torch.inference_mode()
def _check(context, dev, expert_major=False, width=32):
    """One small deterministic check per context, outside graphs and requests."""
    from cuda.bindings import driver as cu

    binding = (*front._functions(context, dev.index), front._launch)
    for n in WIDTHS:
        status, threads = cu.cuFuncGetAttribute(
            cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            binding[1][_name(n, expert_major, width)],
        )
        if status != cu.CUresult.CUDA_SUCCESS or threads < 1024:
            raise RuntimeError("Insufficient resources for ranked jobs")
        ids = torch.arange(n * 8, device=dev, dtype=torch.long).view(n, 8)
        ids = (ids * 17) % 256
        ids[32:] = ids[32:] % 8
        x = (
            torch.arange(n * 2048, device=dev, dtype=torch.int32)
            .short()
            .view(n, 2048)
            .view(torch.bfloat16)
        )
        # Compare every slot, all padding and every raw activation bit,
        # including signed zero and non-finite BF16 payloads.
        raw, ref = front._gather(binding, ids, tile=32, activation=x)
        gold = front._compact(binding, raw)
        if width == 64:
            # Only the synthetic preflight reads slot IDs on the host.
            buckets = [[] for _ in range(256)]
            for j, expert in enumerate(ids.flatten().tolist()):
                buckets[expert].append(j)
            jobs = [
                [expert, *slots[start : start + 64]]
                for expert, slots in enumerate(buckets)
                for start in range(0, len(slots), 64)
            ]
            jobs.extend([[]] * (252 + n // 8 - len(jobs)))
            gold = ids.new_tensor(
                [job + [-1] * (65 - len(job)) for job in jobs], dtype=torch.int32
            )
        elif expert_major:
            # Preserve consecutive slices of a single expert and place
            # empty rows after expert 255. Only used in this startup check.
            key = gold[:, 0]
            gold = gold.index_select(
                0, torch.argsort(torch.where(key < 0, 256, key), stable=True)
            )
        actual, vec = _project(binding, ids, x, expert_major=expert_major, width=width)
        solo, _ = _project(binding, ids, None, expert_major=expert_major, width=width)
        if not (
            torch.equal(actual, gold)
            and torch.equal(solo, gold)
            and torch.equal(ref.view(torch.int16), vec.view(torch.int16))
        ):
            raise RuntimeError("Changed compact jobs or packed activation bits")
