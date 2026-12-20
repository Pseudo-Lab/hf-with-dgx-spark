"""Stable routes within each 32-slot job. Only the order of complete jobs can change."""

from functools import cache

import torch

from . import front, refine

WIDTHS = (256, 512, 1024)


def _name(n, expert_major):
    if type(expert_major) is not bool:
        raise TypeError("Choose a boolean job order")
    return f"expert_jobs_{n}" if expert_major else f"rank_jobs_{n}"


def _project(binding, labels, activation, *, expert_major=False):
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
    name = _name(n, expert_major)
    jobs = labels.new_empty((front._job_bound(n * 8), 33), dtype=torch.int32)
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
def _check(context, dev, expert_major=False):
    """One small deterministic check per context, outside graphs and requests."""
    from cuda.bindings import driver as cu

    binding = (*front._functions(context, dev.index), front._launch)
    for n in WIDTHS:
        status, threads = cu.cuFuncGetAttribute(
            cu.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK,
            binding[1][_name(n, expert_major)],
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
        if expert_major:
            # Preserve consecutive slices of a single expert and place
            # empty rows after expert 255. Only used in this startup check.
            key = gold[:, 0]
            gold = gold.index_select(
                0, torch.argsort(torch.where(key < 0, 256, key), stable=True)
            )
        actual, vec = _project(binding, ids, x, expert_major=expert_major)
        solo, _ = _project(binding, ids, None, expert_major=expert_major)
        if not (
            torch.equal(actual, gold)
            and torch.equal(solo, gold)
            and torch.equal(ref.view(torch.int16), vec.view(torch.int16))
        ):
            raise RuntimeError("Changed compact jobs or packed activation bits")
