"""Keep one independent SHA-256 stream per request without storing the score history.

Use only for separate validation runs. Copying each full vocabulary row to
the CPU introduces synchronization and is deliberately excluded from timing.
"""

import hashlib

import torch

import accuracy
import evidence as ev
import record as r


class Logits:
    def __init__(self, n):
        self._hash = [hashlib.sha256() for _ in range(n)]
        self._argmax = [[] for _ in range(n)]
        self._closed = set()

    def __call__(self, index, row):
        ev.check(
            type(index) is int
            and 0 <= index < len(self._hash)
            and index not in self._closed
            and row.numel() == ev.V
            and row.dtype in (torch.bfloat16, torch.float32),
            "Unexpected logit row",
        )
        # The reference hashes a contiguous [length, vocabulary] FP32
        # array. Incremental hashing preserves order and signed zeros.
        scores = row.detach().view(ev.V).float().cpu()
        ev.check(bool(torch.isfinite(scores).all()), "Non-finite score")
        self._hash[index].update(accuracy.bits(scores).numpy())
        self._argmax[index].append(int(scores.argmax()))

    def close(self, index, count):
        ev.check(
            type(index) is int
            and 0 <= index < len(self._hash)
            and index not in self._closed
            and count == len(self._argmax[index])
            and count > 0,
            "Early or duplicate release",
        )
        self._closed.add(index)

    def digest(self, index, ids):
        ev.check(
            index in self._closed and self._argmax[index] == ids,
            "Unexpected greedy IDs",
        )
        return self._hash[index].hexdigest()


def proof(worker, prompts, limit, **kwargs):
    """Use the same independent checks and record schema as gpuwerk32_run."""
    final = {}
    scores = Logits(len(prompts))

    def observe(index, slot):
        ev.check(
            index not in final and slot.length == int(slot.position.item()),
            "Invalid cache boundary",
        )
        scores.close(index, slot.length - prompts[index].size(1) + 1)
        final[index] = r.cache_stamp(r.from_runner(slot, slot.length), slot.length)

    ids, empty = worker.generate_queue(
        prompts, limit, inspect_logits=scores, inspect_final=observe, **kwargs
    )
    ev.check(
        empty == [[] for _ in prompts] and len(final) == len(prompts),
        "Unexpected retained history or missing state",
    )
    results = []
    for index, (x, tokens) in enumerate(zip(prompts, ids, strict=True)):
        ev.cache_size(final[index], x.size(1) + len(tokens) - 1)
        results.append(
            {
                "tokens": len(tokens),
                "output": accuracy.digest(tokens),
                "eos": tokens[-1] in accuracy.EOS,
                "logits": scores.digest(index, tokens),
                "cache": final[index],
            }
        )
    return results, [
        [event[k] for k in ("slot", "first_step", "last_step")]
        for event in worker.events
    ]
