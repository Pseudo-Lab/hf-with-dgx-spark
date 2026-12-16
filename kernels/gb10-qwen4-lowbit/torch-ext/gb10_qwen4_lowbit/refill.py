"""FIFO assignment of requests to a fixed GB10 batch graph.

Replacements overwrite completed slots. The optional compact tail only moves
active rows after the last admission. Every graph sees its own fixed prefix of
the same storage. A pending prompt is never advanced by another row.
"""

from time import perf_counter_ns

import torch

from . import drain, prefill_group
from .stream import _EOS


def run(group, prompts, count, save):
    root = group
    transitions = []
    runner = group.runner
    owners = [None] * group.width
    ids = [[] for _ in prompts]
    recorded = [[] for _ in prompts]
    events = []
    next_id = 0
    step = 0
    idle_cache = None

    def commit(slot, token, when):
        index = owners[slot]
        ids[index].append(token)
        if token in _EOS or len(ids[index]) == count:
            events[index].update(last_ns=when, last_step=step)
            owners[slot] = None

    while True:
        # Process the entire current wave before reusing a slot which
        # emitted EOS on the very first token. Fresh prompts stay in FIFO order.
        free = [j for j, key in enumerate(owners) if key is None]
        while next_id < len(prompts) and free:
            batch = free[: len(prompts) - next_id]
            picks = []

            def begin(slot, step=step):
                events.append(
                    {"slot": slot, "start_ns": perf_counter_ns(), "first_step": step}
                )

            initial = prefill_group.load(
                group, batch, prompts[next_id : next_id + len(batch)], begin
            )
            for j, logits in zip(batch, initial, strict=True):
                if save:
                    recorded[next_id].append(logits.clone())
                first = runner._pick(logits, False, None)
                group.tokens[j : j + 1].copy_(first)
                picks.append(first)
                owners[j] = next_id
                next_id += 1
                del logits
            tokens = torch.cat(picks).flatten().tolist()
            when = perf_counter_ns()
            for j, t in zip(batch, tokens, strict=True):
                events[owners[j]]["first_ns"] = when
                commit(j, t, when)
            free = [j for j, key in enumerate(owners) if key is None]

        if all(key is None for key in owners):
            break

        if root._tails and next_id == len(prompts):
            group, owners = drain.compact(
                group, owners, root._tails, transitions, step, verify=save
            )
            free = [j for j, key in enumerate(owners) if key is None]

        # When the queue drains a finished, short answer can leave a
        # full-length prefix beside a continuing slot. Never replay a graph
        # with an out-of-range write, even if this slot's result is discarded.
        for j in free:
            slot = group.slots[j]
            if slot.length >= runner.capacity:
                if idle_cache is None:
                    seed = group.tokens.new_ones((1, 1))
                    idle_cache = runner._prefill(seed).cache
                slot._load(idle_cache, 1)
                group.tokens[j].fill_(1)
        if any(slot.length >= runner.capacity for slot in group.slots):
            raise RuntimeError("Refill exceeded the private cache")
        if group._live is not None:
            group._mask_trace = root._mask_trace
            group._sync_live(key is not None for key in owners)
        group.graph.replay()
        scores = group._score(save)
        if save:
            for j, index in enumerate(owners):
                if index is not None:
                    recorded[index].append(scores[j : j + 1].clone())
        group.tokens.copy_(runner._pick(scores, False, None))
        tokens = group.tokens.flatten().tolist()
        when = perf_counter_ns()
        step += 1
        for j, slot in enumerate(group.slots):
            slot.length += 1
            if owners[j] is not None:
                commit(j, tokens[j], when)

    root.events = events
    root.queue_steps = step
    root.transitions = transitions
    return ids, recorded
