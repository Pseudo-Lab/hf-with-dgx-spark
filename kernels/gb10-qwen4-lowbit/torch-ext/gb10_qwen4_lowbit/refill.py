"""FIFO assignment of requests to a fixed GB10 batch graph.

Replacements overwrite completed slots. The optional compact tail only moves
active rows after the last admission. Every graph sees its own fixed prefix of
the same storage. A pending prompt is never advanced by another row.
"""

from time import perf_counter_ns

import torch

from . import drain, prefill_group
from .stream import _EOS


def _announce(channel, index, tokens):
    # Bounded values, no callback into the busy decoder. Report when every
    # (request index, first token ID) in this group is available on the CPU.
    if channel is not None:
        for j, t in enumerate(tokens, index):
            channel.put((j, t))
    return perf_counter_ns()


def _window(group, prompts, start, width, step, record, channel):
    """Prepare consecutive private states before assigning any decode slots."""
    from collections import deque

    runner = group.runner
    items = prompts[start : start + width]
    lengths = [p.size(1) for p in items]
    ready = deque()
    for a, b in prefill_group.spans(lengths, group.prefill_group):
        begin = perf_counter_ns()
        if b == a + 1:
            rows = [runner._prefill(items[a])]
        else:
            rows = prefill_group.packed(runner, items[a:b])
        picks = [runner._pick(row.logits, False, None) for row in rows]
        tokens = torch.cat(picks).flatten().tolist()
        now = _announce(channel, start + a, tokens)
        for i, (row, first, token) in enumerate(
            zip(rows, picks, tokens, strict=True), start + a
        ):
            if record is not None:
                record(i, row.logits)
            ready.append((i, row.cache, first, token, begin, now, step))
        del rows, row
    return ready


def run(
    group,
    prompts,
    count,
    save,
    *,
    prefill_ahead=0,
    first_tokens=None,
    token_stream=None,
    emit_groups=False,
    inspect_final=None,
    inspect_logits=None,
):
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
    ready = None

    def record(index, scores):
        # Never expose a view of an active slot or prefill output. The
        # observer can hash or overwrite its copy before argmax runs.
        if inspect_logits is None:
            recorded[index].append(scores.clone())
        else:
            inspect_logits(index, scores.clone())

    def commit(slot, token, when):
        index = owners[slot]
        ids[index].append(token)
        if (first_tokens is not None or prefill_ahead) and len(ids[index]) == 2:
            events[index]["second_ns"] = when
        done = token in _EOS or len(ids[index]) == count
        if token_stream is not None:
            token_stream.put((index, token, done))
        if done:
            events[index].update(last_ns=when, last_step=step)
            if (plan := getattr(group, "_state_plan", None)) is not None:
                plan.finish()
            if inspect_final is not None:
                inspect_final(index, group.slots[slot])
            owners[slot] = None

    while True:
        # Process the entire current wave before reusing a slot which
        # emitted EOS on the very first token. Fresh prompts stay in FIFO order.
        free = [j for j, key in enumerate(owners) if key is None]
        while next_id < len(prompts) and free:
            batch = free[: len(prompts) - next_id]
            if prefill_ahead:
                for j in batch:
                    if not ready:
                        ready = _window(
                            group,
                            prompts,
                            next_id,
                            prefill_ahead,
                            step,
                            record if save else None,
                            first_tokens,
                        )
                    i, cache, first, t, begin_ns, first_ns, prepared_step = (
                        ready.popleft()
                    )
                    if i != next_id:
                        raise RuntimeError("Unexpected prompt order")
                    events.append(
                        {
                            "slot": j,
                            "start_ns": begin_ns,
                            "first_ns": first_ns,
                            "prepared_step": prepared_step,
                            "admit_ns": perf_counter_ns(),
                            "first_step": step,
                        }
                    )
                    group.slots[j]._load(cache, prompts[i].size(1))
                    group.tokens[j : j + 1].copy_(first)
                    del cache, first
                    owners[j] = i
                    next_id += 1
                    commit(j, t, first_ns)
                free = [j for j, key in enumerate(owners) if key is None]
                continue
            picks = []

            def begin(slot, step=step):
                events.append(
                    {"slot": slot, "start_ns": perf_counter_ns(), "first_step": step}
                )

            admitted = prompts[next_id : next_id + len(batch)]
            cuts = {len(batch)}
            if emit_groups:
                cuts = {
                    b
                    for _, b in prefill_group.spans(
                        [x.size(1) for x in admitted], group.prefill_group
                    )
                }
            initial = prefill_group.load(group, batch, admitted, begin)
            start = 0
            for stop, (j, logits) in enumerate(zip(batch, initial, strict=True), 1):
                if save:
                    record(next_id, logits)
                first = runner._pick(logits, False, None)
                group.tokens[j : j + 1].copy_(first)
                picks.append(first)
                owners[j] = next_id
                next_id += 1
                del logits
                if stop in cuts:
                    tokens = torch.cat(picks).flatten().tolist()
                    when = _announce(first_tokens, next_id - len(tokens), tokens)
                    for slot, t in zip(batch[start:stop], tokens, strict=True):
                        events[owners[slot]]["first_ns"] = when
                        commit(slot, t, when)
                    start = stop
                    picks.clear()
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
                if (plan := getattr(group, "_state_plan", None)) is not None:
                    plan.finish()
                slot._load(idle_cache, 1)
                group.tokens[j].fill_(1)
        if any(slot.length >= runner.capacity for slot in group.slots):
            raise RuntimeError("Refill exceeded the private cache")
        if group._live is not None:
            group._mask_trace = root._mask_trace
            group._sync_live(key is not None for key in owners)
        if (plan := getattr(group, "_state_plan", None)) is None:
            group.graph.replay()
        else:
            plan.replay(group.graph)
        scores = group._score(save)
        if save:
            for j, index in enumerate(owners):
                if index is not None:
                    record(index, scores[j : j + 1])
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
