"""Coordinate one caller's optional exact prefill caches for a serial CLI run."""

from collections import Counter
from contextlib import contextmanager, nullcontext


def validate(args, packed):
    budget = args.delta_prefix_mib
    if not args.reuse_prefix:
        if budget is not None:
            raise ValueError("Use --delta-prefix-mib with --reuse-prefix")
        return None
    if args.batch_size != 1 or args.prefill_graph or args.engine == "classic":
        raise ValueError("Prefix reuse needs one stream and no prefill graphs")
    if (
        not (args.rust_experts or packed)
        or args.rust_paired_experts
        or args.rust_h16
        or args.rust_cyclic
    ):
        raise ValueError(
            "Use --reuse-prefix with the regular --rust-experts layout "
            "or supported W3/P4 projections"
        )
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("Expected a nonnegative DeltaNet budget in MiB")
    return (6144 if budget is None else budget) << 20


def check_lengths(lengths):
    if len(lengths) < 2 or any(not 13 <= n <= 32768 for n in lengths):
        raise ValueError(
            "Provide at least two prompts of 13..32768 tokens from one trusted session"
        )


@contextmanager
def session(runner, attn, budget):
    """Retain intermediate tensors only until the end of this with-block.

    Expert reuse checks routed rows. Each attention layer separately
    validates its own inputs. Never reuse a generated response or KV cache.
    """
    with (
        runner.reuse_expert_rows(compact=True) as experts,
        attn.reuse_qsa() as attention,
        attn.reuse_delta(max_bytes=budget, compact=True)
        if budget
        else nullcontext([]) as delta,
    ):
        seen = 0
        q_start = d_start = 0
        q_bytes = {}
        d_bytes = {}

        def report():
            nonlocal seen, q_start, d_start
            if len(experts) != seen + 1:
                raise RuntimeError("Expected one fresh prefill per request")
            qsa = attention[q_start:]
            states = delta[d_start:]
            seen, q_start, d_start = len(experts), len(attention), len(delta)
            expert = experts[-1]
            q_bytes.update((x.layer, x.storage) for x in qsa)
            d_bytes.update((x.layer, x.storage) for x in states)
            retained = {
                "experts": expert.anchor_bytes,
                "qsa": sum(q_bytes.values()),
                "delta": sum(d_bytes.values()),
            }
            if retained["delta"] > budget:
                raise RuntimeError("Exceeded retained DeltaNet budget")
            return {
                "request": seen,
                "stored_bytes": retained,
                "expert_rows": expert.hits,
                "expert_bypassed": expert.bypassed,
                "qsa_rows": sum(x.rows for x in qsa),
                "delta_rows": sum(x.rows for x in states),
                "delta_actions": dict(Counter(x.action for x in states)),
            }

        yield report
