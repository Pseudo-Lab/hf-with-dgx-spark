"""Probe the actual Qwen3.5 GB10 call path outside timed regions."""

import hashlib
import sys
from collections import Counter
from contextlib import contextmanager

import torch

ATLAS = "7f064fcd95d78738918f1f52894699e6566249c3"
FLA = "14c59d36abbf3a0762d10ea79f0d796bbfc436e2"
MAMBA = "d09bf9f3939df60dbe914f34c0201f42852c8c04"
EINOPS = "67e5a843493541a978112ba53c8fb53f331949b3"
MODEL = "7ac669b8fb476ba926491e3d1c39f9330d68dbed"
NAME = "autotrust/AutoTrust-Decider-Mini-9B"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def configure(arm):
    from transformers.integrations.hub_kernels import get_kernel_mapping_transformers

    require(arm in ("atlas", "fla"), "unrecognized arm")
    entries = get_kernel_mapping_transformers()["Qwen3_5GatedDeltaNet"]
    (device,) = [k for k in entries if getattr(k, "type", None) == "cuda"]
    props = device.properties
    mapping = entries[device]
    require(
        props.min_capability == props.max_capability == 121
        and mapping._repo_id == "Atlas-Inference/gdn"
        and mapping._revision == ATLAS,
        "Unexpected GDN mapping, inspect it before testing.",
    )
    if arm == "fla":
        del entries[device]
    return {"mapped": ATLAS, "removed": arm == "fla"}


def bits(tensor):
    t = tensor.contiguous().view(torch.uint8).cpu()
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


@contextmanager
def traced():
    """Count executed implementation bodies, including the pinned Hub revisions."""
    require(sys.getprofile() is None, "Run without another profiler")
    counts = Counter()
    names = {
        "_gdn_run",
        "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
        "causal_conv1d_fn",
        "causal_conv1d_update",
    }

    def record(frame, event, _):
        if event != "call":
            return
        code = frame.f_code
        if code.co_name not in names:
            return
        path = code.co_filename
        if "/snapshots/" in path:
            path = path.split("/snapshots/", 1)[1]
        else:
            path = path.rsplit("/", 1)[-1]
        counts[path + "#" + code.co_name] += 1

    sys.setprofile(record)
    try:
        yield counts
    finally:
        sys.setprofile(None)


def verify_calls(arm, counts, n, *, step=False):
    def seen(sha, func):
        return sum(
            v
            for k, v in counts.items()
            if k.startswith(sha + "/") and k.endswith("#" + func)
        )

    atlas = seen(ATLAS, "_gdn_run")
    chunk = seen(FLA, "chunk_gated_delta_rule")
    recurrent = seen(FLA, "fused_recurrent_gated_delta_rule")
    expected = (n, 0, 0) if arm == "atlas" else (0, 0, n) if step else (0, n, 0)
    require((atlas, chunk, recurrent) == expected, f"{arm}: wrong trace {dict(counts)}")


def cache_lengths(model, cache, expected):
    names = model.config.get_text_config().layer_types
    require(len(cache.layers) == len(names), "missing cache layers")
    lengths = [int(cache.get_seq_length(i)) for i in range(len(names))]
    require(
        all(x == expected for x in lengths),
        f"expected length {expected}, saw {lengths}",
    )
    for i, kind in enumerate(names):
        if kind == "linear_attention":
            require(cache.has_previous_state(i, state_idx=0), f"state missing at {i}")
    return lengths
