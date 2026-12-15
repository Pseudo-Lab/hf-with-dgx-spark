"""Optional local RadixArk DFlash2 proposals for the GB10 greedy verifier.

Only the frozen auxiliary safetensors are read. Four masks are not interchangeable:
target causal, prior accepted draft context, eight-position draft noise, and EOS.
The verifier never receives draft scores, and no draft key lives in its cache.
"""

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F

from . import shortlist
from .draft import Predictor, Proposal, _draft_head
from .loader import _Shards

REVISION = "162f0a55c9d0649a91eaf7d4514df15f6c5c95c8"
DIGEST = "50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d"


@torch.inference_mode(False)
@torch.no_grad()
def load_dflash(root, draft_root, *, depth=7, adaptive=False):
    """Use only RadixArk/Qwen4-35B-A3B-Dflash2 at the qualified blob hash."""
    from safetensors.torch import load_file

    if type(depth) is not int or not 1 <= depth <= 7:
        raise ValueError("Use 1 to 7 parallel proposals")
    if type(adaptive) is not bool or (adaptive and depth != 7):
        raise ValueError("Adaptive selection requires a seven-slot parallel draft")
    path = Path(draft_root) / "model.safetensors"
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGEST:
            raise ValueError("Expected the pinned Qwen4 DFlash2 weights")
    device = torch.device("cuda", torch.cuda.current_device())
    params = load_file(path, device=str(device))
    network = torch.nn.Module()
    network.names = tuple(sorted(params))
    for i, name in enumerate(network.names):
        network.register_buffer(f"tensor_{i}", params[name])
    return Proposal(
        network.eval(),
        _draft_head(_Shards(Path(root)), device),
        depth,
        "dflash",
        adaptive,
    )


def _rms(x, w):
    return F.rms_norm(x, (w.numel(),), w, 1e-6)


def _filter(x, delta, base):
    # Every convolution sees only the noisy block. The anchor's left pad is 0.
    y = x.view(1, 8, 128, 16)
    lag = F.pad(y[:, :-1], (0, 0, 0, 0, 1, 0))
    u, v = base.view(2, 128, 16)
    return (
        (u + delta[:, :, 0, :, None]) * y + (v + delta[:, :, 1, :, None]) * lag
    ).flatten(-2)


def _project(w, z, kind, angles=None):
    key = f"self_attn.{kind}"
    x = F.linear(z, w[key + "_proj.weight"]).unflatten(
        -1, (16 if kind == "q" else 2, 128)
    )
    if angles is not None:
        a, b = _rms(x, w[key + "_norm.weight"]).chunk(2, -1)
        c, s = angles
        x = torch.cat([a * c - b * s, b * c + a * s], dim=-1)
    return x.transpose(1, 2)


def _start(w, x, kind):
    norm = "input_layernorm" if kind == "attention" else "post_attention_layernorm"
    z = _rms(x, w[norm + ".weight"])
    name = kind + "_conv."
    shifts = F.linear(z, w[name + "kernel_projection.weight"]).view(1, 8, 2, 2, 128)
    base = w[name + "base_kernel"]
    return _filter(z, shifts[:, :, 0], base[0]), (x, shifts[:, :, 1], base[1])


def _end(y, params):
    x, delta, base = params
    return x + _filter(y, delta, base)


# The target always decides. This rule can only affect the amount of
# speculative work. It does not consume any scores from the verifier.
WIDTHS = (2, 3, 4, 6, 8)


def width_for(confidence, room):
    """Maximize an estimate of committed tokens per unit of target time.

    Treat conditional proposal probabilities as a proxy for agreement.
    A 512-channel shared expert and the large dense projections are read
    once, but more positions cost additional routed experts and state work.
    Use a fixed marginal cost of 8% per extra position. There is no fitted
    prompt classifier and no extra proposal or target forward pass.
    """
    if len(confidence) != 7 or room < 2:
        raise ValueError("Need a complete draft and at least two free positions")
    mean = 1.0
    prefix = 1.0
    winner, score = 2, 0.0
    for depth, p in enumerate(confidence, start=1):
        if depth >= room:
            break
        if not 0 <= p <= 1:
            return 2
        prefix *= p
        mean += prefix
        if depth + 1 in WIDTHS:
            rate = mean / (1 + 0.08 * (depth - 1))
            if rate > score:
                winner, score = depth + 1, rate
    return winner


class Parallel(Predictor):
    # The following block's attention input exposes a 2048-wide result for
    # each of the checkpoint taps at zero-based layers 19, 23, 27, 31, 35.
    taps = (20, 24, 28, 32, 36)

    def __init__(self, runner, draft):
        self.runner = runner
        self.device = runner.device
        self.position = runner.position
        self.head = draft.head
        self.width = draft.depth + 1
        self.depth = draft.depth
        self.adaptive = draft.adaptive
        self.weights = dict(
            zip(draft.network.names, draft.network.buffers(), strict=True)
        )
        self.layers = []
        for i in range(5):
            prefix = f"layers.{i}."
            self.layers.append(
                {
                    k.removeprefix(prefix): v
                    for k, v in self.weights.items()
                    if k.startswith(prefix)
                }
            )
        self.h = torch.zeros(
            1, self.width, 10240, dtype=torch.bfloat16, device=self.device
        )
        self.tokens = torch.ones(1, self.width, device=self.device, dtype=torch.long)
        self.noise = torch.full((1, 8), 248077, device=self.device, dtype=torch.long)
        # DFlash2 attends to a private window of previously verified positions.
        # Its eight proposal slots never overwrite any committed key or value.
        self.capacity = min(2048, runner.capacity)
        self.keys = self.h.new_zeros((5, 1, 2, self.capacity + 8, 128))
        self.values = torch.zeros_like(self.keys)
        self.absolute = torch.arange(runner.capacity + 8, device=self.device)
        self.locations = self.absolute[: self.capacity + 8]
        self.slots = self.locations[:8]
        self.masked = self.locations >= self.capacity
        frequency = (1e7) ** (
            -torch.arange(0, 128, 2, device=self.device).float() / 128
        )
        angles = self.absolute[:, None, None] * frequency
        self.cos = angles.cos().bfloat16()
        self.sin = angles.sin().bfloat16()
        self.capture()

    def angles(self, p):
        return self.cos.index_select(0, p), self.sin.index_select(0, p)

    def prime(self, hidden, ids):
        n = ids.size(1) - 1
        live = min(self.capacity, n)
        if n < self.capacity:
            self.keys.zero_()
            self.values.zero_()
        if live:
            self.context(hidden[:, -1 - live : -1], self.absolute[n - live : n])
        self.h[:, :1].copy_(hidden[:, -1:])

    def context(self, hidden, positions):
        x = _rms(
            F.linear(hidden, self.weights["fc.weight"]),
            self.weights["hidden_norm.weight"],
        )
        theta = self.angles(positions)
        # The RoPE angle uses the absolute index. Only storage wraps.
        if self.capacity < self.runner.capacity:
            positions = positions % self.capacity
        for i, w in enumerate(self.layers):
            self.keys[i].index_copy_(2, positions, _project(w, x, "k", theta))
            self.values[i].index_copy_(2, positions, _project(w, x, "v"))

    def select(self, z, token):
        scores = self.head.project(z)
        scores.index_fill_(1, self.runner.eos, -torch.inf)
        values, ids = shortlist.select(self.runner, z, scores, 16)
        w = self.weights
        previous = torch.cat([token.reshape(1, 1).expand(1, 16), ids[:-1]])
        a = F.embedding(previous, w["candidate_selector.predecessor_codebook"])
        b = F.embedding(ids, w["candidate_selector.successor_codebook"])
        g = F.linear(z, w["candidate_selector.hidden_projection.weight"])
        pair = (g[:, None] * a) @ b.transpose(-1, -2) + values[:, None]
        best = token.new_zeros((1,))
        proposals = []
        rows = []
        for i in range(self.depth):
            values = pair[i].index_select(0, best)
            best = values.argmax(-1)
            proposals.append(ids[i].index_select(0, best))
            if self.adaptive:
                rows.append(values)
        guesses = torch.stack(proposals)
        if self.adaptive:
            confidence = (torch.cat(rows).float() / 1.5).softmax(-1).amax(-1)
            return guesses, confidence
        return guesses

    def body(self, n):
        start = self.position
        self.context(self.h[:, :n], start - n + self.slots[:n])
        token = self.tokens[:, n - 1 : n]
        self.noise[:, :1].copy_(token)
        h = self.runner.text.embed_tokens(self.noise)
        theta = self.angles(start + self.slots)
        # No future target information is present. All eight draft slots
        # contain either the anchor or the fixed mask token at the input.
        keep = (self.masked | (self.locations < start)).view(1, 1, 1, -1)
        for i, w in enumerate(self.layers):
            z, params = _start(w, h, "attention")
            q = _project(w, z, "q", theta)
            self.keys[i, :, :, self.capacity :].copy_(_project(w, z, "k", theta))
            self.values[i, :, :, self.capacity :].copy_(_project(w, z, "v"))
            y = F.scaled_dot_product_attention(
                q, self.keys[i], self.values[i], attn_mask=keep, enable_gqa=True
            )
            h = _end(
                F.linear(y.transpose(1, 2).flatten(-2), w["self_attn.o_proj.weight"]),
                params,
            )
            z, params = _start(w, h, "mlp")
            gate = F.silu(F.linear(z, w["mlp.gate_proj.weight"]))
            mid = gate * F.linear(z, w["mlp.up_proj.weight"])
            h = _end(F.linear(mid, w["mlp.down_proj.weight"]), params)
        return self.select(
            _rms(h[0, 1 : self.width], self.weights["norm.weight"]), token
        )
