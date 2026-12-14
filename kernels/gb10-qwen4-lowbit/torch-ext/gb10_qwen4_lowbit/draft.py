"""Local, optional draft models. Only the verifier determines the answer."""

from dataclasses import dataclass
from pathlib import Path

import torch

from . import rough, shortlist
from .loader import _Shards


@dataclass(frozen=True)
class Proposal:
    network: torch.nn.Module
    head: torch.nn.Module
    depth: int
    kind: str = "mtp"
    adaptive: bool = False

    @property
    def nbytes(self):
        return (
            sum(t.nbytes for t in self.network.state_dict().values()) + self.head.nbytes
        )


def _draft_head(reader, device):
    # A separate low-cost vocabulary projection for proposals only. It is
    # never installed on the target, including on the first or final step.
    w = reader.tensor("lm_head.weight", (248320, 2048), torch.bfloat16).to(device)
    return rough.Rough(w)


@torch.inference_mode(False)
@torch.no_grad()
def load_mtp(root, *, depth=1):
    """Load the 31 native MTP tensors and a separate two-bit proposal head."""
    from transformers import AutoConfig
    from transformers.models.qwen4_moe import modeling_qwen4_moe as m

    if type(depth) is not int or not 1 <= depth <= 3:
        raise ValueError("Use one, two or three proposed MTP tokens")
    device = torch.device("cuda", torch.cuda.current_device())
    root = Path(root)
    reader = _Shards(root)
    cfg = AutoConfig.from_pretrained(root, local_files_only=True).text_config
    if cfg.hidden_size != 2048 or cfg.num_hidden_layers != 40 or cfg.num_experts != 256:
        raise ValueError("Expected Qwen/Qwen4-35B-A3B")
    cfg._attn_implementation = "sdpa"
    cfg._experts_implementation = "auto"
    with torch.device("meta"):
        mt = torch.nn.Module()
        # The checkpoint's single draft layer is a full-attention layer.
        mt.layers = torch.nn.ModuleList([m.Qwen4MoeTextDecoderLayer(cfg, 3)])
        mt.hyper_connection_mixer = m.Qwen4MoeTextGatedResidual(cfg, use_combine=False)
        mt.fc_hidden = torch.nn.Linear(2048, 2048, bias=False)
        mt.fc_embedding = torch.nn.Linear(2048, 2048, bias=False)
        mt.pre_fc_norm_hidden = m.Qwen4MoeTextRMSNorm(8192, eps=cfg.rms_norm_eps)
        mt.pre_fc_norm_embedding = m.Qwen4MoeTextRMSNorm(2048, eps=cfg.rms_norm_eps)
    keys = {name for name in reader.files if name.startswith("mtp.")}
    shapes = mt.state_dict()
    if len(keys) != 31 or keys != {"mtp." + name for name in shapes}:
        raise ValueError("Unexpected draft layer layout")
    reader.remaining.update(keys)
    state = {
        name: reader.tensor("mtp." + name, param.shape, torch.bfloat16).to(device)
        for name, param in shapes.items()
    }
    mt.load_state_dict(state, assign=True, strict=True)
    mt.rope = m.Qwen4MoeTextRotaryEmbedding(cfg).to(device)
    return Proposal(mt.eval(), _draft_head(reader, device), depth)


class Predictor:
    """Maintain only the shifted, already verified prefix in the draft cache."""

    taps = ()

    def __init__(self, runner, draft):
        self.runner = runner
        self.head = draft.head
        self.depth = draft.depth
        self.width = draft.depth + 1
        self.mt = draft.network
        self.layer = self.mt.layers[0]
        self.l = self.layer.self_attn
        self.position = runner.position
        self.device = runner.device
        self.keys = torch.zeros(
            1, 2, runner.capacity, 256, device=self.device, dtype=torch.bfloat16
        )
        self.values = torch.zeros_like(self.keys)
        self.h = self.keys.new_zeros((1, self.width, 8192))
        self.tokens = torch.ones(1, self.width, device=self.device, dtype=torch.long)
        self.positions = torch.arange(runner.capacity, device=self.device)
        self.capture()

    def context(self, hidden, tokens, pos):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            apply_rotary_pos_emb,
        )

        n = hidden.size(1)
        mt = self.mt
        emb = self.runner.text.embed_tokens(tokens)
        hs = mt.pre_fc_norm_hidden(hidden).view(1, n, 4, 2048)
        esim = mt.fc_embedding(mt.pre_fc_norm_embedding(emb))
        inp = (mt.fc_hidden(hs) + esim.unsqueeze(-2)).flatten(-2)
        x, res, factors = self.layer.attn_hyper_connection(inp)
        v = self.l.v_proj(x).view(1, n, 2, 256).transpose(1, 2)
        k = self.l.k_proj(x).view(1, n, 2, 256)
        angles = mt.rope(emb, pos.view(1, 1, n))
        k = apply_rotary_pos_emb(self.l.k_norm(k).transpose(1, 2), None, *angles)
        self.keys.index_copy_(2, pos, k)
        self.values.index_copy_(2, pos, v)
        return x[:, -1:], res[:, -1:], factors[:, -1:], tuple(z[:, -1:] for z in angles)

    def prime(self, hidden, ids):
        n = hidden.size(1) - 1
        if n:
            self.context(hidden[:, :n], ids[:, 1:], self.positions[:n])
        self.h[:, :1].copy_(hidden[:, -1:])

    def body(self, n):
        pos = self.position - n + self.positions[:n]
        inputs = self.context(self.h[:, :n], self.tokens[:, :n], pos)
        guesses = []
        pos = pos[-1:]
        for i in range(self.depth):
            token, hidden = self.step(*inputs, pos)
            guesses.append(token)
            if i + 1 < self.depth:
                pos = pos + 1
                inputs = self.context(hidden, token, pos)
        return guesses[0] if self.depth == 1 else torch.cat(guesses, dim=0)

    def step(self, x, res, factors, angles, pos):
        from transformers.models.qwen4_moe.modeling_qwen4_moe import (
            apply_rotary_pos_emb,
        )

        attention = self.runner.attention
        q, gate = self.l.q_proj(x).view(1, 1, 16, 512).chunk(2, -1)
        q = apply_rotary_pos_emb(self.l.q_norm(q).transpose(1, 2), None, *angles)
        y = attention.bounded._attention(q, self.keys, self.values, pos)
        out = self.l.o_proj(attention.gates.attention_output(y, gate))
        x = res + (out.unsqueeze(-2) * factors.unsqueeze(-1)).flatten(-2)
        x, res, factors = self.layer.mlp_hyper_connection(x)
        y = self.layer.mlp(x)
        end = res + (y.unsqueeze(-2) * factors.unsqueeze(-1)).flatten(-2)
        z = self.mt.hyper_connection_mixer(end)
        scores = self.head.project(z)
        scores.index_fill_(1, self.runner.eos, -torch.inf)
        return shortlist.select(self.runner, z, scores, 1), end

    def capture(self):
        self.graphs = {}
        self.predictions = {}
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(self.runner.stream)
        with torch.cuda.stream(stream):
            for n in range(1, self.width + 1):
                self.body(n)
        self.runner.stream.wait_stream(stream)
        for n in range(1, self.width + 1):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.predictions[n] = self.body(n)
            self.graphs[n] = graph

    def predict(self, n):
        self.graphs[n].replay()
        return self.predictions[n]

    def remember(self, features, picks, n):
        self.tokens[:, :n].copy_(picks[:n].view(1, n))
        self.h[:, :n].copy_(features[:n].view(1, n, -1))
