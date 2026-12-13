import torch
from torch import nn

from .op import rms_norm_gated


class RMSNormGated(nn.Module):
    """Forward replacement for Qwen4MoeTextRMSNormGated."""

    has_backward = False
    weight: torch.Tensor
    variance_epsilon: float
    activation: str

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return rms_norm_gated(
            hidden_states, gate, self.weight, self.variance_epsilon, self.activation
        )


__all__ = ["RMSNormGated"]
