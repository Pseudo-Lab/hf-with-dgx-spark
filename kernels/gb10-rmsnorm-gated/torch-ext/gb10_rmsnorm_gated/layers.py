import torch
from torch import nn

from .exact import rms_norm_gated_exact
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


class RMSNormGatedExact(nn.Module):
    """Ordered kernel with a per-call eager bit check and correction."""

    has_backward = False

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return rms_norm_gated_exact(
            hidden_states, gate, self.weight, self.variance_epsilon, self.activation
        )


class RMSNormGatedOrdered(nn.Module):
    """Single-launch ordered kernel, without the per-call eager check."""

    has_backward = False

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        return rms_norm_gated_exact(
            hidden_states,
            gate,
            self.weight,
            self.variance_epsilon,
            self.activation,
            checked=False,
        )


__all__ = ["RMSNormGated", "RMSNormGatedExact", "RMSNormGatedOrdered"]
