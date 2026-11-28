"""Rede Q: Conv3d sobre o volume egocêntrico + vetor escalar -> MLP -> 6 Q-values.

Conv3d(5->32, 3x3x3, pad 1) -> Conv3d(32->64, 3x3x3, pad andar 0) -> flatten + vetor -> MLP 256 -> 6.
"""

from __future__ import annotations

import torch
from torch import nn

from ..config import N_ACTIONS, N_CHANNELS, VEC_DIM


class QNet(nn.Module):
    def __init__(
        self,
        view_shape: tuple[int, int, int, int] = (N_CHANNELS, 3, 7, 7),
        vec_dim: int = VEC_DIM,
        n_actions: int = N_ACTIONS,
        hidden: int = 256,
    ):
        super().__init__()
        c, d, h, w = view_shape
        self.conv = nn.Sequential(
            nn.Conv3d(c, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            # sem padding no eixo dos andares: 3 andares -> 1 (mistura abaixo/atual/acima).
            # Mesmo campo receptivo útil e ~2x mais rápido na CPU que manter os 3 andares.
            nn.Conv3d(32, 64, kernel_size=3, padding=(0, 1, 1)),
            nn.ReLU(),
            nn.Flatten(),
        )
        flat = 64 * (d - 2) * h * w
        self.head = nn.Sequential(
            nn.Linear(flat + vec_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, view: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        return self.head(torch.cat([self.conv(view), vec], dim=1))
