import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
from typing import Union
from models.registry import register_model
from layers.MambaBlock import MambaConfig, RMSNorm, ResidualBlock


@register_model
class Mamba(nn.Module):
    def __init__(
        self,
        enc_in: int,
        d_model: int = 32,
        n_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        pred_steps: int = 6,
        **kwargs
    ):
        super().__init__()
        self.embedding = nn.Sequential(
            nn.Linear(enc_in, d_model), nn.GELU(), RMSNorm(d_model)
        )

        config = MambaConfig(
            d_model=d_model,
            n_layers=n_layers,
            d_state=d_state,
            d_conv=d_conv,
            expand_factor=expand,
        )
        self.layers = nn.ModuleList([ResidualBlock(config) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)
        self.head = nn.Linear(d_model, pred_steps)

    def forward(self, x):
        # x: (B, C, L)
        x = x.permute(0, 2, 1)  # -> (B, L, C)
        x = self.embedding(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        x_last = x[:, -1, :]
        x = self.head(x_last)
        return x


if __name__ == "__main__":
    enc_in = 7
    seq_len = 96
    pred_steps = 6
    d_model = 32

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Mamba(
        enc_in=enc_in,
        d_model=d_model,
        n_layers=2,
        d_state=8,
        d_conv=4,
        expand=1,
        pred_steps=pred_steps,
    ).to(device)

    x = torch.randn(2, seq_len, enc_in).to(device)
    y = model(x)
    print("input:", x.shape, "output:", y.shape)
