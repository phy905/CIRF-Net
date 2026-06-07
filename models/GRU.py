import torch.nn as nn
from models.registry import register_model


@register_model("GRU")
class GRUMultiStep(nn.Module):
    def __init__(self, enc_in, hidden_size=48, pred_steps=12, **kwargs):
        super().__init__()
        self.gru = nn.GRU(
            input_size=enc_in,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=False,
        )
        self.fc = nn.Linear(hidden_size, pred_steps)

    def forward(self, x):
        # x: (B, C, L)
        x = x.permute(0, 2, 1)  # -> (B, L, C)
        out, _ = self.gru(x)
        out = self.fc(out[:, -1, :])
        # (B, L)
        return out
