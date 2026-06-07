import torch.nn as nn
from models.registry import register_model


@register_model("LSTM")
class LSTMMultiStep(nn.Module):
    def __init__(
        self,
        enc_in: int,
        pred_steps: int = 12,
        d_model: int = 48,
        lstm_layers: int = 2,
        dropout: float = 0.3,
        **kwargs
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=enc_in,
            hidden_size=d_model,
            num_layers=lstm_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout,
        )
        self.proj = nn.Linear(2 * d_model, d_model)
        # project last state to prediction vector of length pred_len
        self.future_proj = nn.Linear(d_model, pred_steps)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)  # (B, L, 2*d_model)
        lstm_out = self.proj(lstm_out)  # (B, L, d_model)
        last_state = lstm_out[:, -1, :]  # (B, d_model)
        lstm_pred = self.future_proj(last_state)  # (B, pred_len)
        # (B, L)
        return lstm_pred
