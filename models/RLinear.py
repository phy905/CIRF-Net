import torch
import torch.nn as nn
import torch.nn.functional as F
from layers.Invertible import RevIN
from models.registry import register_model


@register_model
class RLinear(nn.Module):
    def __init__(
        self,
        enc_in,
        input_size,
        pred_steps=12,
        individual=False,
        drop=0.1,
        rev=True,
        **kwargs
    ):
        super(RLinear, self).__init__()

        self.seq_len = input_size
        self.pred_len = pred_steps

        self.channels = enc_in
        self.individual = individual

        self.drop = drop

        self.Linear = (
            nn.ModuleList(
                [nn.Linear(self.seq_len, self.pred_len) for _ in range(self.channels)]
            )
            if individual
            else nn.Linear(self.seq_len, self.pred_len)
        )

        self.dropout = nn.Dropout(self.drop)
        self.rev = RevIN(self.channels) if rev else None

    def forward_loss(self, pred, true):
        return F.mse_loss(pred, true)

    def forward(self, x):
        # x: (B, C, L)
        x = x.permute(0, 2, 1)  # -> (B, L, C)
        # x: [Batch, Input length, Channel]
        x = self.rev(x, "norm") if self.rev else x
        x = self.dropout(x)
        if self.individual:
            pred = torch.zeros([x.size(0), self.pred_len, x.size(2)], dtype=x.dtype).to(
                x.device
            )
            for idx, proj in enumerate(self.Linear):
                pred[:, :, idx] = proj(x[:, :, idx])
        else:
            pred = self.Linear(x.transpose(1, 2)).transpose(1, 2)
        pred = self.rev(pred, "denorm") if self.rev else pred

        pred = pred[:, :, :1]
        pred = pred.squeeze(
            -1
        )  # => [Batch, Output length, Channel] => [Batch, Output length]
        return pred
