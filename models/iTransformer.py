import torch
import torch.nn as nn
import torch.nn.functional as F
from models.registry import register_model
from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import DataEmbedding_inverted
import numpy as np


@register_model
class iTransformer(nn.Module):
    """
    Inverted Transformer (iTransformer) — adapted to main framework.

    Input: x: [B, C, L], x_mark: [B, L, t_dim] (optional)
    Output: [B, pred_len] if c_out==1 else [B, pred_len, c_out]
    """

    def __init__(
        self,
        enc_in,
        input_size,
        pred_steps=12,
        d_model=512,
        n_heads=8,
        e_layers=2,
        d_ff=2048,
        dropout=0.1,
        embed="timeF",
        freq="t",
        activation="gelu",
        factor=1,
        output_attention=False,
        use_norm=False,
        class_strategy=None,
        c_out=1,
        **kwargs
    ):
        super().__init__()

        self.seq_len = input_size
        self.pred_len = pred_steps
        self.output_attention = output_attention
        self.use_norm = use_norm
        self.class_strategy = class_strategy

        # output channels default to enc_in unless provided
        self.c_out = c_out

        # Embedding (inverted embedding expects seq_len as first arg)
        # DataEmbedding_inverted(seq_len, d_model, embed, freq, dropout)
        self.enc_embedding = DataEmbedding_inverted(
            self.seq_len, d_model, embed, freq, dropout
        )

        # Encoder-only architecture (processes tokens = variables)
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(
                            False,
                            factor,
                            attention_dropout=dropout,
                            output_attention=output_attention,
                        ),
                        d_model,
                        n_heads,
                    ),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(d_model),
        )

        # Projector: map last dim (d_model) -> pred_len (for each variable token)
        # We'll apply it to enc_out: [B, N, d_model] -> [B, N, pred_len]
        self.projector = nn.Linear(d_model, self.pred_len, bias=True)

    def forecast(self, x_enc, x_mark_enc=None, mask=None):
        """
        Core forecasting logic (kept similar to original implementation but adapted shapes).
        Inputs:
          x_enc: [B, L, N]  (we will supply this after permuting input [B,C,L])
          x_mark_enc: [B, L, t_dim] or None
        Returns:
          out: [B, pred_len, N]  (or [B, pred_len, c_out] if c_out != N)
          attns: attention maps (list) if output_attention True else None
        """
        # x_enc: [B, L, N]
        B, L, N = x_enc.shape

        # Optional normalization (Non-stationary Transformer style)
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()  # [B,1,N]
            x_enc = x_enc - means
            stdev = torch.sqrt(
                torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5
            )  # [B,1,N]
            x_enc = x_enc / stdev
        else:
            means = None
            stdev = None

        # Embedding: original expects B,L,N -> returns B,N,E
        enc_out = self.enc_embedding(x_enc, x_mark_enc)  # [B, N, d_model]

        # Encoder: process tokens (variables)
        enc_out, attns = self.encoder(
            enc_out, attn_mask=mask
        )  # enc_out: [B, N, d_model]

        # Project to prediction length: [B, N, d_model] -> [B, N, pred_len]
        proj = self.projector(enc_out)  # [B, N, pred_len]
        # Permute to [B, pred_len, N]
        dec_out = proj.permute(0, 2, 1)  # [B, pred_len, N]

        # If user wants only a subset of tokens (filter covariates), keep same behavior as original:
        # original did [:, :, :N] but here enc_in == N so no-op.

        # De-normalize if needed
        if self.use_norm:
            # stdev: [B,1,N] -> stdev[:,0,:] -> [B,N] -> unsqueeze(1) -> [B,1,N]
            denorm_scale = stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            denorm_shift = means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out * denorm_scale + denorm_shift

        # dec_out: [B, pred_len, N]
        return dec_out, attns

    def forward(self, x, x_mark=None, y_mark=None, mask=None):
        """
        Unified forward for main framework:
          x: [B, C, L] -> we convert to [B, L, C] and feed into forecast
          x_mark: [B, L, t_dim] or None
        Returns:
          If c_out == 1: [B, pred_len]
          Else: [B, pred_len, c_out]
          If output_attention True, returns (out, attns)
        """
        # Convert input shape [B, C, L] -> [B, L, C]
        x_enc = x.permute(0, 2, 1).contiguous()

        # Forecast
        dec_out, attns = self.forecast(
            x_enc, x_mark, mask=mask
        )  # dec_out: [B, pred_len, N]

        # If the model was configured to output a different number of channels (c_out),
        # adapt accordingly. Usually c_out == enc_in (N).
        if self.c_out == 1:
            # single target scalar per time-step: squeeze last dim
            out = (
                dec_out[:, :, 0].unsqueeze(-1)
                if dec_out.size(2) == 1
                else dec_out.squeeze(-1)
            )  # [B, pred_len]
            # ensure shape exactly [B, pred_len]

            out = out[:, -self.pred_len :, : self.c_out]
        else:
            # If c_out equals input N, just return as is (or slice if different)
            if dec_out.size(2) != self.c_out:
                # If dec_out has more variables than c_out, take first c_out; if less, pad zeros.
                if dec_out.size(2) > self.c_out:
                    out = dec_out[:, :, : self.c_out]
                else:
                    pad_len = self.c_out - dec_out.size(2)
                    pad_t = torch.zeros(
                        dec_out.size(0),
                        dec_out.size(1),
                        pad_len,
                        device=dec_out.device,
                        dtype=dec_out.dtype,
                    )
                    out = torch.cat([dec_out, pad_t], dim=2)
            else:
                out = dec_out  # [B, pred_len, c_out]

        out = out.squeeze(-1)

        if self.output_attention:
            return out, attns
        else:
            return out
