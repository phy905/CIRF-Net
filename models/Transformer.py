import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from models.registry import register_model

from layers.Transformer_EncDec import Decoder, DecoderLayer, Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
from layers.Embed import (
    DataEmbedding,
    DataEmbedding_wo_pos,
    DataEmbedding_wo_temp,
    DataEmbedding_wo_pos_temp,
)


@register_model
class Transformer(nn.Module):
    def __init__(
        self,
        enc_in,
        input_size,
        pred_steps=12,
        d_model=512,
        n_heads=8,
        e_layers=2,
        d_layers=1,
        d_ff=2048,
        dropout=0.1,
        embed_type=0,
        embed="timeF",
        freq="t",
        activation="gelu",
        factor=1,
        output_attention=False,
        **kwargs
    ):
        super().__init__()
        self.seq_len = input_size
        self.pred_len = pred_steps
        self.output_attention = output_attention
        self.c_out = 1
        self.d_model = d_model

        # ---------- Embedding ----------
        if embed_type == 0:
            Embedding = DataEmbedding
        elif embed_type == 1:
            Embedding = DataEmbedding
        elif embed_type == 2:
            Embedding = DataEmbedding_wo_pos
        elif embed_type == 3:
            Embedding = DataEmbedding_wo_temp
        else:
            Embedding = DataEmbedding_wo_pos_temp

        self.enc_embedding = Embedding(enc_in, d_model, embed, freq, dropout)
        self.dec_embedding = Embedding(enc_in, d_model, embed, freq, dropout)

        # ---------- Encoder ----------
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
            norm_layer=nn.LayerNorm(d_model),
        )

        # ---------- Decoder ----------
        self.decoder = Decoder(
            [
                DecoderLayer(
                    AttentionLayer(
                        FullAttention(
                            True,
                            factor,
                            attention_dropout=dropout,
                            output_attention=False,
                        ),
                        d_model,
                        n_heads,
                    ),
                    AttentionLayer(
                        FullAttention(
                            False,
                            factor,
                            attention_dropout=dropout,
                            output_attention=False,
                        ),
                        d_model,
                        n_heads,
                    ),
                    d_model,
                    d_ff,
                    dropout=dropout,
                    activation=activation,
                )
                for _ in range(d_layers)
            ],
            norm_layer=nn.LayerNorm(d_model),
            projection=nn.Linear(d_model, self.c_out, bias=True),
        )

    def forward(self, x, x_mark=None, y_mark=None):
        # [B, C, L] → [B, L, C]
        x_enc = x.permute(0, 2, 1)

        last_value = x_enc[:, -1:, :].detach()
        x_dec_init = last_value.repeat(1, self.pred_len, 1)

        # embedding
        enc_out = (
            self.enc_embedding(x_enc, x_mark)
            if x_mark is not None
            else self.enc_embedding(x_enc)
        )
        enc_out, attns = self.encoder(enc_out)

        dec_in = (
            self.dec_embedding(x_dec_init, y_mark)
            if y_mark is not None
            else self.dec_embedding(x_dec_init)
        )
        dec_out = self.decoder(dec_in, enc_out)

        # dec_out: [B, pred_len, c_out]
        y_pred = dec_out[:, -self.pred_len :, : self.c_out]

        y_pred = y_pred.squeeze(-1)

        if self.output_attention:
            return y_pred, attns
        else:
            return y_pred
