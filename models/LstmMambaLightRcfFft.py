import math
import torch
import torch.nn as nn
import numpy as np
from models.registry import register_model
from layers.MambaBlock import MambaConfig, RMSNorm, ResidualBlock


class Mamba(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        config = MambaConfig(
            d_model=d_model,
            n_layers=n_layers,
            d_state=d_state,
            d_conv=d_conv,
            expand_factor=expand,
        )
        self.layers = nn.ModuleList([ResidualBlock(config) for _ in range(n_layers)])
        self.norm = RMSNorm(d_model)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class LSTMMainBranch(nn.Module):
    def __init__(self, d_model: int, seq_len: int, pred_len: int):
        super().__init__()
        self.pred_len = pred_len
        self.lstm = nn.LSTM(
            input_size=d_model,
            hidden_size=d_model,
            num_layers=2,
            bidirectional=True,
            batch_first=True,
            dropout=0.3,
        )
        self.fc = nn.Linear(2 * d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        out = lstm_out[:, -self.pred_len :, :]
        out = self.fc(out)
        pred_seq = self.norm(out)
        return pred_seq


class MambaAuxBranch(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        self.layers = Mamba(
            d_model=d_model,
            n_layers=n_layers,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        out = self.layers(x)
        return out


class LSTMDominantFusion(nn.Module):
    def __init__(self, d_model: int, pred_len: int):
        super().__init__()
        self.d_model = d_model
        self.pred_len = pred_len
        self.mamba_to_pred = nn.Sequential(
            nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, d_model)
        )
        self.gate = nn.Sequential(
            nn.Linear(2, d_model), nn.ReLU(), nn.Linear(d_model, 1), nn.Sigmoid()
        )

    def forward(self, lstm_out, mamba_out):
        mamba_last = mamba_out[:, -1, :]
        mamba_pred = self.mamba_to_pred(mamba_last)

        mamba_pred = mamba_pred.unsqueeze(1).expand(
            -1, self.pred_len, -1
        )  # [B, pred_len, d_model]

        combined = torch.stack([lstm_out, mamba_pred], dim=-1)
        lstm_weight = self.gate(combined).squeeze(-1)
        lstm_weight = lstm_weight * 0.4 + 0.7
        lstm_weight = torch.clamp(lstm_weight, 0.6, 0.9)
        return lstm_weight * lstm_out + (1 - lstm_weight) * mamba_pred


class RecurrentCycle(nn.Module):

    def __init__(self, cycle_len, channel_size):
        super().__init__()
        self.cycle_len = cycle_len
        self.channel_size = channel_size
        self.data = nn.Parameter(torch.zeros(cycle_len, channel_size))
        self.channel_mixer = nn.Linear(channel_size, channel_size, bias=False)

    def forward(self, index, length):
        if index.dim() > 1:
            index = index.view(-1)

        B = index.size(0)
        device = index.device
        dtype = torch.long

        data = self.data.to(device)

        arange = torch.arange(length, device=device, dtype=dtype).unsqueeze(0)  # [1, L]
        gather_index = (index.view(B, 1).long() + arange) % self.cycle_len  # [B, L]

        gather_index = (
            gather_index.unsqueeze(-1).expand(-1, -1, self.channel_size).long()
        )  # [B, L, C]

        data_expanded = data.unsqueeze(0).expand(B, -1, -1)  # [B, cycle_len, C]

        # gather
        gathered = torch.gather(data_expanded, 1, gather_index)  # [B, L, C]

        channel_mixer_device = self.channel_mixer.weight.device
        if channel_mixer_device != device:
            self.channel_mixer = self.channel_mixer.to(device)
            gathered = gathered.to(device)

        gathered = self.channel_mixer(gathered)  # [B, L, C]

        return gathered


@register_model
class LstmMambaLightRcfFft(nn.Module):
    def __init__(
        self,
        enc_in: int,
        input_size: int,
        pred_steps: int,
        d_model: int = 48,
        mamba_n_layers: int = 2,
        mamba_d_state: int = 16,
        mamba_d_conv: int = 4,
        mamba_expand: int = 2,
        cycle_len: int = 144,
        **kwargs,
    ):
        super().__init__()
        self.enc_in = enc_in
        self.cycle_len = cycle_len
        self.pred_steps = pred_steps

        # RecurrentCycle
        self.cycleQueue = RecurrentCycle(
            cycle_len=self.cycle_len, channel_size=self.enc_in
        )

        self.embedding = nn.Sequential(
            nn.Linear(enc_in, d_model), nn.GELU(), RMSNorm(d_model)
        )
        self.lstm_main = LSTMMainBranch(d_model, input_size, pred_steps)
        self.mamba_aux = MambaAuxBranch(
            d_model=d_model,
            n_layers=mamba_n_layers,
            d_state=mamba_d_state,
            d_conv=mamba_d_conv,
            expand=mamba_expand,
        )
        self.fusion = LSTMDominantFusion(d_model, pred_steps)
        self.output_proj = nn.Linear(d_model, enc_in)

        self.fft_init_done = False

    def _init_cycle_from_fft(self, x: torch.Tensor):
        with torch.no_grad():
            B, L, C = x.shape
            device = x.device

            x_mean = x.mean(dim=0)  # [L, C]

            if L >= self.cycle_len:
                seg = x_mean[-self.cycle_len :, :]
            else:
                reps = math.ceil(self.cycle_len / L)
                seg = x_mean.repeat(reps, 1)[: self.cycle_len, :]  # [cycle_len, C]

            X_f = torch.fft.rfft(seg, dim=0)  # [F, C]
            mag = X_f.abs()

            if X_f.size(0) > 1:
                main_idx = mag[1:, :].argmax(dim=0) + 1  # [C]
            else:
                main_idx = torch.zeros(C, dtype=torch.long, device=device)

            X_f_filtered = torch.zeros_like(X_f)
            X_f_filtered[0, :] = X_f[0, :]
            for c in range(C):
                k = main_idx[c]
                X_f_filtered[k, c] = X_f[k, c]

            q_time = torch.fft.irfft(
                X_f_filtered, n=self.cycle_len, dim=0
            ).real  # [cycle_len, C]

            self.cycleQueue.data.data.copy_(q_time.to(self.cycleQueue.data.device))

    def forward(self, x, cycle_index):
        x = x.permute(0, 2, 1)

        if cycle_index.dim() > 1:
            cycle_index = cycle_index[:, 0]

        if not self.fft_init_done:
            self._init_cycle_from_fft(x)
            self.fft_init_done = True

        B, L, C = x.shape

        cycle_part = self.cycleQueue(cycle_index, L).to(x.device)  # [B, L, C]
        x_res = x - cycle_part  # [B, L, C]

        x_embed = self.embedding(x_res)  # [B, L, d_model]
        lstm_out = self.lstm_main(x_embed)
        mamba_out = self.mamba_aux(x_embed)
        fused_out = self.fusion(lstm_out, mamba_out)
        fused_out = self.output_proj(fused_out)  # [B, pred_len, enc_in]

        future_cycle_part = self.cycleQueue(
            (cycle_index + L) % self.cycle_len, self.pred_steps
        )
        future_cycle_part = future_cycle_part.to(fused_out.device)
        final_pred = fused_out + future_cycle_part  # [B, pred_steps]
        final_pred = final_pred[..., 0]
        return final_pred
