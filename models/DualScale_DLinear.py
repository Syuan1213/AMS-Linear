import torch
import torch.nn as nn
from layers.MultiScale_Gating import SeriesDecomp, AdaptiveGate


class SingleDLinearBranch(nn.Module):
    def __init__(self, seq_len: int, pred_len: int, channels: int, kernel_size: int = 25):
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.decomp = SeriesDecomp(kernel_size)
        # 輸出 [B, pred_len, C]：先映射到 [B, C, pred_len] 再轉置
        self.Linear_Seasonal = nn.Linear(seq_len, pred_len)
        self.Linear_Trend = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        seasonal_init, trend_init = self.decomp(x)
        seasonal_out = self.Linear_Seasonal(seasonal_init.permute(0, 2, 1)).permute(0, 2, 1)
        trend_out = self.Linear_Trend(trend_init.permute(0, 2, 1)).permute(0, 2, 1)
        return seasonal_out + trend_out


class Model(nn.Module):
    """
    DualScale_DLinear:
    - 短視窗分支吃最近 96 步（若 seq_len >= 96 則切片 x[:, -96:, :]，否則用全長）
    - 長視窗分支吃完整輸入 x（建議設 seq_len=336）
    - 支援 fusion_mode: 'short_only', 'long_only', 'fixed', 'adaptive'
    """

    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channels = configs.enc_in
        self.short_len = min(96, self.seq_len)
        kernel_size = getattr(configs, "moving_avg", 25)
        self.fusion_mode = getattr(configs, "fusion_mode", "adaptive")
        self.fixed_alpha = getattr(configs, "fixed_alpha", 0.5)

        self.short_branch = SingleDLinearBranch(
            seq_len=self.short_len,
            pred_len=self.pred_len,
            channels=self.channels,
            kernel_size=kernel_size,
        )
        self.long_branch = SingleDLinearBranch(
            seq_len=self.seq_len,
            pred_len=self.pred_len,
            channels=self.channels,
            kernel_size=kernel_size,
        )
        self.gate = AdaptiveGate(hidden_dim=getattr(configs, "gate_hidden", 16))

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # x_enc: [B, L, C]
        x_short = x_enc[:, -self.short_len :, :]
        y_short = self.short_branch(x_short)

        if self.fusion_mode == "short_only":
            return y_short

        y_long = self.long_branch(x_enc)
        if self.fusion_mode == "long_only":
            return y_long

        if self.fusion_mode == "fixed":
            alpha = self.fixed_alpha
        else:
            alpha = self.gate(x_enc, x_short)  # [B, 1, 1]

        return alpha * y_short + (1.0 - alpha) * y_long