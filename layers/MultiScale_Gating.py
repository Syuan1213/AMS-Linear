import torch
import torch.nn as nn


class MovingAvg(nn.Module):
    """沿時間維度做移動平均，並對兩端做邊界複製以維持長度不變。"""

    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, L, C]
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x_pad = torch.cat([front, x, end], dim=1)
        # AvgPool1d 需要 [B, C, L]
        out = self.avg(x_pad.permute(0, 2, 1))
        return out.permute(0, 2, 1)


class SeriesDecomp(nn.Module):
    """將輸入序列分解為 seasonal 與 trend。"""

    def __init__(self, kernel_size: int):
        super().__init__()
        self.moving_avg = MovingAvg(kernel_size)

    def forward(self, x: torch.Tensor):
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


class AdaptiveGate(nn.Module):
    """由輸入統計特徵與近期趨勢計算融合權重 alpha in (0, 1)。"""

    def __init__(self, hidden_dim: int = 16):
        super().__init__()
        # 特徵維度：mean(1) + std(1) + recent_trend(1) = 3
        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

    def forward(self, x_long: torch.Tensor, x_short: torch.Tensor) -> torch.Tensor:
        # x_long: [B, 336, C], x_short: [B, 96, C]
        mean_feat = x_long.mean(dim=(1, 2), keepdim=True)          # [B, 1, 1]
        std_feat = x_long.std(dim=(1, 2), keepdim=True) + 1e-5     # [B, 1, 1]

        half = x_short.shape[1] // 2
        recent_trend = (
            x_short[:, half:, :].mean(dim=(1, 2), keepdim=True)
            - x_short[:, :half, :].mean(dim=(1, 2), keepdim=True)
        )  # [B, 1, 1]

        feats = torch.cat([mean_feat, std_feat, recent_trend], dim=-1)  # [B, 1, 3]
        alpha = self.net(feats)  # [B, 1, 1]
        return alpha