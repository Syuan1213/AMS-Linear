# models/NLinear.py
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.Linear = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # 減去最後一個時間步做簡單分布對齊，預測後再加回
        seq_last = x_enc[:, -1:, :].detach()
        x = x_enc - seq_last
        out = self.Linear(x.permute(0, 2, 1)).permute(0, 2, 1)
        return out + seq_last# models/NLinear.py
import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.Linear = nn.Linear(self.seq_len, self.pred_len)

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        # 減去最後一個時間步做簡單分布對齊，預測後再加回
        seq_last = x_enc[:, -1:, :].detach()
        x = x_enc - seq_last
        out = self.Linear(x.permute(0, 2, 1)).permute(0, 2, 1)
        return out + seq_last