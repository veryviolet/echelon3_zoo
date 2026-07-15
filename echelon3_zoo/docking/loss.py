"""Лосс для предсказания позы: координатный MSE только по атомам лиганда (там, где
target задан). Паддинг/не-лиганд помечены NaN и в лосс не входят."""
import torch
import torch.nn as nn


class CoordMSELoss(nn.Module):
    def forward(self, pred, target):
        mask = ~torch.isnan(target[..., 0])          # [B, N] — атомы лиганда
        if mask.sum() == 0:
            return (pred * 0.0).sum()
        return ((pred[mask] - target[mask]) ** 2).sum(-1).mean()
