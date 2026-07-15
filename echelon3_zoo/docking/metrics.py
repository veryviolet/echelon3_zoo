"""Метрики докинга (интерфейс ``echelon3.metrics.base.Metric``): считаются ПО-КОМПЛЕКСНО
над атомами лиганда (target не-NaN), накапливаются между батчами.

- RMSD: средний по комплексам pose-RMSD (ниже — лучше).
- SuccessRate2A: доля комплексов с RMSD < 2Å (главная метрика докинга; выше — лучше).
- CentroidRMSD: среднее расстояние между центроидами предсказанной и истинной позы.
"""
import numpy as np
import torch

from echelon3.metrics.base import Metric


class _PoseMetric(Metric):
    def __init__(self):
        self.reset()

    def reset(self):
        self._vals = []

    def _per_complex(self, pred, target):
        out = []
        mask = ~torch.isnan(target[..., 0])              # [B, N]
        for b in range(pred.shape[0]):
            m = mask[b]
            if m.any():
                d = pred[b][m] - target[b][m]
                out.append(float(torch.sqrt((d ** 2).sum(-1).mean())))
        return out

    def update(self, pred, target):
        self._vals.extend(self._per_complex(pred.detach().cpu().float(),
                                            target.detach().cpu().float()))

    def dist_reduce(self):
        """DDP: собрать per-complex значения со ВСЕХ рангов перед compute() (валидация
        шардирована DistributedSampler'ом). Средние по комплексам нельзя свести одним
        SUM-all-reduce — поэтому all_gather списков и конкатенация."""
        import torch.distributed as dist
        if not (dist.is_available() and dist.is_initialized()):
            return
        gathered = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, list(self._vals))
        self._vals = [v for part in gathered for v in part]


class RMSD(_PoseMetric):
    def compute(self):
        return float(np.mean(self._vals)) if self._vals else float("nan")


class SuccessRate2A(_PoseMetric):
    def __init__(self, threshold=2.0):
        self.threshold = threshold
        super().__init__()

    def compute(self):
        return float(np.mean([v < self.threshold for v in self._vals])) if self._vals else 0.0


class CentroidRMSD(_PoseMetric):
    def _per_complex(self, pred, target):
        out = []
        mask = ~torch.isnan(target[..., 0])
        for b in range(pred.shape[0]):
            m = mask[b]
            if m.any():
                d = pred[b][m].mean(0) - target[b][m].mean(0)
                out.append(float(torch.sqrt((d ** 2).sum())))
        return out

    def compute(self):
        return float(np.mean(self._vals)) if self._vals else float("nan")
