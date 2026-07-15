"""E(n)-equivariant GNN (EGNN) для предсказания позы лиганда — базовая обучаемая модель
докинга. Чистый PyTorch (без torch_geometric), работает на штатном SGD-`Trainer`.

Вход (из `echelon3_zoo.docking.DockingCollate`): ``(feats[B,N,F], coords[B,N,3],
is_ligand[B,N], node_mask[B,N])``. Каждый слой обновляет фичи и ЭКВИВАРИАНТНО координаты
(``x_i += Σ_j (x_i−x_j)·φ_x(m_ij)``); двигаются только атомы лиганда (карман фиксирован).
Выход — уточнённые координаты ``[B,N,3]`` (лосс/метрики берут атомы лиганда по маске).
"""
import torch
import torch.nn as nn

from echelon3_zoo.docking import ATOM_FEATURE_DIM


class EGNN(nn.Module):
    def __init__(self, in_dim: int = ATOM_FEATURE_DIM, hidden: int = 64, layers: int = 4):
        super().__init__()
        self.embed = nn.Linear(in_dim, hidden)
        self.phi_e = nn.ModuleList(
            nn.Sequential(nn.Linear(2 * hidden + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
            for _ in range(layers))
        self.phi_h = nn.ModuleList(
            nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
            for _ in range(layers))
        self.phi_x = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))
            for _ in range(layers))

    def forward(self, source):
        feats, coords, is_ligand, node_mask = source
        h = self.embed(feats) * node_mask.unsqueeze(-1)
        emask = (node_mask.unsqueeze(1) * node_mask.unsqueeze(2)).unsqueeze(-1)  # [B,N,N,1]
        deg = emask.sum(2).clamp(min=1.0)                                        # [B,N,1]
        B, N, _ = h.shape

        for phi_e, phi_h, phi_x in zip(self.phi_e, self.phi_h, self.phi_x):
            x_ij = coords.unsqueeze(2) - coords.unsqueeze(1)                     # [B,N,N,3]
            d2 = (x_ij ** 2).sum(-1, keepdim=True)                              # [B,N,N,1]
            hi = h.unsqueeze(2).expand(B, N, N, -1)
            hj = h.unsqueeze(1).expand(B, N, N, -1)
            m_ij = phi_e(torch.cat([hi, hj, d2], -1)) * emask                    # [B,N,N,H]
            m_i = m_ij.sum(2)                                                    # [B,N,H]
            h = h + phi_h(torch.cat([h, m_i], -1))
            h = h * node_mask.unsqueeze(-1)
            w_ij = phi_x(m_ij) * emask                                           # [B,N,N,1]
            dx = (x_ij * w_ij).sum(2) / deg                                      # [B,N,3]
            coords = coords + dx * is_ligand.unsqueeze(-1)                       # двигаем лишь лиганд

        return coords
