"""Вырезание кармана белка — отдельный конфигурируемый класс."""
import numpy as np


class PocketExtractor:
    """Карман = атомы белка в ``radius`` Å от любого атома лиганда.

    Возвращает ``(pocket_xyz, pocket_syms)``. Заменяется своим классом (напр. по остаткам
    целиком, или с учётом только тяжёлых атомов) без правки датасета.
    """

    def __init__(self, radius=8.0):
        self.radius = float(radius)

    def __call__(self, protein_xyz, protein_syms, ligand_xyz):
        if len(protein_xyz) == 0 or len(ligand_xyz) == 0:
            return protein_xyz, list(protein_syms)
        d2 = ((protein_xyz[:, None, :] - ligand_xyz[None, :, :]) ** 2).sum(-1)
        keep = d2.min(1) <= self.radius ** 2
        return protein_xyz[keep], [s for s, k in zip(protein_syms, keep) if k]
