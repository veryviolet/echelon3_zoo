"""Датасеты докинг-комплексов (чтение через ComplexReader / PocketExtractor /
ComplexFeaturizer) + collate для батча переменного размера.

Задача-регрессия позы: лиганд с ИСКАЖЁННОЙ стартовой позой + карман белка → восстановить
истинные координаты лиганда. Работает на штатном SGD-`Trainer` (модель — EGNN).
"""
import glob
import os

import numpy as np
import torch

from echelon3_zoo.docking.readers import ComplexReader, mol_coords_syms
from echelon3_zoo.docking.pocket import PocketExtractor
from echelon3_zoo.docking.featurizer import ComplexFeaturizer


def _perturb(coords, sigma_trans, sigma_rot, rng):
    """Жёсткое искажение позы: малый поворот вокруг центроида + сдвиг (стартовая поза)."""
    from scipy.spatial.transform import Rotation
    c = coords.mean(0)
    axis = rng.normal(size=3)
    axis = axis / (np.linalg.norm(axis) + 1e-9)
    R = Rotation.from_rotvec(axis * rng.normal(0.0, sigma_rot)).as_matrix()
    return (coords - c) @ R.T + c + rng.normal(0.0, sigma_trans, size=3)


class DockingComplexDataset:
    """Директория комплексов (`root`) или явный список (`complexes`). Чтение/карман/
    фичеризация вынесены в сменные классы (`reader`/`pocket_extractor`/`featurizer`);
    по умолчанию строятся из параметров (`protein_file`/`ligand_file`, `pocket_radius`).
    ``__getitem__`` -> ``((feats, coords_init, is_ligand), target_coords)`` переменного
    размера (собирается ``DockingCollate``). augment/preprocess принимаются для контракта
    картиночного пути, но игнорируются.
    """

    def __init__(self, root=None, complexes=None, pocket_radius=8.0,
                 sigma_trans=2.0, sigma_rot=0.5,
                 protein_file="protein.pdb", ligand_file="ligand.sdf",
                 reader=None, pocket_extractor=None, featurizer=None,
                 seed=0, augment=None, preprocess=None):
        if complexes is not None:
            self.dirs = list(complexes)
        elif root is not None:
            self.dirs = sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d))
        else:
            raise ValueError("DockingComplexDataset: give 'root' or 'complexes'")
        self.reader = reader or ComplexReader(protein_file, ligand_file)
        self.pocket = pocket_extractor or PocketExtractor(pocket_radius)
        self.featurizer = featurizer or ComplexFeaturizer()
        self.sigma_trans, self.sigma_rot = float(sigma_trans), float(sigma_rot)
        self.seed = int(seed)

    def __len__(self):
        return len(self.dirs)

    def __getitem__(self, i):
        prot, lig = self.reader.read(self.dirs[i])
        lig_xyz, lig_sym = mol_coords_syms(lig)
        prot_xyz, prot_sym = mol_coords_syms(prot)
        poc_xyz, poc_sym = self.pocket(prot_xyz, prot_sym, lig_xyz)

        # RNG детерминирован по индексу: старт-поза стабильна между эпохами и воркерами
        # (иначе eval валидируется на новом искажении каждую эпоху -> метрики несравнимы).
        rng = np.random.default_rng((self.seed, i))
        lig_init = _perturb(lig_xyz, self.sigma_trans, self.sigma_rot, rng)
        n_lig, n_poc = len(lig_xyz), len(poc_xyz)
        feats = self.featurizer.build(lig_sym, poc_sym)
        coords = np.concatenate([lig_init, poc_xyz], 0)
        is_lig = np.array([1.0] * n_lig + [0.0] * n_poc, dtype=np.float32)
        target = np.full((n_lig + n_poc, 3), np.nan, dtype=np.float32)
        target[:n_lig] = lig_xyz                          # цель — только атомы лиганда

        source = (torch.tensor(feats, dtype=torch.float32),
                  torch.tensor(coords, dtype=torch.float32),
                  torch.tensor(is_lig, dtype=torch.float32))
        return source, torch.tensor(target, dtype=torch.float32)

    def __str__(self):
        return f"{type(self).__name__}(complexes={len(self.dirs)}, pocket_radius={self.pocket.radius})"


class PoseBustersDataset(DockingComplexDataset):
    """PoseBusters Benchmark: ``<name>/<name>_protein.pdb`` + ``<name>_ligand.sdf``."""

    def __init__(self, root=None, **kw):
        kw.setdefault("protein_file", "{name}_protein.pdb")
        kw.setdefault("ligand_file", "{name}_ligand.sdf")
        super().__init__(root=root, **kw)


class PDBBindDataset(DockingComplexDataset):
    """PDBBind: ``<name>/<name>_protein.pdb`` + ``<name>_ligand.mol2`` (аффинность из
    INDEX/CSV пока не используется — задача pose-регрессии)."""

    def __init__(self, root=None, **kw):
        kw.setdefault("protein_file", "{name}_protein.pdb")
        kw.setdefault("ligand_file", "{name}_ligand.mol2")
        super().__init__(root=root, **kw)


class DockingCollate:
    """collate_fn: батч комплексов переменного размера паддится до max числа атомов ->
    ``((feats[B,N,F], coords[B,N,3], is_ligand[B,N], node_mask[B,N]), target[B,N,3])``
    (паддинг таргета — NaN; лосс/метрики его маскируют). Ставится в конфиге как
    `dataloaders.*.config.collate_fn` — движок строит его как компонент."""

    def __call__(self, batch):
        srcs, tgts = zip(*batch)
        B = len(batch)
        N = max(s[0].shape[0] for s in srcs)
        F = srcs[0][0].shape[1]
        feats = torch.zeros(B, N, F)
        coords = torch.zeros(B, N, 3)
        is_lig = torch.zeros(B, N)
        mask = torch.zeros(B, N)
        target = torch.full((B, N, 3), float("nan"))
        for b, ((f, c, il), t) in enumerate(zip(srcs, tgts)):
            n = f.shape[0]
            feats[b, :n], coords[b, :n], is_lig[b, :n], mask[b, :n] = f, c, il, 1.0
            target[b, :n] = t
        return (feats, coords, is_lig, mask), target
