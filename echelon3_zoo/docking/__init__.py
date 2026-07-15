"""Молекулярный докинг в echelon3 (базовая, исследуемая постановка).

Задача-регрессия позы: дан лиганд (связность + ИСКАЖЁННАЯ стартовая поза) и карман белка
(атомы в R Å от лиганда) — восстановить истинные 3D-координаты лиганда. Обучается
градиентно через штатный SGD-`Trainer`; модель — EGNN (`echelon3_zoo.nets.egnn`).

Форматы как в PDBBind/PoseBusters: комплекс = директория с `protein.pdb` + `ligand.sdf`.
`DockingComplexDataset` читает их (rdkit), режет карман, искажает стартовую позу и отдаёт
граф переменного размера; `DockingCollate` (передаётся как `collate_fn`) паддит батч. Требует
rdkit + scipy.
"""
import glob
import os

import numpy as np
import torch

_ELEMENTS = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "H"]
ATOM_FEATURE_DIM = len(_ELEMENTS) + 1 + 1   # one-hot элемента (+«прочее») + флаг «лиганд»


def _element_onehot(sym):
    v = [1.0 if sym == e else 0.0 for e in _ELEMENTS]
    v.append(1.0 if sym not in _ELEMENTS else 0.0)
    return v


def _read_mol_coords(mol):
    conf = mol.GetConformer()
    coords = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())], dtype=np.float64)
    syms = [mol.GetAtomWithIdx(i).GetSymbol() for i in range(mol.GetNumAtoms())]
    return coords, syms


def _perturb(coords, sigma_trans, sigma_rot, rng):
    """Жёсткое искажение позы: малый поворот вокруг центроида + сдвиг (стартовая поза)."""
    from scipy.spatial.transform import Rotation
    c = coords.mean(0)
    angle = rng.normal(0.0, sigma_rot)
    axis = rng.normal(size=3)
    axis = axis / (np.linalg.norm(axis) + 1e-9)
    R = Rotation.from_rotvec(axis * angle).as_matrix()
    out = (coords - c) @ R.T + c
    out = out + rng.normal(0.0, sigma_trans, size=3)
    return out


class DockingComplexDataset:
    """Комплексы белок-лиганд для предсказания позы.

    Args (``config:``):
      * ``root``: директория, где каждый под-каталог — комплекс. Либо ``complexes``: явный
        список путей.
      * ``protein_file`` / ``ligand_file``: имена файлов. Поддерживают плейсхолдер ``{name}``
        (= имя под-каталога), так что реальные раскладки читаются напрямую:
        PoseBusters — ``{name}_protein.pdb`` / ``{name}_ligand.sdf``; PDBBind —
        ``{name}_protein.pdb`` / ``{name}_ligand.mol2``; синтетика — ``protein.pdb`` /
        ``ligand.sdf``. Лиганд ``.sdf`` или ``.mol2`` (rdkit). Если точного файла нет —
        glob-фолбэк (``*protein*.pdb`` / ``*ligand*.{sdf,mol2}``).
      * ``pocket_radius``: карман = атомы белка в этом радиусе (Å) от любого атома лиганда.
      * ``sigma_trans`` / ``sigma_rot``: масштаб искажения стартовой позы (Å / рад).
    """

    def __init__(self, root=None, complexes=None, pocket_radius=8.0,
                 sigma_trans=2.0, sigma_rot=0.5,
                 protein_file="protein.pdb", ligand_file="ligand.sdf",
                 seed=0, augment=None, preprocess=None):
        if complexes is not None:
            self.dirs = list(complexes)
        elif root is not None:
            self.dirs = sorted(d for d in glob.glob(os.path.join(root, "*")) if os.path.isdir(d))
        else:
            raise ValueError("DockingComplexDataset: give 'root' or 'complexes'")
        self.pocket_radius = float(pocket_radius)
        self.sigma_trans, self.sigma_rot = float(sigma_trans), float(sigma_rot)
        self.protein_file, self.ligand_file = protein_file, ligand_file
        self._rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.dirs)

    @staticmethod
    def _resolve(d, name, pattern, fallbacks):
        cand = os.path.join(d, pattern.format(name=name))
        if os.path.exists(cand):
            return cand
        for g in fallbacks:                                   # реальные наборы: glob-фолбэк
            hits = sorted(glob.glob(os.path.join(d, g)))
            if hits:
                return hits[0]
        raise FileNotFoundError(f"{d}: no file matching {pattern.format(name=name)} or {fallbacks}")

    @staticmethod
    def _load_ligand(path):
        from rdkit import Chem
        if path.lower().endswith(".mol2"):                    # PDBBind часто mol2 (лучше bond orders)
            return Chem.MolFromMol2File(path, sanitize=False, removeHs=False)
        return next(iter(Chem.SDMolSupplier(path, sanitize=False, removeHs=False)))

    def __getitem__(self, i):
        from rdkit import Chem
        d = self.dirs[i]
        name = os.path.basename(d.rstrip("/"))
        lig_path = self._resolve(d, name, self.ligand_file, ["*ligand*.sdf", "*ligand*.mol2", "*.sdf", "*.mol2"])
        prot_path = self._resolve(d, name, self.protein_file, ["*protein*.pdb", "*.pdb"])
        lig = self._load_ligand(lig_path)
        prot = Chem.MolFromPDBFile(prot_path, sanitize=False, removeHs=False)
        lig_xyz, lig_sym = _read_mol_coords(lig)
        prot_xyz, prot_sym = _read_mol_coords(prot)

        # карман: атомы белка в pocket_radius от любого атома лиганда
        d2 = ((prot_xyz[:, None, :] - lig_xyz[None, :, :]) ** 2).sum(-1)
        keep = d2.min(1) <= self.pocket_radius ** 2
        poc_xyz, poc_sym = prot_xyz[keep], [s for s, k in zip(prot_sym, keep) if k]

        # узлы: лиганд (искажённая стартовая поза, target = истина) + карман (фиксирован)
        lig_init = _perturb(lig_xyz, self.sigma_trans, self.sigma_rot, self._rng)
        n_lig, n_poc = len(lig_xyz), len(poc_xyz)
        feats = ([_element_onehot(s) + [1.0] for s in lig_sym]
                 + [_element_onehot(s) + [0.0] for s in poc_sym])
        coords = np.concatenate([lig_init, poc_xyz], 0)
        is_lig = np.array([1.0] * n_lig + [0.0] * n_poc, dtype=np.float32)
        target = np.full((n_lig + n_poc, 3), np.nan, dtype=np.float32)
        target[:n_lig] = lig_xyz                              # цель — только атомы лиганда

        source = (torch.tensor(np.array(feats), dtype=torch.float32),
                  torch.tensor(coords, dtype=torch.float32),
                  torch.tensor(is_lig, dtype=torch.float32))
        return source, torch.tensor(target, dtype=torch.float32)

    def __str__(self):
        return f"DockingComplexDataset(complexes={len(self.dirs)}, pocket_radius={self.pocket_radius})"


class DockingCollate:
    """collate_fn для батча комплексов переменного размера: паддит до max числа атомов.
    Возвращает ((feats[B,N,F], coords[B,N,3], is_ligand[B,N], node_mask[B,N]), target[B,N,3]).
    Паддинг таргета — NaN (лосс/метрики его маскируют). Ставится в конфиге через
    `dataloaders.*.config.collate_fn` (движок строит его как компонент)."""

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
