"""Чтение белок-лигандных комплексов (rdkit) — переиспользуемые ридеры.

Форматы как в PDBBind/PoseBusters: белок ``.pdb``, лиганд ``.sdf`` или ``.mol2``.
``ComplexReader`` находит файлы в директории комплекса по шаблону с плейсхолдером
``{name}`` (= имя папки) и glob-фолбэком, поэтому реальные наборы читаются без правки кода.
"""
import glob
import os

import numpy as np


def read_protein(path):
    from rdkit import Chem
    return Chem.MolFromPDBFile(path, sanitize=False, removeHs=False)


def read_ligand(path):
    from rdkit import Chem
    if path.lower().endswith(".mol2"):               # PDBBind часто mol2 (лучше bond orders)
        return Chem.MolFromMol2File(path, sanitize=False, removeHs=False)
    return next(iter(Chem.SDMolSupplier(path, sanitize=False, removeHs=False)))


def mol_coords_syms(mol):
    """(координаты[N,3], символы элементов) из rdkit-мола с конформером."""
    if mol is None or mol.GetNumConformers() == 0:
        raise ValueError("mol_coords_syms: mol is None or has no 3D conformer")
    n = mol.GetNumAtoms()
    conf = mol.GetConformer()
    xyz = (np.array([list(conf.GetAtomPosition(i)) for i in range(n)], dtype=np.float64)
           if n else np.empty((0, 3), dtype=np.float64))     # 0 атомов -> (0,3), не (0,)
    syms = [mol.GetAtomWithIdx(i).GetSymbol() for i in range(n)]
    return xyz, syms


class ComplexReader:
    """Находит и читает белок+лиганд в директории комплекса.

    ``protein_file`` / ``ligand_file`` понимают ``{name}`` (= имя под-каталога):
    PoseBusters — ``{name}_protein.pdb`` / ``{name}_ligand.sdf``; PDBBind —
    ``{name}_ligand.mol2``; синтетика — ``protein.pdb`` / ``ligand.sdf``. Если точного
    файла нет — glob-фолбэк.
    """

    def __init__(self, protein_file="protein.pdb", ligand_file="ligand.sdf"):
        self.protein_file, self.ligand_file = protein_file, ligand_file

    @staticmethod
    def _resolve(d, name, pattern, fallbacks):
        cand = os.path.join(d, pattern.format(name=name))
        if os.path.exists(cand):
            return cand
        for g in fallbacks:
            hits = sorted(glob.glob(os.path.join(d, g)))
            if hits:
                return hits[0]
        raise FileNotFoundError(f"{d}: no file matching {pattern.format(name=name)} or {fallbacks}")

    def read(self, d):
        name = os.path.basename(d.rstrip("/"))
        prot = read_protein(self._resolve(d, name, self.protein_file, ["*protein*.pdb", "*.pdb"]))
        lig = read_ligand(self._resolve(d, name, self.ligand_file,
                                        ["*ligand*.sdf", "*ligand*.mol2", "*.sdf", "*.mol2"]))
        if prot is None or lig is None:                       # битый файл — понятная ошибка, не None-краш
            raise ValueError(f"{d}: rdkit failed to parse protein/ligand (skip or fix this complex)")
        return prot, lig
