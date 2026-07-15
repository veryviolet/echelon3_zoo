"""Молекулярный докинг в echelon3 (базовая, исследуемая постановка).

Классы для ЧТЕНИЯ и РАБОТЫ с докинг-датасетами (всё в zoo; ядро доменно-нейтрально):
- `readers`   — `read_protein`/`read_ligand`, `ComplexReader` (находит и читает pdb+sdf/mol2).
- `pocket`    — `PocketExtractor` (вырезание кармана).
- `featurizer`— `ComplexFeaturizer` (атомные признаки; `ATOM_FEATURE_DIM`).
- `dataset`   — `DockingComplexDataset` + per-source `PoseBustersDataset` / `PDBBindDataset`
                + `DockingCollate` (батч переменного размера).
- `loss`      — `CoordMSELoss`; `metrics` — RMSD / SuccessRate2A / CentroidRMSD.
Модель — `echelon3_zoo.nets.egnn.EGNN`. Требует rdkit + scipy (`echelon3-zoo[docking]`).
"""
from echelon3_zoo.docking.featurizer import ATOM_FEATURE_DIM, ComplexFeaturizer, element_onehot
from echelon3_zoo.docking.readers import ComplexReader, read_protein, read_ligand, mol_coords_syms
from echelon3_zoo.docking.pocket import PocketExtractor
from echelon3_zoo.docking.dataset import (
    DockingComplexDataset, PoseBustersDataset, PDBBindDataset, DockingCollate,
)

__all__ = [
    "ATOM_FEATURE_DIM", "ComplexFeaturizer", "element_onehot",
    "ComplexReader", "read_protein", "read_ligand", "mol_coords_syms",
    "PocketExtractor",
    "DockingComplexDataset", "PoseBustersDataset", "PDBBindDataset", "DockingCollate",
]
