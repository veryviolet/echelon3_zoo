"""Базовый докинг: синтетические комплексы -> DockingComplexDataset + DockingCollate
(переменный размер) -> EGNN -> координатный лосс + RMSD, через штатный SGD-Trainer.
rdkit + scipy по importorskip."""
import os

import numpy as np
import pytest
import torch

pytest.importorskip("rdkit")
pytest.importorskip("scipy")
from torch.utils.data import DataLoader

from echelon3_zoo.docking import (
    DockingComplexDataset, PoseBustersDataset, DockingCollate, ATOM_FEATURE_DIM,
    ComplexReader, PocketExtractor, ComplexFeaturizer, mol_coords_syms,
)
from echelon3_zoo.docking.loss import CoordMSELoss
from echelon3_zoo.docking.metrics import RMSD, SuccessRate2A
from echelon3_zoo.nets.egnn import EGNN
from echelon3_zoo.examples.docking.gen_docking_data import _make_complex


def _gen(root, n, base):
    made, i = 0, 0
    while made < n:
        smi = "c1ccccc1" if i % 2 else "CCO"
        if _make_complex(smi, base + i, os.path.join(root, f"cx{made:03d}")):
            made += 1
        i += 1
    return root


def test_dataset_collate_egnn_shapes(tmp_path):
    root = _gen(str(tmp_path / "cx"), 6, 0)
    ds = DockingComplexDataset(root=root, sigma_trans=1.0, sigma_rot=0.3)
    (feats, coords, is_lig), target = ds[0]
    assert feats.shape[1] == ATOM_FEATURE_DIM and coords.shape[1] == 3
    assert torch.isnan(target).any() and (~torch.isnan(target[:, 0])).sum() == int(is_lig.sum())

    (bf, bc, bl, bm), bt = next(iter(DataLoader(ds, batch_size=3, collate_fn=DockingCollate())))
    out = EGNN(hidden=32, layers=2)((bf, bc, bl, bm))
    assert out.shape == bc.shape                          # эквивариантный выход = координаты
    assert torch.isfinite(CoordMSELoss()(out, bt))
    m = RMSD(); m.update(out.detach(), bt)
    assert np.isfinite(m.compute())


def test_real_layout_filename_patterns(tmp_path):
    """Реальные наборы (PoseBusters/PDBBind): файлы <name>_protein.pdb / <name>_ligand.sdf.
    Датасет читает их по {name}-шаблону; при дефолтных именах — glob-фолбэк их находит."""
    root = str(tmp_path / "cx")
    for k in range(3):
        d = os.path.join(root, f"5abc{k}")
        _make_complex("c1ccccc1", 100 + k, d)
        name = os.path.basename(d)
        os.rename(os.path.join(d, "protein.pdb"), os.path.join(d, f"{name}_protein.pdb"))
        os.rename(os.path.join(d, "ligand.sdf"), os.path.join(d, f"{name}_ligand.sdf"))

    # per-source класс сам ставит {name}_*-паттерны PoseBusters
    (f, c, il), t = PoseBustersDataset(root=root)[0]
    assert f.shape[1] == ATOM_FEATURE_DIM and int(il.sum()) > 0
    # дефолтные имена отсутствуют -> glob-фолбэк по *protein*.pdb / *ligand*.sdf
    (f2, _, _), _ = DockingComplexDataset(root=root)[0]
    assert f2.shape[1] == ATOM_FEATURE_DIM


def test_reusable_reader_pocket_featurizer(tmp_path):
    """Чтение/карман/фичеризация вынесены в самостоятельные, переиспользуемые классы."""
    d = str(tmp_path / "cx0")
    _make_complex("c1ccccc1", 1, d)
    prot, lig = ComplexReader().read(d)
    lig_xyz, lig_sym = mol_coords_syms(lig)
    prot_xyz, prot_sym = mol_coords_syms(prot)
    poc_xyz, poc_sym = PocketExtractor(radius=8.0)(prot_xyz, prot_sym, lig_xyz)
    assert len(poc_xyz) == len(poc_sym) <= len(prot_xyz)
    feats = ComplexFeaturizer().build(lig_sym, poc_sym)
    assert feats.shape == (len(lig_sym) + len(poc_sym), ATOM_FEATURE_DIM)


def test_pose_deterministic_per_index(tmp_path):
    """Старт-поза детерминирована по индексу (стабильна между вызовами/эпохами/объектами) —
    иначе eval валидируется на новом искажении каждую эпоху и метрики несравнимы."""
    root = _gen(str(tmp_path / "cx"), 4, 0)
    ds = DockingComplexDataset(root=root, sigma_trans=2.0, sigma_rot=0.5)
    (_, c1, _), _ = ds[0]
    (_, c2, _), _ = ds[0]
    assert torch.allclose(c1, c2)                     # повторный вызов — та же поза
    (_, c3, _), _ = DockingComplexDataset(root=root)[0]
    assert torch.allclose(c1, c3)                     # тот же индекс+seed в новом объекте — та же
    (_, c4, _), _ = ds[1]
    assert not torch.allclose(c1[:1], c4[:1])         # другой индекс — другое искажение


def test_metrics_dist_reduce_noop_outside_ddp():
    from echelon3_zoo.docking.metrics import RMSD
    m = RMSD()
    m._vals = [1.0, 2.0]
    m.dist_reduce()                                   # вне DDP — no-op, не падает
    assert m.compute() == 1.5


def test_docking_trains_via_baseline_trainer(tmp_path):
    from echelon3.trainers.baseline import Trainer
    from echelon3.checkpoint.manager import CheckpointManager

    tr = _gen(str(tmp_path / "train"), 24, 0)
    te = _gen(str(tmp_path / "test"), 12, 5000)
    net = EGNN(hidden=48, layers=3)
    trainer = Trainer(
        epochs=6,
        train_dataloader=DataLoader(DockingComplexDataset(root=tr), batch_size=6,
                                    shuffle=True, drop_last=True, collate_fn=DockingCollate()),
        test_dataloader=DataLoader(DockingComplexDataset(root=te), batch_size=8,
                                   collate_fn=DockingCollate()),
        net=net,
        losses={"coord": (CoordMSELoss(), 1.0)},
        metrics={"rmsd": RMSD(), "success": SuccessRate2A()},
        optimizer=torch.optim.AdamW(net.parameters(), lr=0.002),
        scheduler=None,
        ckpt_manager=CheckpointManager(path=str(tmp_path / "out"), checkpoints_to_keep=1),
        mlops_logger=None, device=torch.device("cpu"),
        keep_best_on={"rmsd": {"mode": "directional", "value": "low"}},
        times_to_validate_per_epoch=1,
    )
    trainer.train()                                       # graph-batched via collate, no core hack
    assert len(trainer._ckpt_manager.idxs) >= 1
