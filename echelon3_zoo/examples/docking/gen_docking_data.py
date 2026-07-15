"""Синтетические мини-комплексы белок-лиганд (формат PDBBind/PoseBusters: на комплекс —
директория с protein.pdb + ligand.sdf), чтобы докинг-пайплайн echelon3 крутился без
скачивания реальных структур. Лиганд — из SMILES с 3D-конформером (истинная поза);
«карман» — облако атомов вокруг лиганда. Требует rdkit."""
import argparse
import os

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

SMILES_POOL = ["CCO", "c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "Cc1ccccc1O", "CCN(CC)CC",
               "c1ccncc1", "COc1ccccc1", "CC(C)Cc1ccccc1", "OCc1ccccc1", "CCc1ccc(O)cc1"]


def _write_pdb(path, coords, elements):
    with open(path, "w") as f:
        for i, (xyz, el) in enumerate(zip(coords, elements), 1):
            name = f"{el:>2}  "
            f.write(f"ATOM  {i:>5} {name:<4}{'':1}{'POC':>3} {'A':1}{1:>4}    "
                    f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}{1.0:6.2f}{0.0:6.2f}"
                    f"          {el:>2}\n")
        f.write("END\n")


def _make_complex(smi, seed, out_dir):
    rng = np.random.default_rng(seed)
    mol = Chem.MolFromSmiles(smi)
    molh = Chem.AddHs(mol)
    if AllChem.EmbedMolecule(molh, randomSeed=int(seed)) != 0:
        return False
    mol = Chem.RemoveHs(molh)
    conf = mol.GetConformer()
    lig_xyz = np.array([list(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())])

    # карман: облако атомов вокруг случайных атомов лиганда (3–8 Å)
    n_poc = rng.integers(15, 30)
    anchors = lig_xyz[rng.integers(0, len(lig_xyz), size=n_poc)]
    dirs = rng.normal(size=(n_poc, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True) + 1e-9
    poc_xyz = anchors + dirs * rng.uniform(3.0, 8.0, size=(n_poc, 1))
    poc_el = rng.choice(["C", "N", "O"], size=n_poc, p=[0.7, 0.2, 0.1])

    os.makedirs(out_dir, exist_ok=True)
    w = Chem.SDWriter(os.path.join(out_dir, "ligand.sdf"))
    w.write(mol)
    w.close()
    _write_pdb(os.path.join(out_dir, "protein.pdb"), poc_xyz, list(poc_el))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="./dock_data")
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()

    for split, n, base in [("train", int(args.n * 0.8), 0), ("test", args.n - int(args.n * 0.8), 10000)]:
        made = 0
        i = 0
        while made < n:
            smi = SMILES_POOL[(base + i) % len(SMILES_POOL)]
            if _make_complex(smi, base + i, os.path.join(args.root, split, f"cx{made:04d}")):
                made += 1
            i += 1
        print(f"wrote {made} {split} complexes to {os.path.join(args.root, split)}")


if __name__ == "__main__":
    main()
