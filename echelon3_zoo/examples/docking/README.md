# Molecular docking with echelon3

Basic, researchable protein-ligand **pose prediction**: an E(n)-equivariant GNN (`EGNN`)
recovers the ligand pose in a protein pocket, trained on echelon3's SGD engine. Variable-size
complexes are batched via a `collate_fn` component (an engine feature). Install:

```bash
pip install "echelon3-zoo[docking]"     # pulls rdkit + scipy
```

## Classes for reading & working with docking data (`echelon3_zoo.docking`)

The engine stays domain-agnostic; all docking data handling is here, as reusable classes:

| Class | Role |
|---|---|
| `ComplexReader` (`readers`) | find + read `protein.pdb` + `ligand.sdf`/`.mol2` in a complex dir (`{name}` patterns + glob) |
| `PocketExtractor` (`pocket`) | cut the pocket (protein atoms within R Å of the ligand) |
| `ComplexFeaturizer` (`featurizer`) | atom features (element one-hot + ligand flag) — swappable |
| `DockingComplexDataset` (`dataset`) | ties them together → a variable-size graph per complex |
| `PoseBustersDataset` / `PDBBindDataset` | thin subclasses that preset the dataset's filename patterns |
| `DockingCollate` | pad a batch (used as `dataloaders.*.config.collate_fn`) |

`ComplexReader`/`PocketExtractor`/`ComplexFeaturizer` can be swapped by passing your own
instance to `DockingComplexDataset` — the reading/featurization is not hard-wired.

## Formats

A complex is a directory with a protein `.pdb` and a ligand `.sdf`/`.mol2` — the PDBBind /
PoseBusters convention:

| Dataset | class / filename pattern |
|---|---|
| synthetic (below) | `DockingComplexDataset` — `protein.pdb` / `ligand.sdf` |
| PoseBusters | `PoseBustersDataset` — `{name}_protein.pdb` / `{name}_ligand.sdf` |
| PDBBind | `PDBBindDataset` — `{name}_protein.pdb` / `{name}_ligand.mol2` |

## Synthetic (no downloads — runs immediately)

```bash
python gen_docking_data.py --root ./dock_data --n 240   # mini-complexes (ligand + perturbed pose)
echelon3 train -cd . -cn docking_egnn device=cpu        # EGNN: RMSD ~2.6 -> ~1.2 Å, success@2Å -> ~0.95
```

## Real data

Obtain the structures (PoseBusters — public on Zenodo; PDBBind — free registration at
pdbbind.org.cn), extract, and point a config at the directory using the matching class:

```yaml
data:
  train: { module: echelon3_zoo.docking, type: PoseBustersDataset,
           config: { root: /data/posebusters_benchmark_set, pocket_radius: 8.0 } }
```

## Task note

The starting setup is **pose refinement**: the true crystal pose is rigidly perturbed
(`sigma_trans`/`sigma_rot`) and the model recovers it using the pocket. Metrics: pose RMSD,
`SuccessRate2A` (fraction < 2 Å — the headline docking metric), centroid RMSD. Swap in a
stronger model (DiffDock/Uni-Mol/Matcha) or a from-scratch conformer start to research further.
