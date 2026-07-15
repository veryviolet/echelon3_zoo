# Molecular docking with echelon3

Basic, researchable protein-ligand **pose prediction**: an E(n)-equivariant GNN (`EGNN`)
recovers the ligand pose in a protein pocket, trained on echelon3's SGD engine. Variable-size
complexes are batched via a `collate_fn` component (an engine feature). Install:

```bash
pip install "echelon3-zoo[docking]"     # pulls rdkit + scipy
```

## Datasets & formats

A complex is a directory with a protein `.pdb` and a ligand `.sdf`/`.mol2` — the PDBBind /
PoseBusters convention. `DockingComplexDataset` reads them; `protein_file`/`ligand_file`
accept a `{name}` placeholder (= the sub-directory name) and fall back to a glob, so real
layouts work directly:

| Dataset | `protein_file` | `ligand_file` |
|---|---|---|
| synthetic (below) | `protein.pdb` | `ligand.sdf` |
| PoseBusters | `{name}_protein.pdb` | `{name}_ligand.sdf` |
| PDBBind | `{name}_protein.pdb` | `{name}_ligand.mol2` |

### Synthetic (no downloads — runs immediately)

```bash
python gen_docking_data.py --root ./dock_data --n 240   # mini-complexes (ligand + perturbed pose)
echelon3 train -cd . -cn docking_egnn device=cpu        # EGNN: RMSD ~2.6 -> ~1.2 Å, success@2Å -> ~0.95
```

### Real data

```bash
python fetch_docking_data.py --dataset posebusters --root ./real   # public, ~1.9 GB (Zenodo)
python fetch_docking_data.py --dataset pdbbind                      # prints registration instructions
```
Then point the config at it and set the filename pattern:

```yaml
data:
  train: { module: echelon3_zoo.docking, type: DockingComplexDataset,
           config: { root: real/posebusters_benchmark_set, pocket_radius: 8.0,
                     protein_file: "{name}_protein.pdb", ligand_file: "{name}_ligand.sdf" } }
```

## Task note

The starting setup is **pose refinement**: the true crystal pose is rigidly perturbed
(`sigma_trans`/`sigma_rot`) and the model recovers it using the pocket. Metrics: pose RMSD,
`SuccessRate2A` (fraction < 2 Å — the headline docking metric), centroid RMSD. Swap in a
stronger model (DiffDock/Uni-Mol/Matcha) or a from-scratch conformer start to research further.
