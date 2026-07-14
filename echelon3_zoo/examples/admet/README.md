# ADMET (OpenADMET-style) — molecular components for echelon3

OpenADMET as a **tabular** problem (SMILES → property), covering the two main leaderboard
solution families with echelon3's engine (the generic estimator/SGD trainers live in
`echelon3` core; the molecular pieces live here in the zoo).

Requires the molecular extra:

```bash
pip install "echelon3-zoo[molecular]"     # pulls rdkit
```

## Descriptor / fingerprint → multi-target trees

`echelon3_zoo.molecular.SmilesFeaturizer` (RDKit descriptors + Morgan) as a
`feature_transform`, fed to core's `MultiTargetEstimatorTrainer` (one model per endpoint):

```bash
python gen_admet_data.py --root ./admet_data       # synthetic SMILES + LogD/KSOL/HLM_CLint
echelon3 train -cd . -cn admet_catboost device=cpu # needs catboost
```

## 2D GNN (Chemprop-style)

`echelon3_zoo.molecular.MoleculeGraphDataset` (SMILES → padded graph) + `echelon3_zoo.nets.mol_gcn.MolGCN`
on echelon3's existing SGD trainer (pure PyTorch, no torch_geometric):

```bash
echelon3 train -cd . -cn admet_gnn device=cpu
```

Both are configured in the same `module/type/config` idiom; the molecular specifics
(featurization, graph building, the GNN) are zoo components, the training machinery is core.
