# Submission Overview

This folder contains the submitted version of the project, organised by task:

- `Common Task 1/`
- `Common Task 2/`
- `Specific Task 1/`
- `Specific Task 2/`

Shared model code used by the task scripts is included at the submission root:

- `models.py`
- `loss.py`

Organised pretrained weights are included under:

- `checkpoints/Common Task 1/`
- `checkpoints/Common Task 2/`
- `checkpoints/Specific Task 1/`

The scripts expect the dataset files under the project-level `data/` directory.
Dataset download link:
https://drive.google.com/file/d/1WO2K-SfU2dntGU4Bb3IYBp9Rh7rtTYEr/view?usp=sharing

## Requirement Check

### Common Task 1. Auto-encoder of the quark/gluon events

Requirement coverage:

- Training script: `Common Task 1/task1.py`
- Side-by-side original/reconstruction figure: `Common Task 1/task1_reconstruction.png`
- Reconstruction metric from saved test outputs: test MSE = `3.19e-08`

### Common Task 2. Jets as graphs

Requirement coverage:

- Graph construction script from images: `Common Task 2/build_jet_graphs.py`
- GNN training / evaluation script: `Common Task 2/task2.py`
- Node representation: non-zero pixel channel values `[ECAL, HCAL, Tracks]`
- Edge representation: k-nearest-neighbour edges in pixel-coordinate space
- Performance figures:
  - `Common Task 2/task2_roc_curve.png`
  - `Common Task 2/task2_attention_viz.png`
- Test performance from saved outputs:
  - Accuracy = `0.7087`
  - AUC = `0.7767`

### Specific Task 1. Contrastive learning on quark/gluon graphs

Requirement coverage:

- Contrastive training / evaluation script: `Specific Task 1/task3.py`
- Test-set ROC comparison across methods: `Specific Task 1/task3_roc_curves.png`
- Embedding visualisation: `Specific Task 1/task3_tsne_grid.png`
- Test-set performance from saved outputs:
  - `jet_rotation`: acc `0.7070`, AUC `0.7740`
  - `simgcl_physics`: acc `0.7016`, AUC `0.7683`
  - `edge_dropout`: acc `0.6822`, AUC `0.7407`
  - `infograph`: acc `0.6731`, AUC `0.7301`
  - `node_dropout`: acc `0.6690`, AUC `0.7262`
  - `attribute_masking`: acc `0.6001`, AUC `0.6409`

### Specific Task 2. INR representation of the events

Requirement coverage:

- INR training / evaluation script: `Specific Task 2/task4.py`
- Side-by-side original/reconstruction figure: `Specific Task 2/task4_comparison.png`
- Evaluation metric from saved reconstructions:
  - Mean event MSE over 10 reconstructed events = `4.14e-07`
  - Std. of event MSE = `6.03e-07`

## Supporting Material

- `explore.ipynb`
  - contains exploratory analysis and the original notebook version of the graph
    construction workflow

## Notes

- `Specific Task 1/task3_auc_bar.png` is an older Task 3 figure kept only
  for reference; the current downstream comparison figure is the ROC-curve plot.
- If the submission is run outside this repository, download the dataset from the
  link above and place the extracted files under `data/`.
