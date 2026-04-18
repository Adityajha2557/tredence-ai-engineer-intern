# Self-Pruning Neural Network — Tredence AI Engineer Intern Case Study

## Overview
A feed-forward neural network for CIFAR-10 classification that learns to prune itself during training using learnable sigmoid gates and L1 sparsity regularization.

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
python self_pruning_network.py
```

CIFAR-10 will be auto-downloaded on first run into `./data/`.

## What It Does
- Implements a custom `PrunableLinear` layer with learnable gate parameters
- Trains with `Total Loss = CrossEntropyLoss + λ × L1(gates)`
- Evaluates across λ ∈ {1e-4, 1e-3, 5e-3} and reports test accuracy + sparsity level
- Saves gate distribution plots for each λ value

## Output
- Printed results table: Lambda / Test Accuracy / Sparsity Level
- PNG plots: `gate_dist_lambda_*.png`

## Results Summary
See `report.md` for full analysis, results table, and gate distribution explanation.
