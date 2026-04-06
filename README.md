# Multi-Objective Loss Balancing in Physics-Informed Neural Networks

Code for the paper: **"Multi-Objective Loss Balancing in Physics-Informed Neural Networks for Fluid Flow Applications"**

Afrah Farea, Saiful Khan, Mustafa Serdar Celebi

[[arXiv]](https://arxiv.org/abs/2509.14437)
[[IEEE]](https://ieeexplore.ieee.org/document/11433354)

## Overview

This repository implements adaptive loss weighting strategies for Physics-Informed Neural Networks (PINNs) applied to 2D Navier-Stokes fluid flow problems. Training PINNs involves minimizing multiple competing objectives simultaneously (physics residuals, boundary conditions, initial conditions, sensor data). We compare several adaptive weighting methods that dynamically balance these loss terms during training.

### Adaptive Weighting Methods

| Method | Description |
|--------|-------------|
| **RBA** | Residual-Based Attention |
| **SA** | Self-Adaptive weights |
| **LRA** | Learning Rate Annealing |
| **GradNorm** | Gradient Normalization |
| **ConFIG** | Conflict-Free Gradient optimization |
| **SOAP** | Second-Order Adaptive Preconditioning |
| **Fixed** | Static weight baseline |

### Fluid Flow Problems

- **Lid-driven cavity flow** (standard benchmark)
- **Poiseuille flow** (channel flow)
- **Backward-facing step** (slip and no-slip wall boundaries)

## Project Structure

```
├── src/
│   ├── data/              # PyTorch dataset loaders
│   ├── nn/                # Neural network architectures (KAN with B-splines, Tanh MLP)
│   │   ├── bspline.py     # Kolmogorov-Arnold Network with B-spline basis
│   │   ├── tanh.py        # Tanh-activated MLP
│   │   └── pde.py         # 2D Navier-Stokes residual operator
│   ├── notebooks/         # Training and evaluation notebooks
│   ├── optimizers/        # ConFIG and SOAP optimizer implementations
│   ├── trainer/           # Training loops and experiment scripts
│   │   ├── base_trainer.py       # PINNSolver base class
│   │   ├── cavity_trainer.py     # Cavity flow experiment
│   │   ├── poiseuille_trainer.py # Poiseuille flow experiment
│   │   ├── bfs_noslip_trainer.py # BFS no-slip experiment
│   │   └── bfs_slip_trainer.py   # BFS slip experiment
│   └── utils/             # Adaptive weighting, plotting, logging utilities
├── datasets/              # Training data in MATLAB format (not included)
├── checkpoints/           # Training logs and model checkpoints (not included)
└── requirements.txt
```

## Setup

```bash
# Create environment
conda create -n pinn python=3.10
conda activate pinn

# Install PyTorch (adjust for your CUDA version)
# See https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/cu124

# Install dependencies
pip install -r requirements.txt
```

## Data

Place `.mat` dataset files in the `datasets/` directory:
- `cavity.mat` — Lid-driven cavity flow
- `PP17082023_v2.mat` — Poiseuille flow
- `noslipwall_02_Z0slice_2D.mat` — BFS no-slip wall
- `slipwall_02_Z0slice_2D.mat` — BFS slip wall

## Training

Run trainer scripts directly or use the provided notebooks.

```bash
# Cavity flow
python -m src.trainer.cavity_trainer

# Poiseuille flow
python -m src.trainer.poiseuille_trainer

# Backward-facing step (no-slip / slip)
python -m src.trainer.bfs_noslip_trainer
python -m src.trainer.bfs_slip_trainer
```

Training configuration (weighting method, epochs, learning rate, network architecture) can be modified in each trainer file's `config` dictionary.

## Notebooks

**Training notebooks** (in `src/notebooks/`):
- `train_cavity.ipynb` — Cavity flow training
- `train_poiseuille.ipynb` — Poiseuille flow training
- `train_bfs_noslip.ipynb` / `train_bfs_slip.ipynb` — BFS training

**Evaluation notebooks**:
- `test_cavity.ipynb` — Evaluate and visualize cavity results
- `test_poiseuille.ipynb` — Evaluate and visualize Poiseuille results
- `test_bfs_noslip.ipynb` / `test_bfs_slip.ipynb` — Evaluate BFS results

## Citation
If you find this work useful, please conisder citing:

```bibtex
@INPROCEEDINGS{farea2025multi,
  author={Farea, Afrah and Khan, Saiful and Celebi, Mustafa Serdar},
  booktitle={2025 IEEE 32nd International Conference on High Performance Computing, Data, and Analytics (HiPC)}, 
  title={Multi-Objective Loss Balancing in Physics-Informed Neural Networks for Fluid Flow Applications}, 
  year={2025},
  pages={108-118}
  }

```
