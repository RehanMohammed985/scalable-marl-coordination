# Scalable Multi-Agent Coordination Platform
**Title:** Scalable Multi-Agent Coordination Platform using Dynamic Role Assignment and Graph-Based Communication

**Status:** Minimal, runnable prototype (Apr 2025 - Present)

## Summary
This repository contains a lightweight, self-contained simulation and training framework demonstrating:
- Dynamic role assignment for agents
- Graph-based inter-agent communication (message passing implemented with PyTorch)
- Simple reinforcement learning training (centralized training of decentralized policies) using PyTorch
- Easy-to-run examples and evaluation scripts

This is designed as a clean starting point for research and experimentation. The code aims to be easy to read, modify, and extend for larger experiments.

## Contents
- `envs/` - simple multi-agent GridWorld environment
- `models/` - PyTorch policy and GNN-style message passing
- `train.py` - training loop (supports CPU)
- `evaluate.py` - run a trained checkpoint
- `configs/` - example hyperparameters
- `scripts/` - helper scripts
- `requirements.txt` - Python dependencies
- `README.md` - this file

## Getting started (local CPU)
1. Create env and install requirements (preferably in a virtualenv):
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Run training (quick demo):
```bash
python train.py --episodes 200 --save-dir checkpoints/demo
```

3. Evaluate:
```bash
python evaluate.py --checkpoint checkpoints/demo/last.pt --episodes 20
```

## Notes & Next steps
- This is a research prototype. Replace the toy environment with your domain.
- Swap the training loop for RLlib or other frameworks for scale.
- Add logging (TensorBoard/Weights & Biases), curriculum learning, curriculum environments, and multi-node training.

MIT License — feel free to copy, change and expand.

