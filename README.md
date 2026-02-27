# CSCN8020 Assignment 2 - Q-Learning on Taxi-v3

This repository contains Assignment 2 for CSCN8020, focused on implementing and analyzing **Q-Learning (off-policy TD control)** in the Gymnasium `Taxi-v3` environment.

## Notebook

- `CSCN8020_Assignment2.ipynb`: Complete solution notebook with implementation, experiments, plots, and conclusions.

## What the notebook covers

1. **Environment exploration**
   - Taxi-v3 state/action space and reward design
   - Observation decoding helpers and environment inspection

2. **Q-Learning implementation**
   - Tabular Q-table with ε-greedy action selection
   - Off-policy update rule:
     $$Q(S_t, A_t) \leftarrow Q(S_t, A_t) + \alpha \left[ R_{t+1} + \gamma \max_{a} Q(S_{t+1}, a) - Q(S_t, A_t) \right]$$

3. **Baseline training**
   - Hyperparameters: `α=0.1`, `ε=0.1`, `γ=0.9`
   - Episodes: `5000`
   - Reward/steps training curves and summary metrics

4. **Hyperparameter sweeps**
   - Learning rate sweep: `α ∈ {0.01, 0.001, 0.2}` (with fixed `ε=0.1`, `γ=0.9`)
   - Exploration sweep: `ε ∈ {0.2, 0.3}` (with fixed `α=0.1`, `γ=0.9`)
   - Side-by-side comparisons against baseline

5. **Best-combination retraining + evaluation**
   - Select best `α` and `ε` from sweep outcomes
   - Retrain from scratch with selected values
   - Greedy-policy evaluation (no exploration) to compare learned policy quality

6. **Conclusions section**
   - Consolidated experiment table
   - Interpretation of learning-rate and exploration effects
   - Final takeaway on robust converged policy behavior in Taxi-v3

## Key reported findings (from notebook conclusions)

- Baseline (`α=0.1`, `ε=0.1`) converges to strong performance by the final training window.
- Very small learning rates (`α=0.001`, `α=0.01`) underperform within 5000 episodes.
- `α=0.2` converges faster and is competitive with baseline final performance.
- Higher exploration (`ε=0.2`, `ε=0.3`) lowers training-time returns due to more random actions.
- Greedy evaluation shows baseline and best-combination policies perform essentially the same after convergence.

## Requirements

The notebook imports:

- `numpy`
- `matplotlib`
- `gymnasium`

Use a Python environment with these packages installed.

## How to run

1. Open `CSCN8020_Assignment2.ipynb` in VS Code or Jupyter.
2. Select your Python kernel/environment.
3. Run all cells from top to bottom.

## Repository notes

- This assignment is intentionally kept as a single-notebook submission.
- Local environment and checkpoint artifacts are excluded via `.gitignore`.
