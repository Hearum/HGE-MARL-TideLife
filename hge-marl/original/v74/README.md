# Tidewatch V74: End-to-End Neural Multi-Agent RL (EB-MARL & DH-PB-MARL)

Fixed V72 combat and scoring rules (`boss=140, step=12, enemy=6`, 10-game horizon, 16 actions, 3.5% slip).
All V74 neural methods strictly **zero out `obs[:, 16:32]`** (no `basic` rule logit prior), use **zero privileged information at execution (`priv=None`)**, and **never touch V72 CEM weights during training** (so `cem_v73`/`cem_new` is 100% strict zero-shot unseen-partner transfer).

## Core Artifacts
- `env_ma/`: Vectorized C++/OpenMP 4-seat & mixed-partner environment (`51,558 games/s`, exact byte match with `v73/env` and `v73/transfer`).
- `algos/models.py`, `algos/train_ma.py`: V74.1 (8 arms x 5 seeds = 40 checkpoints, 300 batches x 1024 ten-game trajectories).
- `algos/models_v2.py`, `algos/train_v2.py`: V74.2 **EB-MARL** (Equivariant Partner-Slot GRU + Cross-Attention + Factorized Recipient Head + Variance-Normalized Dual-Horizon GAE + CTDE Dueling-Q Auxiliary Critic + Explicit Partner-Belief Head; 450 & 900 batches).
- `algos/eval_ma.py`, `algos/analyze_behavior.py`: Frozen argmax evaluator and zero-privilege online belief probing.
- Saved frozen evaluation summaries: `runs/main/eval_5seeds_final.json`, `runs/v2_clean/eval_v2_current.json`, `runs/v2_scale/eval_scale_pair_s0.json`.
