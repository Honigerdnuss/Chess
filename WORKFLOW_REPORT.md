# Chess Bot Workflow Report

## 1) End-to-End Workflow

1. Data intake (PGN): `build_lichess_npz.py`
2. Dataset loading: `lichess_npz_dataset.py`
3. Supervised pretraining: `pretrain_supervised.py`
4. Search + policy/value logic: `mcts_puct.py`, `dual_net.py`, `encode.py`, `move_encoding.py`
5. Self-play improvement: `selfplay_train_puct.py`
6. Benchmarking: `eval_vs_random_puct.py`
7. Optional tools: `inspect_headers.py`, `test.py`, `viewer.py`, `uct_nn_agent.py`

## 2) Stage-by-Stage Details and Insights

### Stage A: Build training shards
- Script: `build_lichess_npz.py`
- Input: Lichess PGN (`.pgn` or `.pgn.zst`)
- Output: `lichess_npz/shard_XXXXX.npz`
- Current low-RAM settings:
  - `shard_size_positions=2000`
  - `sample_every_n_plies=3`
  - `max_positions_per_game=120`

What it does:
- Streams games from PGN.
- Applies filters (rated, Elo, time control, plies, result).
- Encodes each kept position with:
  - `X`: board tensor `(13,8,8)`
  - Move labels: `y_from`, `y_to`, `y_promo`
  - Value label: `y_value` from side-to-move perspective.
- Writes compressed shards incrementally.

Insights:
- This is memory-safe now due to small shard size.
- Sampling every 3 plies shortens build/training but removes data diversity.
- If quality plateaus too early, move to `sample_every_n_plies=2` first.

### Stage B: Dataset wrapper
- Script: `lichess_npz_dataset.py`

What it does:
- Indexes all `shard_*.npz` files.
- Maps global index -> shard/local index.
- Caches one shard in memory for faster repeated access.

Insights:
- Good simplicity/performance tradeoff.
- With many tiny shards, disk seeks increase. `2000` is stable, but `3000-5000` may be faster if RAM allows.

### Stage C: Network architecture
- Script: `dual_net.py`

What it does:
- CNN trunk -> state embedding.
- Value head predicts scalar in `[-1,1]`.
- Two policy systems:
  - Legal-move scorer for MCTS (`policy_logits`).
  - Component heads for supervised labels (`policy_component_logits`: from/to/promo).

Insights:
- This dual interface is practical: pretraining + MCTS stay compatible.
- Component policy is weaker than direct legal-move target policy, but easier with current labels.

### Stage D: Supervised pretraining
- Script: `pretrain_supervised.py`
- Current settings:
  - `EPOCHS=3`
  - `BATCH_SIZE=32`
  - `NUM_WORKERS=0`
  - extra checkpoints every `500` steps

What it does:
- Loads shard dataset and train/val split.
- Trains value + policy losses.
- Saves:
  - `checkpoints/pretrained_last.pt`
  - `checkpoints/pretrained_best.pt`
  - intra-epoch `pretrained_eXX_sYYYYY.pt`

Insights:
- Your observed metrics are consistent with early learning.
- Promotion accuracy is usually inflated because non-promotion class dominates.
- Main bottleneck is wall-clock speed, not correctness.

### Stage E: MCTS/PUCT decision logic
- Script: `mcts_puct.py`

What it does:
- Expands nodes with NN value + legal-move priors.
- Uses PUCT for selection and backpropagates values.
- Adds root Dirichlet noise and heuristic prior blending.

Insights:
- Strong design for small projects.
- `SIMS_PER_MOVE` is the biggest quality-vs-speed knob.
- For deterministic strength tests, use lower temperature.

### Stage F: Self-play training
- Script: `selfplay_train_puct.py`

What it does:
- Generates games with PUCT-guided sampling.
- Trains on self-play outcomes (`z`) + policy targets from visit distributions.
- Saves `checkpoints/dual_puct_iter*.pt`.

Insights:
- This stage usually drives the largest playing-strength gain.
- Cost grows quickly with sims/game count/iterations.

### Stage G: Evaluation vs random
- Script: `eval_vs_random_puct.py`
- Current settings:
  - `CHECKPOINT_PATH="checkpoints/pretrained_best.pt"`
  - `GAMES=20`
  - `SIMS_PER_MOVE=200`
  - `C_PUCT=1.5`
  - `MAX_PLIES=200`
  - `TEMPERATURE=0.1`

What it does:
- Plays bot vs random, half white/half black.
- Reports W/D/L, score, average game length.
- Uses backward-compatible checkpoint loading (`strict=False`).

Insights:
- For pure benchmark strength, set `TEMPERATURE=0.0`.
- Increase `GAMES` to 50+ for stable estimates.

## 3) Recommended Practical Workflow (Your Machine)

1. `python build_lichess_npz.py`
2. `python pretrain_supervised.py`
3. Quick check: `python eval_vs_random_puct.py`
4. If quality is acceptable, run `python selfplay_train_puct.py`
5. Re-evaluate with `python eval_vs_random_puct.py`

## 4) Risk and Optimization Notes

- Memory risk:
  - Already mitigated by smaller shards and smaller batch size.
- Time risk:
  - Main cost is training and MCTS sims.
- Fast-mode options:
  - Lower `SIMS_PER_MOVE` in eval/self-play.
  - Fewer self-play iterations/games.
  - Fewer epochs in supervised pretrain.
- Quality-mode options:
  - Increase dataset density (`sample_every_n_plies=2`).
  - Increase `SIMS_PER_MOVE` in self-play/eval.

## 5) Expected Playing Strength (Current Setup)

- Should consistently beat random.
- Rough practical range after current pretraining: beginner-intermediate engine level.
- Biggest jump will come after stable self-play iterations and stronger eval settings.
