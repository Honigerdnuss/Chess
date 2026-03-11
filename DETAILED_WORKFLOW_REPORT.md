# Detailed Architecture Report: Chess Project

## Scope
This report explains what each file does, how components connect, what data flows between them, why each design choice matters, and where current bottlenecks/risks are.

## System Overview
Your project is a neural-search chess pipeline with two learning phases:
- Supervised phase: imitate move/value signals from historical Lichess games.
- Self-play phase: refine policy/value using MCTS-generated targets.

At inference/evaluation time, the network is not used alone. It is used inside a search loop (PUCT MCTS), which is the key to stronger move quality.

## Core Data Contract (shared across scripts)

### Board Encoding
- File: `encode.py`
- Function: `board_to_tensor(board)`
- Output shape: `(13, 8, 8)` float32.

Plane semantics:
1. White pieces: pawn, knight, bishop, rook, queen, king (6 planes).
2. Black pieces: pawn, knight, bishop, rook, queen, king (6 planes).
3. Side to move (1 if white to move, else 0).

Implication:
- The model has direct piece placement and turn information.
- It does not explicitly encode castling rights, repetition count, move clock history, or previous positions.

### Move Encoding
- File: `move_encoding.py`
- `encode_move(move) -> (from_square, to_square, promo_id)`
- `NUM_PROMO = 5` with mapping `None, Q, R, B, N`.

Implication:
- Supervised labels are factorized into components instead of one global move id.
- Easier label space, but weaker correlation modeling between from/to/promo than direct legal-move classification.

## File-by-File Deep Dive

## 1) `build_lichess_npz.py` (Dataset Builder)

Purpose:
- Convert huge PGN into memory-manageable `.npz` shards for training.

Main components:
- `FilterConfig`: defines quality constraints (rated, Elo/time control bounds, min plies).
- `open_pgn_text_stream`: supports `.pgn` and `.pgn.zst` via streaming decompression.
- `passes_filters`: header-level game filtering.
- `NPZShardWriter`: buffered writer that flushes periodic shards.
- `build_npz_dataset`: main streaming loop.

What gets written per sample:
- `X`: board tensor `(13,8,8)`
- `y_from`: int in `[0..63]`
- `y_to`: int in `[0..63]`
- `y_promo`: int in `[0..4]`
- `y_value`: float in `{-1,0,+1}` from side-to-move perspective before the move.

Current low-memory defaults in your code:
- `shard_size_positions=2000`
- `sample_every_n_plies=3`
- `max_positions_per_game=120`

Operational behavior:
- Writes incrementally; completed shards persist immediately.
- On normal interruption, `finally -> writer.close()` flushes remaining buffer.

Why this design works:
- Prevents full-dataset RAM load.
- Allows long runs with restart safety.

Tradeoffs:
- Smaller shards reduce memory risk but increase number of files and I/O overhead.
- Sampling every 3 plies reduces training time but discards information.

## 2) `lichess_npz_dataset.py` (Training Dataset Adapter)

Purpose:
- Present many NPZ shards as one PyTorch `Dataset`.

Internal mechanism:
- Scans `shard_*.npz`.
- Builds cumulative size index to map global idx -> (shard idx, local idx).
- Caches one shard in memory for faster repeated reads.

Returned item shape:
- `X`: tensor `(13,8,8)`
- `(y_from, y_to, y_promo)`
- `y_value`

Why this design works:
- Constant-memory shard iteration.
- Clean integration with `DataLoader`.

Risk:
- Each shard is fully loaded when selected; if shards are too large for RAM, loading fails. Your reduced shard size addresses this.

## 3) `dual_net.py` (Model)

Purpose:
- Shared trunk with value head + policy pathways used by both supervised and MCTS code.

Architecture:
- 3 conv blocks + BN + ReLU.
- Global average pooling over 8x8.
- `state_fc` -> latent state embedding.
- Value head: `value_fc1 -> value_fc2 -> tanh` => scalar `v in [-1,1]`.

Policy outputs now exposed in two forms:
1. `policy_component_logits(state_emb)`:
   - `from logits` `(B,64)`
   - `to logits` `(B,64)`
   - `promo logits` `(B,5)`
   Used by supervised pretraining.

2. `policy_logits(state_emb, from_sq, to_sq, promo)`:
   - Scores a provided set of legal moves.
   - Used by MCTS expansion to rank legal actions.

`forward(x)` returns `(state_emb, v)`.

Why this design is useful:
- One trunk supports both training regimes.
- Legal-move scoring path is directly compatible with MCTS.

Limit:
- Supervised target format (from/to/promo split) is not identical to final legal-move scoring objective.

## 4) `pretrain_supervised.py` (Supervised Trainer)

Purpose:
- Learn initial policy/value from NPZ shards.

Current key hyperparameters:
- `EPOCHS=3`
- `BATCH_SIZE=32`
- `NUM_WORKERS=0`
- `W_POLICY=1.0`, `W_VALUE=0.5`
- `SAVE_EVERY_STEPS=500` (intra-epoch checkpoints)

Main training path:
1. Build dataset and random train/val split.
2. Construct model with inferred `in_channels` from encoder output.
3. Forward pass: `state_emb, v = model(X)`.
4. Policy logits from `policy_component_logits(state_emb)`.
5. Loss:
   - Policy CE for from/to/promo, summed.
   - Value MSE.
   - Total = `W_POLICY*policy + W_VALUE*value`.
6. Gradient clipping + optimizer step.
7. Checkpoint saving:
   - periodic step checkpoints (`pretrained_eXX_sYYYYY.pt`)
   - `pretrained_last.pt` per epoch
   - `pretrained_best.pt` on val improvement.

On legal masking:
- `MASK_ILLEGAL_MOVES=True` only takes effect if FEN is present in dataset batch.
- Current dataset class returns no FEN, so masking is effectively inactive.

Interpretation of metrics:
- `Acc(F/T)` is meaningful and should rise gradually.
- `Acc(P)` is often inflated by non-promotion class dominance.

Bottleneck:
- Wall-clock time, especially without GPU.

## 5) `mcts_puct.py` (Search Engine)

Purpose:
- Turn network priors/value into stronger move selection through simulation.

Node state:
- Per legal move dictionaries: `P`, `N`, `W`, `Q`.
- `children` map move UCI -> child Node.
- Board stored as FEN.

Algorithm flow (`run_mcts`):
1. Expand root once (NN priors + value).
2. Add root Dirichlet noise for exploration.
3. Repeat for `sims`:
   - Selection: choose action by PUCT.
   - Expansion/evaluation: NN at leaf.
   - Backup: propagate value with sign flip each ply.

Key extras in your implementation:
- Heuristic prior blending with NN priors (`HEURISTIC_ALPHA=0.20`), rewarding captures/checks/promotions.
- Draw contempt (`DRAW_CONTEMPT=-0.05`) to discourage neutral repetition loops.
- Root Dirichlet noise (`EPS=0.25`, `ALPHA=0.30`).

Output policy:
- `policy_from_visits`: converts visit counts to probability distribution with temperature.

Why this design works:
- NN narrows plausible moves.
- Search verifies tactical consequences before committing.

Primary quality knob:
- `sims` (simulations per move). Largest strength-vs-time lever.

## 6) `selfplay_train_puct.py` (Self-Play Learner)

Purpose:
- Improve model beyond imitation using its own search-generated targets.

Loop structure:
- For each iteration:
  - Generate self-play games with MCTS policy.
  - Collect samples with:
    - `x` board tensor
    - `moves_uci` legal set
    - `pi` visit-based target distribution
    - `z` outcome from player perspective
  - Train for a few epochs on collected samples.
  - Save `checkpoints/dual_puct_iter{it}.pt`.

Policy loss form:
- Cross-entropy against MCTS visit distribution over legal moves, using `policy_logits`.

Value loss form:
- MSE against final game result signal (`z`).

Why this is important:
- Aligns network outputs with actual search behavior.
- Typically gives stronger practical play than supervised-only training.

Risk:
- Expensive compute path; quality sensitive to sims/games/iters.

## 7) `eval_vs_random_puct.py` (Benchmark Harness)

Purpose:
- Quick sanity benchmark versus random move agent.

Current settings:
- `CHECKPOINT_PATH="checkpoints/pretrained_best.pt"`
- `GAMES=20`
- `SIMS_PER_MOVE=200`
- `C_PUCT=1.5`
- `MAX_PLIES=200`
- `TEMPERATURE=0.1`

Flow:
- Load net.
- Play half games as White, half as Black.
- Bot uses PUCT move selection; opponent is uniform random legal move.
- Report W/D/L, score, average plies.

Compatibility behavior:
- Model loading uses `strict=False`, so older checkpoints without new supervised policy heads can still load for evaluation.

Benchmark meaning:
- Strongly diagnostic for "is pipeline working".
- Not enough for Elo calibration by itself.

## 8) Utility Files

### `inspect_headers.py`
- Prints header tags from first games of PGN.
- Useful to validate filtering assumptions before long dataset builds.

### `uct_nn_agent.py`
- Alternative simpler UCT implementation (not main PUCT path).
- Useful as reference/baseline logic.

### `viewer.py`
- Browser-based SVG board viewer with click-to-move API over local HTTP.
- Built for integrating human interaction into another driving script.

### `test.py`
- Small SAN-input loop where user plays and random responds.
- Manual smoke test utility.

## Execution Graph (How Files Depend on Each Other)

Data path:
- `build_lichess_npz.py` -> writes `lichess_npz/shard_*.npz`
- `lichess_npz_dataset.py` <- consumed by `pretrain_supervised.py`

Model/search path:
- `encode.py` + `move_encoding.py` shared by training and search.
- `dual_net.py` used by pretrain, self-play, and eval.
- `mcts_puct.py` used by self-play and eval.

Improvement loop:
- Pretrain checkpoint -> optional self-play refinement checkpoints -> evaluation.

## Practical Interpretation of Your Current Setup

Strength profile today:
- Architecture logic is coherent and complete for a small AlphaZero-like project.
- Current constraints are mostly compute/data scale, not conceptual errors.

Most impactful improvements (in order):
1. More self-play compute budget with stable runs.
2. Better representation richness (additional planes/history).
3. Larger model or longer training if hardware permits.
4. More robust benchmark set (not only random).

Memory profile:
- You already tuned to low-memory-safe defaults.
- Biggest memory risks remain: too-large shards or too-large batch sizes.

Time profile:
- Slowest components: supervised epochs (CPU-heavy) and MCTS simulation loops.

## Quality/Robustness Gaps to Be Aware Of

1. Legal masking in pretraining is currently mostly inactive without FEN in dataset items.
2. Random split of contiguous-shard data may still leak local distribution structure; acceptable for this scale but not perfect.
3. Eval-vs-random is not enough for true rating claims.
4. Supervised move decomposition can cap policy sharpness compared to direct legal-move target classification.

## Summary
The project is a full neural-search chess pipeline with correct high-level mechanics:
- historical data bootstraps intuition,
- search converts intuition into reliable decisions,
- self-play feeds better targets back into training.

The current implementation should reliably beat random and improve with added compute. The main path to meaningful strength gains is deeper self-play and stronger evaluation protocols, while keeping your memory-safe settings.
