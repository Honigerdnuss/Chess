# Ultra-Detailed Technical Report: Chess Engine Project

## 0. Reading Guide
This document is intentionally deep. It explains:
- exact role of each file,
- internal data structures and tensor shapes,
- control-flow through training/search/evaluation,
- how signals transform from PGN to move decisions,
- why the current implementation works,
- where it is limited, and
- what each hyperparameter actually changes in behavior.

## 1. System Architecture, Conceptually
Your project combines:
1. Representation learning (neural network)
2. Tree search (MCTS with PUCT)
3. Two learning paradigms:
   - supervised imitation from historical games,
   - reinforcement-style self-play refinement.

The core principle is division of labor:
- Network gives fast approximate priors and value estimates.
- Search spends compute budget validating and correcting those approximations.

This interaction is the defining mechanism behind AlphaZero-style systems.

## 2. End-to-End Data and Control Flow

### 2.1 Offline data path
PGN file -> filtered games -> positions before moves -> encoded arrays -> sharded `.npz` -> PyTorch dataset -> supervised training.

### 2.2 Online decision path
Current board -> root node -> repeated select/expand/evaluate/backup -> visit-count policy -> move selection.

### 2.3 Improvement loop
Supervised checkpoint -> self-play games (with current model in search) -> policy/value targets from those games -> updated checkpoint -> evaluation.

## 3. `encode.py` (Board State Representation)

### 3.1 API
- `board_to_tensor(board: chess.Board) -> np.ndarray`
- returns float32 tensor shape `(13, 8, 8)`.

### 3.2 Semantics
Planes 0..5: white piece occupancy by piece type.
Planes 6..11: black piece occupancy by piece type.
Plane 12: side-to-move broadcast plane.

Coordinate mapping:
- row index is `7 - rank` to keep white-side perspective (rank 1 at bottom row 7).
- column index is file (`a..h` -> 0..7).

### 3.3 What information is present vs absent
Present:
- exact piece placement,
- side to move.
Absent (implicitly important in chess):
- castling rights,
- en passant square,
- repetition counters/history,
- half-move clock,
- fullmove number.

Consequence:
- Network cannot fully disambiguate positions that share piece placement but differ in legal rights/history.
- Search can still resolve tactics short-term, but long-term evaluation of such states is less informed.

## 4. `move_encoding.py` (Action Representation)

### 4.1 API
- `encode_move(move) -> (from, to, promo)`
- `encode_moves(list[moves]) -> tensors`

### 4.2 Promotion encoding
`PROMO_TO_ID` maps:
- none -> 0
- queen -> 1
- rook -> 2
- bishop -> 3
- knight -> 4

### 4.3 Design implication
The move label is factorized into three sublabels.
Advantages:
- simple output heads,
- bounded class sizes (64,64,5).
Disadvantages:
- loses direct joint dependency constraints across from/to/promo.
- legal move structure is enforced later by search rather than fully in supervised head.

## 5. `build_lichess_npz.py` (PGN -> Training Shards)

### 5.1 Main job
Transform raw PGN stream into compressed supervised training tuples.

### 5.2 `FilterConfig`
Encodes curation logic:
- variant requirement,
- rated-game check,
- minimum Elo and max Elo difference,
- base time-control range,
- minimum game plies.

Effect of filtering:
- Better signal-to-noise, but narrower style distribution.
- Too strict -> less data diversity and potential overfitting to specific player pool/time controls.

### 5.3 Streaming parser
`open_pgn_text_stream` supports `.pgn` and `.pgn.zst` with streaming decompression.
Why this matters:
- avoids full decompression or full in-memory load for huge files.

### 5.4 Value target creation
`result_to_white_black_value` converts game result into white/black scalar values.
At each position before move:
- choose target from side-to-move perspective.
This perspective alignment is critical for consistent value learning.

### 5.5 `NPZShardWriter`
Buffers samples and flushes to `shard_XXXXX.npz` when size threshold hit.
Stored arrays:
- `X` float32 `(N,13,8,8)`
- `y_from` int64 `(N,)`
- `y_to` int64 `(N,)`
- `y_promo` int64 `(N,)`
- `y_value` float32 `(N,)`

### 5.6 Current low-memory configuration (your project)
- shard size around 2000 positions.
- sample every 3 plies.
- cap per game 120 positions.

Operational consequences:
- Much safer RAM profile.
- Lower data density and possibly slower final strength growth.

### 5.7 Interruption behavior
Completed shards persist immediately.
Remaining buffer flushes on normal exit path (`finally`), so partial progress is mostly preserved.

## 6. `lichess_npz_dataset.py` (Sharded Dataset Loader)

### 6.1 Problem solved
Expose many shard files as one contiguous dataset index.

### 6.2 Internal index model
- precompute shard lengths,
- cumulative sizes (`cum_sizes`) allow O(log S) locate via searchsorted.

### 6.3 Caching behavior
Keeps one active shard in memory (`_cache_data`).
Pros:
- avoids reopening same shard per sample.
Cons:
- if random sampler jumps across shards often, cache hit rate drops.

### 6.4 Output contract
Each `__getitem__` returns:
- `X`: torch tensor `(13,8,8)`
- tuple of policy labels
- scalar value label

No FEN returned by default.
Impact:
- pretrain legal-move masking code path is usually inactive.

## 7. `dual_net.py` (Neural Model)

### 7.1 Trunk
Three conv+BN+ReLU layers, then global average pooling and linear projection.
Output: `state_emb` of size `hidden`.

Interpretation:
- trunk compresses board into latent features useful for both value and policy decisions.

### 7.2 Value head
`value_fc1 -> value_fc2 -> tanh`
Output range constrained to [-1,1], matching target semantics.

### 7.3 Supervised component policy heads
- from-square logits: `(B,64)`
- to-square logits: `(B,64)`
- promotion logits: `(B,5)`
Used by supervised CE losses.

### 7.4 Legal-move policy scorer
For MCTS, model scores only legal candidate moves:
- embed from/to/promo indices,
- project move embedding,
- project state embedding,
- dot product as logit.

This is elegant because it avoids giant global action space and directly scores legal sets of variable size.

### 7.5 Interface compatibility
`forward` returns `(state_emb, value)`.
This supports both:
- supervised training (component heads from state_emb),
- MCTS legal-move scoring (policy_logits).

## 8. `pretrain_supervised.py` (Imitation + Value Bootstrapping)

### 8.1 Objective
Provide a useful starting policy/value prior before expensive self-play.

### 8.2 Loss function
Policy term:
- CE(from) + CE(to) + CE(promo)
Value term:
- MSE(value, y_value)
Total:
- `W_POLICY * policy + W_VALUE * value`

### 8.3 Why this works
- Policy imitation quickly teaches common move patterns.
- Value regression gives coarse positional direction.
- Together produce a network that makes search effective early.

### 8.4 Batch path, step-by-step
For each batch:
1. Move tensors to device.
2. Forward pass -> `state_emb, v`.
3. Compute component policy logits.
4. Optional legal masking (active only if FEN present).
5. Compute losses.
6. AMP scaling if enabled.
7. Backward, clip gradients, optimizer step.
8. Track metrics.
9. Save intra-epoch checkpoint every configured steps.

### 8.5 Checkpoint strategy
- `pretrained_last.pt`: always latest epoch model.
- `pretrained_best.pt`: best validation loss so far.
- step checkpoints: crash/interruption resilience.

### 8.6 Metric interpretation nuance
- Promo accuracy can be misleadingly high due to class imbalance (most moves non-promotion).
- Better policy quality indicators are from/to accuracy trends and downstream search performance.

## 9. `mcts_puct.py` (Search Core)

### 9.1 Node state model
Per node, for each legal move `u`:
- `P[u]`: prior probability
- `N[u]`: visit count
- `W[u]`: accumulated value
- `Q[u]`: mean value
And child linkage by move UCI.

### 9.2 Evaluation at leaf
`evaluate_and_expand`:
- terminal states return fixed values/draw contempt.
- otherwise network gives:
  - scalar value `v`,
  - legal move logits -> softmax prior.
- optionally blended with heuristic prior.

### 9.3 Heuristic prior blending
Adds tactical bias (captures/checks/promotions) to priors.
Motivation:
- helps early strength when net is weak/noisy.
Tradeoff:
- may bias policy away from purely learned distribution.

### 9.4 Root Dirichlet noise
Only at root during search call.
Purpose:
- exploration diversity (especially relevant in self-play training).
Tradeoff:
- more variety but slightly less deterministic optimality per move.

### 9.5 PUCT action selection
score = Q + c_puct * P * sqrt(total_N)/(1+N)
Interpretation:
- Q prefers empirically good moves.
- exploration term gives low-visit but high-prior actions a chance.

### 9.6 Backup semantics
Value sign flips each ply because perspective alternates by side-to-move.
This sign convention is central; errors here break search learning dynamics.

### 9.7 Policy extraction
Visit counts transformed by temperature:
- low temp -> near-argmax (stronger/deterministic for eval)
- high temp -> broader sampling (better exploration in data generation).

## 10. `selfplay_train_puct.py` (Policy Iteration Engine)

### 10.1 Why this phase exists
Supervised imitation reflects historical human play, not necessarily best play under your model/search stack.
Self-play aligns network targets with search-improved actions.

### 10.2 Sample structure
Each sample includes:
- `x`: board tensor
- `moves_uci`: legal move list at position
- `pi`: search-derived target distribution over those legal moves
- `player`: perspective sign
- final `z`: outcome from that position's player perspective

### 10.3 Policy loss mechanism
For each sample:
- score only that sample's legal moves via `policy_logits`,
- apply cross-entropy against `pi`.

### 10.4 Value loss mechanism
Predict scalar v and regress toward final game outcome signal `z`.

### 10.5 Coupled dynamics
Better network -> better search -> better targets -> better network.
This is the feedback loop that drives strength improvements beyond imitation.

### 10.6 Compute sensitivity
Dominant cost multipliers:
- simulations per move,
- games per iteration,
- iterations,
- positions per game.

## 11. `eval_vs_random_puct.py` (Health Benchmark)

### 11.1 Function
Checks whether trained model+search decisively outperforms random moves.

### 11.2 Current parameter roles
- `CHECKPOINT_PATH`: weights source.
- `GAMES`: statistical confidence vs runtime.
- `SIMS_PER_MOVE`: strength/runtime knob.
- `C_PUCT`: exploration pressure in search.
- `MAX_PLIES`: truncation control.
- `TEMPERATURE`: determinism/randomness in final move selection from visits.

### 11.3 Loading compatibility
`strict=False` allows older checkpoints lacking newly added supervised heads.
Missing keys are initialized by model defaults.

### 11.4 Interpretation
Good for pipeline sanity.
Not sufficient alone for Elo estimation.

## 12. `inspect_headers.py`, `test.py`, `viewer.py`, `uct_nn_agent.py`

### 12.1 `inspect_headers.py`
Data inspection utility to verify PGN metadata assumptions before expensive builds.

### 12.2 `test.py`
Manual SAN input loop with random opponent; useful for basic move legality and interaction smoke checks.

### 12.3 `viewer.py`
Local HTTP + SVG viewer with click move input and legality queries.
Acts as UI adapter; main game logic remains external.

### 12.4 `uct_nn_agent.py`
Alternative simpler UCT implementation; conceptually useful baseline and reference for search logic.

## 13. Mathematical Intuition Summary

### 13.1 Value target alignment
Values are from side-to-move perspective before move.
This makes backup sign flip and training target semantics consistent.

### 13.2 Policy targets in two regimes
Supervised:
- policy from human moves (factorized labels).
Self-play:
- policy from search visit distribution over legal moves.

This means self-play directly optimizes what search actually uses at inference.

### 13.3 Why MCTS improves over greedy network play
Network is approximate and can be tactically myopic.
Tree search samples future consequences and reweights choices via simulation outcomes.

## 14. Current Strengths in Your Implementation
1. Complete end-to-end pipeline exists and is coherent.
2. Model/search interfaces are clean and reusable.
3. Memory issues were mitigated pragmatically with shard/batch reductions.
4. Checkpointing strategy now supports interruption resilience.
5. Eval harness exists for fast functional validation.

## 15. Current Limiting Factors
1. Representation simplicity (13 planes only).
2. Component policy supervision mismatch with legal-move objective.
3. Compute budget constraints on self-play and high-sim search.
4. Eval protocol narrow (random baseline only).

## 16. Failure Modes and Diagnostics

### 16.1 Memory errors during dataset build
Symptom: numpy allocation errors when stacking shard buffers.
Fix path: reduce shard size, increase sampling stride, cap per-game positions.

### 16.2 Memory/runtime pressure in training
Symptom: very long epoch times / OOM.
Fix path: lower batch size, set workers to 0, reduce epochs.

### 16.3 Checkpoint loading mismatch
Symptom: missing keys on model load after architecture change.
Fix path: `strict=False` for backward compatibility where acceptable.

### 16.4 Misleading metrics
Symptom: promo accuracy near 1.0 early.
Cause: heavy class imbalance.
Interpret with caution; prioritize downstream play metrics.

## 17. Suggested Evaluation Ladder (Conceptual, not command-focused)
1. Random benchmark (sanity).
2. Fixed-rule heuristic baseline.
3. Historical checkpoint-vs-checkpoint matches.
4. External engine levels under fixed time control.

This progression gives a meaningful strength curve rather than one-point anecdotes.

## 18. How to Think About Improvement Budget
If you can spend compute in only one place, spend it on self-play quality:
- better search-derived policy targets,
- more stable value learning from self-generated games.

Second best spend is richer representation; third is model size.

## 19. Bottom-Line Technical Assessment
Your project has the right structural backbone for an AlphaZero-style educational engine:
- robust data ingestion,
- coherent model/search integration,
- staged training strategy,
- practical checkpointing and evaluation.

The current gap to higher strength is mostly scaling and representation richness, not architectural incoherence.

Given stable runs, this codebase should continue improving predictably as compute and self-play depth increase.
