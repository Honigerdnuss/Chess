# Intuition-First Report: How Your Chess Bot Works

## Big Picture
Your project teaches a model to evaluate chess positions and choose moves, then uses search to turn those learned instincts into stronger decisions.

Think of it as two layers working together:
- Learned intuition (the neural net): "This position feels good/bad, and these moves look promising."
- Deliberate thinking (MCTS/PUCT): "Let me explore candidate lines and verify which promising move actually holds up."

Neither layer alone is enough:
- A pure network can be fast but shallow.
- Pure search without good guidance wastes time.
- Combined, they become much stronger than either by itself.

## Stage 1: Turning Human Games into Learning Signals
You start from Lichess PGN games and convert them into compact training shards.

Intuition:
- Every move in a real game is a tiny teaching example.
- The board right before the move is the "question."
- The human move and game result are the "answer."

The builder script filters games so your bot learns from cleaner, more relevant examples. This matters because noisy data teaches noisy habits.

It stores each example as:
- A board tensor: the visual state the net can read.
- Move labels: where from, where to, and promotion type.
- Value label: whether this position is good/bad for the player to move.

So the model learns both:
- "What move tends to be played here?" (policy)
- "How favorable is this position?" (value)

## Stage 2: What the Network Actually Learns
Your net is a compact CNN that builds an internal representation of the board.

Intuition:
- Early layers detect local patterns (piece configurations, tactical motifs).
- Deeper representation summarizes strategic context (pressure, king safety, material dynamics).

From that shared representation, it branches into:
- Value head: one scalar in [-1,1], a quick quality estimate.
- Policy outputs: scores for move components and legal-move scoring used by search.

The value head is like evaluation instinct.
The policy output is like move-ordering instinct.

## Stage 3: Supervised Pretraining (Learning From Human Behavior)
Before self-play, the model imitates patterns from human games.

Intuition:
- This is bootstrapping.
- Instead of starting random, the bot starts with a reasonable chess prior.

Why this helps:
- Search works much better when priors are sensible.
- Value estimates become less chaotic early.
- Training is more stable and faster to useful strength.

Checkpointing during training is your memory system:
- You preserve partial progress.
- If a run stops, you resume from a meaningful state, not from scratch.

## Stage 4: Search (MCTS/PUCT) Converts Instinct into Decisions
At move time, the engine does guided exploration from the current position.

Intuition of PUCT:
- Prefer moves with high estimated promise (policy prior).
- Revisit moves that have scored well in simulations.
- Still allocate some budget to exploration.

This balances exploitation and exploration.

Each simulation does:
1. Select a line through the tree using PUCT scores.
2. Expand at a leaf and ask the network for policy/value.
3. Backpropagate the result up the path.

After many simulations, visit counts become a robust preference signal.
Final move choice comes from those visits, not one raw forward pass.

## Stage 5: Self-Play (Improving Beyond Imitation)
Once bootstrapped, the model plays against itself and learns from those games.

Intuition:
- Supervised learning says: "Play like humans did."
- Self-play says: "Improve based on what actually wins under your own search."

This can surpass imitation because targets are now aligned with your engine’s own decision process.

The policy target comes from search visit distributions.
The value target comes from game outcomes.

Over iterations, the model and search co-adapt:
- Better network -> better search guidance.
- Better search -> better training targets.
- Better targets -> stronger network.

## Stage 6: Evaluation vs Random
This benchmark is a sanity test, not a full Elo certificate.

Intuition:
- If a chess engine cannot dominate random, something is broken.
- If it dominates random, basic pipeline health is confirmed.

The quality knobs here are:
- Simulations per move: more = stronger, slower.
- Temperature: lower = more deterministic, usually stronger in eval.
- Number of games: more = more reliable conclusions.

## Why Your Current Design Is Coherent
Your project has the right learning architecture for a practical engine prototype:
- Data pipeline that scales in shards.
- Dual-head network with value + move guidance.
- MCTS/PUCT integration.
- Supervised bootstrap + self-play refinement.
- Evaluation loop.

That is the core blueprint behind modern neural-search engines (in simplified form).

## Where Strength Is Limited Right Now
Main constraints are not conceptual correctness but scale and representation depth:
- Small model capacity.
- Limited training budget (time, games, sims).
- Simplified board encoding.
- Component move labeling during pretrain (useful, but less direct than full legal-move distribution targets).

So the engine can be logical and improving while still far from high Elo.

## Mental Model of the Whole System
A useful intuition is:
- Data gives examples of good behavior.
- Network compresses those examples into fast instincts.
- Search tests instincts before committing.
- Self-play updates instincts based on results.
- Evaluation checks if the loop is truly improving strength.

This is a feedback system, not a one-shot model.

## Final Insight
The strongest part of your project is the feedback loop between learned priors and search.
That loop is exactly what turns a "pattern recognizer" into a "decision maker."

As long as that loop runs with stable data and enough compute budget, strength tends to move in the right direction.
