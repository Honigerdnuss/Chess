# mc_agent.py
import random
import chess

def terminal_value(board: chess.Board) -> float | None:
    """Value from the perspective of the side to move."""
    if board.is_checkmate():
        return -1.0  # side to move is checkmated => losing
    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
        return 0.0
    return None

def random_playout_value(board: chess.Board, max_plies: int = 200) -> float:
    """
    Run one random playout from current board until terminal (or max_plies).
    Returns value from the perspective of the player to move at the START of this call.
    This matches the recursive sign-flip logic in the blog’s examples. :contentReference[oaicite:1]{index=1}
    """
    start_turn = board.turn
    ply = 0

    while True:
        tv = terminal_value(board)
        if tv is not None:
            # tv is from current side-to-move; convert to start player's perspective
            return tv if board.turn == start_turn else -tv

        if ply >= max_plies:
            return 0.0  # treat as draw if too long (keeps it lightweight)

        moves = list(board.legal_moves)
        if not moves:
            # should be terminal, but safe fallback
            return 0.0

        board.push(random.choice(moves))
        ply += 1

def monte_carlo_move_value(board: chess.Board, move: chess.Move, playouts: int = 50) -> float:
    """
    Evaluate a candidate move by averaging random playout outcomes after that move.
    Returns value from the perspective of the player who is about to play `move`.
    """
    total = 0.0

    for _ in range(playouts):
        board_copy = board.copy()   # <---- IMPORTANT
        board_copy.push(move)
        total += random_playout_value(board_copy)

    return -total / playouts

def choose_move_monte_carlo(board: chess.Board, playouts_per_move: int = 30, max_candidates: int = 25) -> chess.Move:
    """
    Lightweight: evaluate only a subset of legal moves (up to max_candidates).
    For chess, full evaluation of all moves can be slow in pure Python.
    """
    moves = list(board.legal_moves)
    if not moves:
        raise ValueError("No legal moves")

    # Subsample candidate moves to keep it fast
    if len(moves) > max_candidates:
        candidates = random.sample(moves, k=max_candidates)
    else:
        candidates = moves

    best_move = None
    best_score = None

    for mv in candidates:
        score = monte_carlo_move_value(board, mv, playouts=playouts_per_move)
        if best_score is None or score > best_score:
            best_score = score
            best_move = mv

    return best_move